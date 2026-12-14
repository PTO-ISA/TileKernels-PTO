import tilelang
from tilelang.ascend import language as T


# Each bf16 chunk is unpacked into a 64-lane fp32 vector register.
_VEC = 64


def mhc_post_fwd_pto(comb_res_mix, residual, post_layer_mix, x, out, h_blk, num_vec_cores):
    n, mhc, hidden = residual.shape
    small = n <= 512
    # Three half-width tiles fit in UB for these widths. Avoid allocating L2
    # lines for the streaming inputs and output as we rotate through tokens.
    triple_buffer = small and mhc == 4 and hidden in (4096, 5120, 7168)
    if triple_buffer:
        h_blk = hidden // 2
    elif mhc == 4 and hidden in (4096, 5120):
        h_blk = hidden
    return _mhc_post_fwd_pto(
        comb_res_mix, residual, post_layer_mix, x, out, h_blk, num_vec_cores, small, 3 if triple_buffer else 2
    )


def mhc_post_bwd_pto(d_o, comb_res_mix, residual, post_layer_mix, x, h_blk, num_stages, num_vec_cores):
    n, _, hidden = residual.shape
    if hidden in (4096, 5120, 7168):
        h_blk = hidden // 2
        num_stages = 2
    return _mhc_post_bwd_pto(d_o, comb_res_mix, residual, post_layer_mix, x, h_blk, num_stages, num_vec_cores, n <= 512)


@tilelang.jit(target='pto')
def _mhc_post_fwd_pto(comb_res_mix, residual, post_layer_mix, x, out, h_blk, num_vec_cores: int, small: bool, num_stages: int):
    """Ascend forward.

    ``out[n, mo, h] = post_layer_mix[n, mo] * x[n, h]
                      + sum_mi comb_res_mix[n, mi, mo] * residual[n, mi, h]``
    """
    num_tokens = T.const('num_tokens')
    mhc = T.const('mhc')
    hidden = T.const('hidden')
    comb_res_mix: T.Tensor[(num_tokens, mhc, mhc), T.float32]
    residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16]
    post_layer_mix: T.Tensor[(num_tokens, mhc), T.float32]
    x: T.Tensor[(num_tokens, hidden), T.bfloat16]
    out: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16]

    stream_io = not small or num_stages == 3
    load_policy = 'notalloc_drop' if stream_io else 'normal_fv'
    store_policy = 'notalloc_ci' if stream_io else 'normal_fv'
    num_hidden_tiles = T.ceildiv(hidden, h_blk)

    with T.Kernel(num_vec_cores) as core_id:
        residual_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
        x_ub = T.alloc_shared((h_blk,), T.bfloat16)
        comb_res_mix_ub = T.alloc_shared((mhc, mhc), T.float32)
        post_layer_mix_ub = T.alloc_shared((T.ceildiv(mhc, 8) * 8,), T.float32)
        out_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
        if small and mhc == 4:
            offsets = T.alloc_shared((_VEC,), T.uint32)
        T.annotate_buffer_versions(
            {
                residual_ub: num_stages,
                x_ub: num_stages,
                comb_res_mix_ub: num_stages,
                post_layer_mix_ub: num_stages,
                out_ub: num_stages,
            }
        )

        # A shared zero index makes every lane gather the same weight, once per tile.
        if small and mhc == 4:
            with T.SimdVF(lanes=_VEC):
                T.clear(offsets)

        for pid_n, pid_h in T.Persistent([num_tokens, num_hidden_tiles], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
            T.copy(comb_res_mix[pid_n, 0, 0], comb_res_mix_ub)
            T.copy(post_layer_mix[pid_n, 0], post_layer_mix_ub[0:mhc])
            T.copy(residual[pid_n, 0, pid_h * h_blk], residual_ub, l2_cache_ctrl=load_policy)
            T.copy(x[pid_n, pid_h * h_blk], x_ub, l2_cache_ctrl=load_policy)

            with T.SimdVF(lanes=_VEC):
                # All four output rows share each widened input at this column.
                if mhc == 4:
                    for lane in T.Parallel(_VEC):
                        offset = offsets[lane] if small else 0
                        post0 = post_layer_mix_ub[offset]
                        mix00 = comb_res_mix_ub[0, offset]
                        mix10 = comb_res_mix_ub[1, offset]
                        mix20 = comb_res_mix_ub[2, offset]
                        mix30 = comb_res_mix_ub[3, offset]
                        post1 = post_layer_mix_ub[1 + offset]
                        mix01 = comb_res_mix_ub[0, 1 + offset]
                        mix11 = comb_res_mix_ub[1, 1 + offset]
                        mix21 = comb_res_mix_ub[2, 1 + offset]
                        mix31 = comb_res_mix_ub[3, 1 + offset]
                        post2 = post_layer_mix_ub[2 + offset]
                        mix02 = comb_res_mix_ub[0, 2 + offset]
                        mix12 = comb_res_mix_ub[1, 2 + offset]
                        mix22 = comb_res_mix_ub[2, 2 + offset]
                        mix32 = comb_res_mix_ub[3, 2 + offset]
                        post3 = post_layer_mix_ub[3 + offset]
                        mix03 = comb_res_mix_ub[0, 3 + offset]
                        mix13 = comb_res_mix_ub[1, 3 + offset]
                        mix23 = comb_res_mix_ub[2, 3 + offset]
                        mix33 = comb_res_mix_ub[3, 3 + offset]
                        for c in T.serial(h_blk // _VEC):
                            h = c * _VEC + lane
                            x_val = T.Cast('float32', x_ub[h])
                            res0 = T.Cast('float32', residual_ub[0, h])
                            res1 = T.Cast('float32', residual_ub[1, h])
                            res2 = T.Cast('float32', residual_ub[2, h])
                            res3 = T.Cast('float32', residual_ub[3, h])
                            out_ub[0, h] = T.Cast(
                                'bfloat16',
                                ((((x_val * post0
                                   + res0 * mix00)
                                   + res1 * mix10)
                                   + res2 * mix20)
                                   + res3 * mix30),
                            )
                            out_ub[1, h] = T.Cast(
                                'bfloat16',
                                ((((x_val * post1
                                   + res0 * mix01)
                                   + res1 * mix11)
                                   + res2 * mix21)
                                   + res3 * mix31),
                            )
                            out_ub[2, h] = T.Cast(
                                'bfloat16',
                                ((((x_val * post2
                                   + res0 * mix02)
                                   + res1 * mix12)
                                   + res2 * mix22)
                                   + res3 * mix32),
                            )
                            out_ub[3, h] = T.Cast(
                                'bfloat16',
                                ((((x_val * post3
                                   + res0 * mix03)
                                   + res1 * mix13)
                                   + res2 * mix23)
                                   + res3 * mix33),
                            )
                else:
                    for mo, h in T.Parallel(mhc, h_blk):
                        out_ub[mo, h] = T.Cast(
                            'bfloat16',
                            sum(
                                (
                                    comb_res_mix_ub[mi, mo] * T.Cast('float32', residual_ub[mi, h])
                                    for mi in range(mhc)
                                ),
                                post_layer_mix_ub[mo] * T.Cast('float32', x_ub[h]),
                            ),
                        )

            T.copy(out_ub, out[pid_n, 0, pid_h * h_blk], l2_cache_ctrl=store_policy)


@tilelang.jit(target='pto')
def _mhc_post_bwd_pto(d_o, comb_res_mix, residual, post_layer_mix, x, h_blk, num_stages, num_vec_cores: int, small: bool):
    """Ascend backward.

    d_x[n, h] = sum_mo d_o[n, mo, h] * post_layer_mix[n, mo]
    d_post_layer_mix[n, mo] = sum_h d_o[n, mo, h] * x[n, h]
    d_residual[n, mi, h] = sum_mo d_o[n, mo, h] * comb_res_mix[n, mi, mo]
    d_comb_res_mix[n, mi, mo] = sum_h d_o[n, mo, h] * residual[n, mi, h]
    """
    num_tokens = T.const('num_tokens')
    mhc = T.const('mhc')
    hidden = T.const('hidden')
    d_o: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16]
    comb_res_mix: T.Tensor[(num_tokens, mhc, mhc), T.float32]
    residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16]
    post_layer_mix: T.Tensor[(num_tokens, mhc), T.float32]
    x: T.Tensor[(num_tokens, hidden), T.bfloat16]

    d_comb_res_mix = T.empty((num_tokens, mhc, mhc), T.float32)
    d_residual = T.empty((num_tokens, mhc, hidden), T.bfloat16)
    d_post_layer_mix = T.empty((num_tokens, mhc), T.float32)
    d_x = T.empty((num_tokens, hidden), T.bfloat16)
    assert mhc == 4, "mhc_post_bwd_pto requires four mHC streams"

    load_policy = 'normal_fv' if small else 'notalloc_drop'
    store_policy = 'normal_fv' if small else 'notalloc_ci'
    num_hidden_tiles = T.ceildiv(hidden, h_blk)
    num_chunks = h_blk // _VEC

    with T.Kernel(num_vec_cores) as core_id:
        d_o_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
        x_ub = T.alloc_shared((h_blk,), T.bfloat16)
        residual_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
        comb_res_mix_ub = T.alloc_shared((mhc, mhc), T.float32)
        post_layer_mix_ub = T.alloc_shared((T.ceildiv(mhc, 8) * 8,), T.float32)
        d_x_ub = T.alloc_shared((h_blk,), T.bfloat16)
        d_residual_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
        d_post_mix_ub = T.alloc_shared((T.ceildiv(mhc, 8) * 8,), T.float32)
        d_comb_mix_ub = T.alloc_shared((mhc, mhc), T.float32)
        post_mix_acc = T.alloc_shared((mhc, _VEC), T.float32)
        comb_mix_acc = T.alloc_shared((mhc * mhc, _VEC), T.float32)
        offsets = T.alloc_shared((_VEC,), T.uint32)
        T.annotate_buffer_versions(
            {
                d_o_ub: num_stages,
                x_ub: num_stages,
                residual_ub: num_stages,
                d_x_ub: num_stages,
                d_residual_ub: num_stages,
                comb_res_mix_ub: num_stages,
                post_layer_mix_ub: num_stages,
                d_post_mix_ub: 1,
                d_comb_mix_ub: 1,
                post_mix_acc: 1,
                comb_mix_acc: 1,
            }
        )
        # Zero-cost destination views for the final cross-lane reductions.
        d_post_total = T.Tensor((mhc,), T.float32, data=d_post_mix_ub.data, scope='shared.dyn')
        d_comb_total = T.Tensor((mhc * mhc,), T.float32, data=d_comb_mix_ub.data, scope='shared.dyn')

        with T.SimdVF(lanes=_VEC):
            T.clear(offsets)
        for pid_n in T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
            T.copy(comb_res_mix[pid_n, 0, 0], comb_res_mix_ub)
            T.copy(post_layer_mix[pid_n, 0], post_layer_mix_ub[0:mhc])

            with T.SimdVF(lanes=_VEC):
                T.clear(post_mix_acc)
                T.clear(comb_mix_acc)

            for pid_h in T.serial(num_hidden_tiles):
                T.copy(d_o[pid_n, 0, pid_h * h_blk], d_o_ub, l2_cache_ctrl=load_policy)
                T.copy(x[pid_n, pid_h * h_blk], x_ub, l2_cache_ctrl=load_policy)
                T.copy(residual[pid_n, 0, pid_h * h_blk], residual_ub, l2_cache_ctrl=load_policy)

                with T.SimdVF(lanes=_VEC):
                    # Keep one d_post accumulator per output stream across the tile.
                    for lane in T.Parallel(_VEC):
                        offset = offsets[lane]
                        post0 = T.alloc_var(T.float32)
                        post0 = post_mix_acc[0, lane]
                        mix0 = post_layer_mix_ub[offset]
                        post1 = T.alloc_var(T.float32)
                        post1 = post_mix_acc[1, lane]
                        mix1 = post_layer_mix_ub[1 + offset]
                        post2 = T.alloc_var(T.float32)
                        post2 = post_mix_acc[2, lane]
                        mix2 = post_layer_mix_ub[2 + offset]
                        post3 = T.alloc_var(T.float32)
                        post3 = post_mix_acc[3, lane]
                        mix3 = post_layer_mix_ub[3 + offset]
                        for chunk in T.serial(num_chunks):
                            col = chunk * _VEC + lane
                            x_val = T.Cast('float32', x_ub[col])
                            grad0 = T.Cast('float32', d_o_ub[0, col])
                            post0 = post0 + grad0 * x_val
                            grad1 = T.Cast('float32', d_o_ub[1, col])
                            post1 = post1 + grad1 * x_val
                            grad2 = T.Cast('float32', d_o_ub[2, col])
                            post2 = post2 + grad2 * x_val
                            grad3 = T.Cast('float32', d_o_ub[3, col])
                            post3 = post3 + grad3 * x_val
                            dx = ((grad0 * mix0 + grad1 * mix1) + grad2 * mix2) + grad3 * mix3
                            d_x_ub[col] = T.Cast('bfloat16', dx)
                        post_mix_acc[0, lane] = post0
                        post_mix_acc[1, lane] = post1
                        post_mix_acc[2, lane] = post2
                        post_mix_acc[3, lane] = post3
                    # Each pair of residual rows shares four converted output gradients.
                    for pair, lane in T.Parallel(mhc // 2, _VEC):
                        offset = offsets[lane]
                        row0 = pair * 2 + 0
                        acc00 = T.alloc_var(T.float32)
                        acc00 = comb_mix_acc[row0 * 4 + 0, lane]
                        w00 = comb_res_mix_ub[row0, offset]
                        acc01 = T.alloc_var(T.float32)
                        acc01 = comb_mix_acc[row0 * 4 + 1, lane]
                        w01 = comb_res_mix_ub[row0, 1 + offset]
                        acc02 = T.alloc_var(T.float32)
                        acc02 = comb_mix_acc[row0 * 4 + 2, lane]
                        w02 = comb_res_mix_ub[row0, 2 + offset]
                        acc03 = T.alloc_var(T.float32)
                        acc03 = comb_mix_acc[row0 * 4 + 3, lane]
                        w03 = comb_res_mix_ub[row0, 3 + offset]
                        row1 = pair * 2 + 1
                        acc10 = T.alloc_var(T.float32)
                        acc10 = comb_mix_acc[row1 * 4 + 0, lane]
                        w10 = comb_res_mix_ub[row1, offset]
                        acc11 = T.alloc_var(T.float32)
                        acc11 = comb_mix_acc[row1 * 4 + 1, lane]
                        w11 = comb_res_mix_ub[row1, 1 + offset]
                        acc12 = T.alloc_var(T.float32)
                        acc12 = comb_mix_acc[row1 * 4 + 2, lane]
                        w12 = comb_res_mix_ub[row1, 2 + offset]
                        acc13 = T.alloc_var(T.float32)
                        acc13 = comb_mix_acc[row1 * 4 + 3, lane]
                        w13 = comb_res_mix_ub[row1, 3 + offset]
                        for chunk in T.serial(num_chunks):
                            col = chunk * _VEC + lane
                            res0 = T.Cast('float32', residual_ub[row0, col])
                            res1 = T.Cast('float32', residual_ub[row1, col])
                            dy0 = T.Cast('float32', d_o_ub[0, col])
                            acc00 = acc00 + dy0 * res0
                            acc10 = acc10 + dy0 * res1
                            dy1 = T.Cast('float32', d_o_ub[1, col])
                            acc01 = acc01 + dy1 * res0
                            acc11 = acc11 + dy1 * res1
                            dy2 = T.Cast('float32', d_o_ub[2, col])
                            acc02 = acc02 + dy2 * res0
                            acc12 = acc12 + dy2 * res1
                            dy3 = T.Cast('float32', d_o_ub[3, col])
                            acc03 = acc03 + dy3 * res0
                            acc13 = acc13 + dy3 * res1
                            dr0 = ((dy0 * w00 + dy1 * w01) + dy2 * w02) + dy3 * w03
                            d_residual_ub[row0, col] = T.Cast('bfloat16', dr0)
                            dr1 = ((dy0 * w10 + dy1 * w11) + dy2 * w12) + dy3 * w13
                            d_residual_ub[row1, col] = T.Cast('bfloat16', dr1)
                        comb_mix_acc[row0 * 4 + 0, lane] = acc00
                        comb_mix_acc[row0 * 4 + 1, lane] = acc01
                        comb_mix_acc[row0 * 4 + 2, lane] = acc02
                        comb_mix_acc[row0 * 4 + 3, lane] = acc03
                        comb_mix_acc[row1 * 4 + 0, lane] = acc10
                        comb_mix_acc[row1 * 4 + 1, lane] = acc11
                        comb_mix_acc[row1 * 4 + 2, lane] = acc12
                        comb_mix_acc[row1 * 4 + 3, lane] = acc13

                T.copy(d_x_ub, d_x[pid_n, pid_h * h_blk], l2_cache_ctrl=store_policy)
                T.copy(d_residual_ub, d_residual[pid_n, 0, pid_h * h_blk], l2_cache_ctrl=store_policy)

            with T.SimdVF(lanes=_VEC):
                T.reduce_sum(post_mix_acc, d_post_total, dim=1)
                T.reduce_sum(comb_mix_acc, d_comb_total, dim=1)

            T.copy(d_post_mix_ub[0:mhc], d_post_layer_mix[pid_n, 0], l2_cache_ctrl=store_policy)
            T.copy(d_comb_mix_ub, d_comb_res_mix[pid_n, 0, 0], l2_cache_ctrl=store_policy)

    return d_comb_res_mix, d_residual, d_post_layer_mix, d_x
