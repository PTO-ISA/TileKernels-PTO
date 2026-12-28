import tilelang
from tilelang.ascend import language as T

_VEC = 64


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _to_f32(x, dtype):
    return x if dtype == T.float32 else T.cast(x, T.float32)


def _from_f32(x, dtype):
    return x if dtype == T.float32 else T.cast(x, dtype)


@tilelang.jit(target='pto')
def mhc_pre_split_mixes_fwd_pto(
    input_mixes,
    mhc_scale,
    mhc_base,
    pre_layer_mix,
    post_layer_mix,
    comb_res_mix,
    mhc_post_mult_value: float,
    mhc_pre_eps: float,
    token_block_size: int,
    num_stages: int,
    dtype: T.dtype,
    num_vec_cores: int,
):
    """Generic SimdVF forward implementation for arbitrary mhc_mult / dtype."""
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = T.const('mhc_mult')
    mhc_mult2 = T.const('mhc_mult2')
    mhc_mult3 = T.const('mhc_mult3')

    input_mixes: T.Tensor[(num_tokens, mhc_mult3), dtype]
    mhc_scale: T.Tensor[(3,), dtype]
    mhc_base: T.Tensor[(mhc_mult3,), dtype]
    pre_layer_mix: T.Tensor[(num_tokens, mhc_mult), dtype]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), dtype]
    comb_res_mix: T.Tensor[(num_tokens, mhc_mult2), dtype]

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((16,), dtype)
        base_ub = T.alloc_shared((_align16(mhc_mult3),), dtype)
        scale_f32_ub = T.alloc_shared((16,), T.float32)
        base_f32_ub = T.alloc_shared((_align16(mhc_mult3),), T.float32)
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub[:mhc_mult3])
        with T.SimdVF(lanes=_VEC):
            for i in T.Parallel(3):
                scale_f32_ub[i] = _to_f32(scale_ub[i], dtype)
            for j in T.Parallel(mhc_mult3):
                base_f32_ub[j] = _to_f32(base_ub[j], dtype)

        input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), dtype)
        pre_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
        post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
        comb_res_mix_ub = T.alloc_shared((token_block_size, mhc_mult2), dtype)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: num_stages,
                pre_layer_mix_ub: num_stages,
                post_layer_mix_ub: num_stages,
                comb_res_mix_ub: num_stages,
            }
        )

        for pid in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, core_id, num_stages=num_stages):
            T.copy(input_mixes[pid * token_block_size, 0], input_mixes_ub)

            with T.SimdVF(lanes=_VEC):
                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    pre_val = _to_f32(input_mixes_ub[i1, j], dtype) * scale_f32_ub[0] + base_f32_ub[j]
                    pre_layer_mix_ub[i1, j] = _from_f32(1.0 / (T.exp(-pre_val) + 1.0) + mhc_pre_eps, dtype)

                    post_val = _to_f32(input_mixes_ub[i1, j + mhc_mult], dtype) * scale_f32_ub[1] + base_f32_ub[j + mhc_mult]
                    post_layer_mix_ub[i1, j] = _from_f32((1.0 / (T.exp(-post_val) + 1.0)) * mhc_post_mult_value, dtype)

                for i1, j in T.Parallel(token_block_size, mhc_mult2):
                    comb_res_mix_ub[i1, j] = _from_f32(
                        _to_f32(input_mixes_ub[i1, j + mhc_mult * 2], dtype) * scale_f32_ub[2] + base_f32_ub[j + mhc_mult * 2],
                        dtype,
                    )

            T.copy(pre_layer_mix_ub, pre_layer_mix[pid * token_block_size, 0])
            T.copy(post_layer_mix_ub, post_layer_mix[pid * token_block_size, 0])
            T.copy(comb_res_mix_ub, comb_res_mix[pid * token_block_size, 0])


@tilelang.jit(target='pto')
def mhc_pre_split_mixes_fwd_simd_mhc4_pto(
    input_mixes,
    mhc_scale,
    mhc_base,
    pre_layer_mix,
    post_layer_mix,
    comb_res_mix,
    mhc_post_mult_value: float,
    mhc_pre_eps: float,
    token_block_size: int,
    num_stages: int,
    num_vec_cores: int,
):
    """64-lane packed SimdVF mhc=4 forward via T.Parallel.

    Packs 16 tokens x 4 columns per 64-lane vector for pre/post and 4 tokens x
    16 columns per 64-lane vector for comb, achieving 100% lane utilization and
    100% contiguous 64-lane vstores (0 vscatters, 0 scratch buffers, 0 SimtVF).
    """
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = 4
    mhc_mult2 = 16
    mhc_mult3 = 24
    assert token_block_size % 16 == 0, 'mhc=4 SIMD forward requires token_block_size divisible by 16'

    input_mixes: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[(mhc_mult3,), T.float32]
    pre_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    comb_res_mix: T.Tensor[(num_tokens, mhc_mult2), T.float32]

    num_pre_vecs = token_block_size // 16
    num_comb_vecs = token_block_size // 4

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((8,), T.float32)
        base_ub = T.alloc_shared((mhc_mult3,), T.float32)
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub)

        input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), T.float32)
        pre_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        comb_res_mix_ub = T.alloc_shared((token_block_size, mhc_mult2), T.float32)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: num_stages,
                pre_layer_mix_ub: num_stages,
                post_layer_mix_ub: num_stages,
                comb_res_mix_ub: num_stages,
            }
        )
        pre_flat = T.Tensor((token_block_size * mhc_mult,), T.float32, data=pre_layer_mix_ub.data, scope='shared.dyn')
        post_flat = T.Tensor((token_block_size * mhc_mult,), T.float32, data=post_layer_mix_ub.data, scope='shared.dyn')
        comb_flat = T.Tensor((token_block_size * mhc_mult2,), T.float32, data=comb_res_mix_ub.data, scope='shared.dyn')

        for pid in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, core_id, num_stages=num_stages):
            T.copy(input_mixes[pid * token_block_size, 0], input_mixes_ub)

            with T.SimdVF(lanes=_VEC):
                for lane in T.Parallel(_VEC):
                    # Gather each packed bias vector once per tile and reuse it across iterations.
                    s0, s1, s2 = scale_ub[0], scale_ub[1], scale_ub[2]
                    pre_b = base_ub[lane & 3]
                    post_b = base_ub[4 + (lane & 3)]
                    comb_b = base_ub[8 + (lane & 15)]

                    for v in T.serial(num_pre_vecs):
                        pre_val = input_mixes_ub[v * 16 + (lane >> 2), lane & 3] * s0 + pre_b
                        pre_flat[v * _VEC + lane] = 1.0 / (T.exp(0.0 - pre_val) + 1.0) + mhc_pre_eps

                        post_val = input_mixes_ub[v * 16 + (lane >> 2), (lane & 3) + 4] * s1 + post_b
                        post_flat[v * _VEC + lane] = (1.0 / (T.exp(0.0 - post_val) + 1.0)) * mhc_post_mult_value

                    for v in T.serial(num_comb_vecs):
                        comb_flat[v * _VEC + lane] = input_mixes_ub[v * 4 + (lane >> 4), (lane & 15) + 8] * s2 + comb_b

            T.copy(pre_layer_mix_ub, pre_layer_mix[pid * token_block_size, 0])
            T.copy(post_layer_mix_ub, post_layer_mix[pid * token_block_size, 0])
            T.copy(comb_res_mix_ub, comb_res_mix[pid * token_block_size, 0])


@tilelang.jit(target='pto')
def mhc_pre_split_mixes_bwd_pto(
    pre_layer_mix_grad,
    post_layer_mix_grad,
    comb_res_mix_grad,
    input_mixes,
    post_layer_mix,
    mhc_scale,
    mhc_base,
    input_mixes_grad,
    mhc_scale_grad_partial,
    mhc_base_grad_partial,
    mhc_post_mult_value: float,
    token_block_size: int,
    dtype: T.dtype,
    num_vec_cores: int,
):
    """Generic SimdVF backward implementation using 2D group reducers."""
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = T.const('mhc_mult')
    mhc_mult2 = T.const('mhc_mult2')
    mhc_mult3 = T.const('mhc_mult3')

    pre_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), dtype]
    post_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), dtype]
    comb_res_mix_grad: T.Tensor[(num_tokens, mhc_mult2), dtype]
    input_mixes: T.Tensor[(num_tokens, mhc_mult3), dtype]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), dtype]
    mhc_scale: T.Tensor[(3,), dtype]
    mhc_base: T.Tensor[(mhc_mult3,), dtype]
    input_mixes_grad: T.Tensor[(num_tokens, mhc_mult3), dtype]
    mhc_scale_grad_partial: T.Tensor[(num_vec_cores, 3), dtype]
    mhc_base_grad_partial: T.Tensor[(num_vec_cores, mhc_mult3), dtype]

    with T.Kernel(num_vec_cores) as pid:
        scale_ub = T.alloc_shared((16,), dtype)
        base_ub = T.alloc_shared((_align16(mhc_mult),), dtype)

        input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), dtype)
        input_mixes_grad_ub = T.alloc_shared((token_block_size, mhc_mult3), dtype)
        pre_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
        post_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
        post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
        comb_res_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult2), dtype)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: 2,
                input_mixes_grad_ub: 2,
                pre_layer_mix_grad_ub: 2,
                post_layer_mix_grad_ub: 2,
                post_layer_mix_ub: 2,
                comb_res_mix_grad_ub: 2,
            }
        )

        scale_acc_ub = T.alloc_shared((16,), T.float32)
        base_acc_ub = T.alloc_shared((_align16(mhc_mult3),), T.float32)
        s0_tile_ub = T.alloc_shared((1,), T.float32)
        s1_tile_ub = T.alloc_shared((1,), T.float32)
        s2_tile_ub = T.alloc_shared((1,), T.float32)
        b_pre_tile_ub = T.alloc_shared((mhc_mult,), T.float32)
        b_post_tile_ub = T.alloc_shared((mhc_mult,), T.float32)
        b_comb_tile_ub = T.alloc_shared((mhc_mult2,), T.float32)
        scale_final_ub = T.alloc_shared((16,), dtype)
        base_final_ub = T.alloc_shared((_align16(mhc_mult3),), dtype)
        scale_f32_ub = T.alloc_shared((16,), T.float32)
        base_f32_ub = T.alloc_shared((_align16(mhc_mult),), T.float32)

        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base[:mhc_mult], base_ub[:mhc_mult])

        with T.SimdVF(lanes=_VEC):
            T.clear(scale_acc_ub)
            T.clear(base_acc_ub)
            for i in T.Parallel(3):
                scale_f32_ub[i] = _to_f32(scale_ub[i], dtype)
            for j in T.Parallel(mhc_mult):
                base_f32_ub[j] = _to_f32(base_ub[j], dtype)

        for t in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1, num_stages=2):
            T.copy(input_mixes[t * token_block_size, 0], input_mixes_ub)
            T.copy(pre_layer_mix_grad[t * token_block_size, 0], pre_layer_mix_grad_ub)
            T.copy(post_layer_mix_grad[t * token_block_size, 0], post_layer_mix_grad_ub)
            T.copy(post_layer_mix[t * token_block_size, 0], post_layer_mix_ub)
            T.copy(comb_res_mix_grad[t * token_block_size, 0], comb_res_mix_grad_ub)

            with T.SimdVF(lanes=_VEC):
                scale0_red = T.alloc_reducer((1,), T.float32, op='sum')
                scale1_red = T.alloc_reducer((1,), T.float32, op='sum')
                scale2_red = T.alloc_reducer((1,), T.float32, op='sum')
                base_pre_red = T.alloc_reducer((mhc_mult,), T.float32, op='sum')
                base_post_red = T.alloc_reducer((mhc_mult,), T.float32, op='sum')
                base_comb_red = T.alloc_reducer((mhc_mult2,), T.float32, op='sum')
                T.reducer_init(scale0_red)
                T.reducer_init(scale1_red)
                T.reducer_init(scale2_red)
                T.reducer_init(base_pre_red)
                T.reducer_init(base_post_red)
                T.reducer_init(base_comb_red)

                for j, i1 in T.Parallel(mhc_mult, token_block_size):
                    is_valid = i1 < (num_tokens - t * token_block_size)
                    raw_pre_inp = _to_f32(input_mixes_ub[i1, j], dtype)
                    raw_pre_grad = _to_f32(pre_layer_mix_grad_ub[i1, j], dtype)
                    pre_inp = T.Select(is_valid, raw_pre_inp, 0.0)
                    pre_act = 1.0 / (T.exp(0.0 - (pre_inp * scale_f32_ub[0] + base_f32_ub[j])) + 1.0)
                    pre_g = T.Select(is_valid, raw_pre_grad * pre_act * (1.0 - pre_act), 0.0)
                    input_mixes_grad_ub[i1, j] = _from_f32(pre_g * scale_f32_ub[0], dtype)
                    T.reducer_update(scale0_red[0], pre_g * pre_inp)
                    T.reducer_update(base_pre_red[j], pre_g)

                    raw_post_inp = _to_f32(input_mixes_ub[i1, j + mhc_mult], dtype)
                    raw_post_act = _to_f32(post_layer_mix_ub[i1, j], dtype)
                    raw_post_grad = _to_f32(post_layer_mix_grad_ub[i1, j], dtype)
                    post_inp = T.Select(is_valid, raw_post_inp, 0.0)
                    post_act = T.Select(is_valid, raw_post_act, 0.0)
                    post_g = T.Select(
                        is_valid,
                        raw_post_grad * post_act * (1.0 - post_act * (1.0 / mhc_post_mult_value)),
                        0.0,
                    )
                    input_mixes_grad_ub[i1, j + mhc_mult] = _from_f32(post_g * scale_f32_ub[1], dtype)
                    T.reducer_update(scale1_red[0], post_g * post_inp)
                    T.reducer_update(base_post_red[j], post_g)

                for j, i1 in T.Parallel(mhc_mult2, token_block_size):
                    is_valid = i1 < (num_tokens - t * token_block_size)
                    raw_comb_inp = _to_f32(input_mixes_ub[i1, j + mhc_mult * 2], dtype)
                    raw_comb_grad = _to_f32(comb_res_mix_grad_ub[i1, j], dtype)
                    comb_inp = T.Select(is_valid, raw_comb_inp, 0.0)
                    comb_g = T.Select(is_valid, raw_comb_grad, 0.0)
                    input_mixes_grad_ub[i1, j + mhc_mult * 2] = _from_f32(comb_g * scale_f32_ub[2], dtype)
                    T.reducer_update(scale2_red[0], comb_g * comb_inp)
                    T.reducer_update(base_comb_red[j], comb_g)

                T.finalize_reducer(scale0_red, s0_tile_ub)
                T.finalize_reducer(scale1_red, s1_tile_ub)
                T.finalize_reducer(scale2_red, s2_tile_ub)
                T.finalize_reducer(base_pre_red, b_pre_tile_ub)
                T.finalize_reducer(base_post_red, b_post_tile_ub)
                T.finalize_reducer(base_comb_red, b_comb_tile_ub)

                for i in T.Parallel(1):
                    scale_acc_ub[0] = scale_acc_ub[0] + s0_tile_ub[i]
                    scale_acc_ub[1] = scale_acc_ub[1] + s1_tile_ub[i]
                    scale_acc_ub[2] = scale_acc_ub[2] + s2_tile_ub[i]
                for j in T.Parallel(mhc_mult):
                    base_acc_ub[j] = base_acc_ub[j] + b_pre_tile_ub[j]
                    base_acc_ub[j + mhc_mult] = base_acc_ub[j + mhc_mult] + b_post_tile_ub[j]
                for j in T.Parallel(mhc_mult2):
                    base_acc_ub[j + mhc_mult * 2] = base_acc_ub[j + mhc_mult * 2] + b_comb_tile_ub[j]

            T.copy(input_mixes_grad_ub, input_mixes_grad[t * token_block_size, 0])

        with T.SimdVF(lanes=_VEC):
            for i in T.Parallel(3):
                scale_final_ub[i] = _from_f32(scale_acc_ub[i], dtype)
            for j in T.Parallel(mhc_mult3):
                base_final_ub[j] = _from_f32(base_acc_ub[j], dtype)
        T.copy(scale_final_ub[:3], mhc_scale_grad_partial[pid, :], l2_cache_ctrl='NORMAL_FV')
        T.copy(base_final_ub[:mhc_mult3], mhc_base_grad_partial[pid, :], l2_cache_ctrl='NORMAL_FV')


@tilelang.jit(target='pto')
def mhc_pre_split_mixes_bwd_mhc4_pto(
    pre_layer_mix_grad,
    post_layer_mix_grad,
    comb_res_mix_grad,
    input_mixes,
    post_layer_mix,
    mhc_scale,
    mhc_base,
    input_mixes_grad,
    mhc_scale_grad_partial,
    mhc_base_grad_partial,
    mhc_post_mult_value: float,
    token_block_size: int,
    num_stages: int,
    num_vec_cores: int,
):
    """64-lane packed SimdVF mhc=4 backward via T.Parallel.

    Packs 16 tokens x 4 columns (pre/post) and 4 tokens x 16 columns (comb) per
    64-lane vector:
    - pre/post/comb upstream gradients and post activations are read via
      contiguous 64-lane vloads (replacing 28 vgathers);
    - scale and base gradient partials stay in 6 private vector registers across
      each token block (0 scratch buffers, 0 per-block reduce passes);
    - ragged tail tokens are masked in register via T.Select (0 per-block SimtVF
      zeroing passes or SIMT/SIMD mode switches).
    """
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = 4
    mhc_mult2 = 16
    mhc_mult3 = 24
    assert token_block_size % 16 == 0, 'mhc=4 SIMD backward requires token_block_size divisible by 16'

    pre_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), T.float32]
    post_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), T.float32]
    comb_res_mix_grad: T.Tensor[(num_tokens, mhc_mult2), T.float32]
    input_mixes: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[(mhc_mult3,), T.float32]
    input_mixes_grad: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    mhc_scale_grad_partial: T.Tensor[(num_vec_cores, 3), T.float32]
    mhc_base_grad_partial: T.Tensor[(num_vec_cores, mhc_mult3), T.float32]

    num_pre_vecs = token_block_size // 16
    num_comb_vecs = token_block_size // 4

    with T.Kernel(num_vec_cores) as pid:
        scale_ub = T.alloc_shared((8,), T.float32)
        base_ub = T.alloc_shared((8,), T.float32)
        input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), T.float32)
        input_mixes_grad_ub = T.alloc_shared((token_block_size, mhc_mult3), T.float32)
        pre_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        post_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        comb_res_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult2), T.float32)
        scale_grad_acc_ub = T.alloc_shared((3, _VEC), T.float32)
        base_grad_acc_ub = T.alloc_shared((3, _VEC), T.float32)
        scale_grad_out_ub = T.alloc_shared((8,), T.float32)
        base_grad_out_ub = T.alloc_shared((mhc_mult3,), T.float32)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: num_stages,
                input_mixes_grad_ub: num_stages,
                pre_layer_mix_grad_ub: num_stages,
                post_layer_mix_grad_ub: num_stages,
                post_layer_mix_ub: num_stages,
                comb_res_mix_grad_ub: num_stages,
            }
        )
        pre_grad_flat = T.Tensor((token_block_size * mhc_mult,), T.float32, data=pre_layer_mix_grad_ub.data, scope='shared.dyn')
        post_grad_flat = T.Tensor((token_block_size * mhc_mult,), T.float32, data=post_layer_mix_grad_ub.data, scope='shared.dyn')
        post_act_flat = T.Tensor((token_block_size * mhc_mult,), T.float32, data=post_layer_mix_ub.data, scope='shared.dyn')
        comb_grad_flat = T.Tensor((token_block_size * mhc_mult2,), T.float32, data=comb_res_mix_grad_ub.data, scope='shared.dyn')
        scale_out_view = T.Tensor((3,), T.float32, data=scale_grad_out_ub.data, scope='shared.dyn')
        base_acc_flat = T.Tensor((3 * _VEC,), T.float32, data=base_grad_acc_ub.data, scope='shared.dyn')

        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base[:mhc_mult], base_ub[:mhc_mult])

        with T.SimdVF(lanes=_VEC):
            T.clear(scale_grad_acc_ub)
            T.clear(base_grad_acc_ub)

        for t in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1, num_stages=num_stages):
            T.copy(input_mixes[t * token_block_size, 0], input_mixes_ub)
            T.copy(pre_layer_mix_grad[t * token_block_size, 0], pre_layer_mix_grad_ub)
            T.copy(post_layer_mix_grad[t * token_block_size, 0], post_layer_mix_grad_ub)
            T.copy(post_layer_mix[t * token_block_size, 0], post_layer_mix_ub)
            T.copy(comb_res_mix_grad[t * token_block_size, 0], comb_res_mix_grad_ub)

            with T.SimdVF(lanes=_VEC):
                for lane in T.Parallel(_VEC):
                    # Hoist loop-invariant UB loads outside T.serial so ptoas does not
                    # emit VST_LD barriers after vscatter on every serial iteration.
                    valid_tokens = num_tokens - t * token_block_size
                    s0, s1, s2 = scale_ub[0], scale_ub[1], scale_ub[2]
                    pre_b = base_ub[lane & 3]

                    sc0 = T.alloc_var(T.float32, init=scale_grad_acc_ub[0, lane])
                    sc1 = T.alloc_var(T.float32, init=scale_grad_acc_ub[1, lane])
                    sc2 = T.alloc_var(T.float32, init=scale_grad_acc_ub[2, lane])
                    bs0 = T.alloc_var(T.float32, init=base_grad_acc_ub[0, lane])
                    bs1 = T.alloc_var(T.float32, init=base_grad_acc_ub[1, lane])
                    bs2 = T.alloc_var(T.float32, init=base_grad_acc_ub[2, lane])

                    for v in T.serial(num_pre_vecs):
                        tok = v * 16 + (lane >> 2)
                        is_valid = tok < valid_tokens

                        raw_pre_inp = input_mixes_ub[tok, lane & 3]
                        pre_inp = T.Select(is_valid, raw_pre_inp, 0.0)
                        pre_act = 1.0 / (T.exp(0.0 - (pre_inp * s0 + pre_b)) + 1.0)
                        pre_g = T.Select(is_valid, pre_grad_flat[v * _VEC + lane] * pre_act * (1.0 - pre_act), 0.0)
                        input_mixes_grad_ub[tok, lane & 3] = pre_g * s0
                        sc0 = sc0 + pre_g * pre_inp
                        bs0 = bs0 + pre_g

                        raw_post_inp = input_mixes_ub[tok, (lane & 3) + 4]
                        post_inp = T.Select(is_valid, raw_post_inp, 0.0)
                        post_act = T.Select(is_valid, post_act_flat[v * _VEC + lane], 0.0)
                        post_g = T.Select(
                            is_valid,
                            post_grad_flat[v * _VEC + lane] * post_act * (1.0 - post_act * (1.0 / mhc_post_mult_value)),
                            0.0,
                        )
                        input_mixes_grad_ub[tok, (lane & 3) + 4] = post_g * s1
                        sc1 = sc1 + post_g * post_inp
                        bs1 = bs1 + post_g

                    for v in T.serial(num_comb_vecs):
                        tok = v * 4 + (lane >> 4)
                        is_valid_c = tok < valid_tokens
                        raw_comb_inp = input_mixes_ub[tok, (lane & 15) + 8]
                        comb_inp = T.Select(is_valid_c, raw_comb_inp, 0.0)
                        comb_g = T.Select(is_valid_c, comb_grad_flat[v * _VEC + lane], 0.0)
                        input_mixes_grad_ub[tok, (lane & 15) + 8] = comb_g * s2
                        sc2 = sc2 + comb_g * comb_inp
                        bs2 = bs2 + comb_g

                    scale_grad_acc_ub[0, lane] = sc0
                    scale_grad_acc_ub[1, lane] = sc1
                    scale_grad_acc_ub[2, lane] = sc2
                    base_grad_acc_ub[0, lane] = bs0
                    base_grad_acc_ub[1, lane] = bs1
                    base_grad_acc_ub[2, lane] = bs2

            T.copy(input_mixes_grad_ub, input_mixes_grad[t * token_block_size, 0])

        with T.SimdVF(lanes=_VEC):
            T.reduce_sum(scale_grad_acc_ub, scale_out_view, dim=1)
            for stride in (32, 16, 8):
                for k in T.Parallel(stride):
                    base_grad_acc_ub[0, k] = base_grad_acc_ub[0, k] + base_grad_acc_ub[0, k + stride]
                    base_grad_acc_ub[1, k] = base_grad_acc_ub[1, k] + base_grad_acc_ub[1, k + stride]
            for stride in (32, 16):
                for k in T.Parallel(stride):
                    base_grad_acc_ub[2, k] = base_grad_acc_ub[2, k] + base_grad_acc_ub[2, k + stride]
            for j in T.Parallel(mhc_mult3):
                pre_sum = base_acc_flat[j & 3] + base_acc_flat[(j & 3) + 4]
                post_sum = base_acc_flat[64 + (j & 3)] + base_acc_flat[64 + (j & 3) + 4]
                comb_sum = base_acc_flat[128 + ((j - 8) & 15)]
                base_grad_out_ub[j] = T.Select(j < 4, pre_sum, T.Select(j < 8, post_sum, comb_sum))

        T.copy(scale_grad_out_ub[:3], mhc_scale_grad_partial[pid, :], l2_cache_ctrl='NORMAL_FV')
        T.copy(base_grad_out_ub, mhc_base_grad_partial[pid, :], l2_cache_ctrl='NORMAL_FV')
