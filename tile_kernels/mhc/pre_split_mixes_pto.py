import tilelang
from tilelang.ascend import language as T

_VEC = 64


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
    """Generic fallback: SimtVF implementation for arbitrary mhc_mult / dtype."""
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = T.const('mhc_mult')
    mhc_mult2 = T.const('mhc_mult2')
    mhc_mult3 = T.const('mhc_mult3')

    input_mixes: T.Tensor[(num_tokens, mhc_mult3), dtype]
    mhc_scale: T.Tensor[(3,), dtype]
    mhc_base: T.Tensor[mhc_mult3, dtype]
    pre_layer_mix: T.Tensor[(num_tokens, mhc_mult), dtype]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), dtype]
    comb_res_mix: T.Tensor[(num_tokens, mhc_mult2), dtype]

    with T.Kernel(num_vec_cores) as core_id:
        for pid in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, core_id, num_stages=num_stages):
            input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), dtype)
            pre_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
            post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), dtype)
            comb_res_mix_ub = T.alloc_shared((token_block_size, mhc_mult2), dtype)
            T.copy(input_mixes[pid * token_block_size, 0], input_mixes_ub)

            with T.SimtVF(threads=256):
                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        pre_layer_mix_ub[i1, j] = T.sigmoid(input_mixes_ub[i1, j] * mhc_scale[0] + mhc_base[j]) + mhc_pre_eps

                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        post_layer_mix_ub[i1, j] = (
                            T.sigmoid(input_mixes_ub[i1, j + mhc_mult] * mhc_scale[1] + mhc_base[j + mhc_mult]) * mhc_post_mult_value
                        )

                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        comb_res_mix_ub[i1, j] = input_mixes_ub[i1, j + mhc_mult * 2] * mhc_scale[2] + mhc_base[j + mhc_mult * 2]

                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        comb_res_mix_ub[i1, j + mhc_mult] = (
                            input_mixes_ub[i1, j + mhc_mult * 2 + mhc_mult] * mhc_scale[2] + mhc_base[j + mhc_mult * 2 + mhc_mult]
                        )

                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        comb_res_mix_ub[i1, j + mhc_mult * 2] = (
                            input_mixes_ub[i1, j + mhc_mult * 2 + mhc_mult * 2] * mhc_scale[2] + mhc_base[j + mhc_mult * 2 + mhc_mult * 2]
                        )

                for i1, j in T.Parallel(token_block_size, mhc_mult):
                    i = pid * token_block_size + i1
                    if i < num_tokens:
                        comb_res_mix_ub[i1, j + mhc_mult * 3] = (
                            input_mixes_ub[i1, j + mhc_mult * 2 + mhc_mult * 3] * mhc_scale[2] + mhc_base[j + mhc_mult * 2 + mhc_mult * 3]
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
    100% contiguous 64-lane vstores (0 vscatters, 0 scratch buffers).
    """
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = 4
    mhc_mult2 = 16
    mhc_mult3 = 24
    assert token_block_size % 16 == 0, 'mhc=4 SIMD forward requires token_block_size divisible by 16'

    input_mixes: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[mhc_mult3, T.float32]
    pre_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    comb_res_mix: T.Tensor[(num_tokens, mhc_mult2), T.float32]

    num_pre_vecs = token_block_size // 16
    num_comb_vecs = token_block_size // 4

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((3, 8), T.float32)
        base_ub = T.alloc_shared((mhc_mult3, 8), T.float32)
        base_vec_ub = T.alloc_shared((3, _VEC), T.float32)

        with T.SimtVF(threads=32):
            for i in T.Parallel(3):
                scale_ub[i, 0] = mhc_scale[i]
            for i in T.Parallel(mhc_mult3):
                base_ub[i, 0] = mhc_base[i]

        # Pre-expand the 3 lane-repeating base vectors once per core.
        with T.SimdVF(lanes=_VEC):
            for lane in T.Parallel(_VEC):
                col3 = lane & 3
                col15 = lane & 15
                base_vec_ub[0, lane] = base_ub[col3, 0]
                base_vec_ub[1, lane] = base_ub[col3 + 4, 0]
                base_vec_ub[2, lane] = base_ub[col15 + 8, 0]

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
                    col3 = lane & 3
                    col15 = lane & 15
                    tok_in16 = lane >> 2
                    tok_in4 = lane >> 4
                    s0 = scale_ub[0, 0]
                    s1 = scale_ub[1, 0]
                    s2 = scale_ub[2, 0]
                    pre_b = base_vec_ub[0, lane]
                    post_b = base_vec_ub[1, lane]
                    comb_b = base_vec_ub[2, lane]

                    for v in T.serial(num_pre_vecs):
                        tok = v * 16 + tok_in16
                        pre_val = input_mixes_ub[tok, col3] * s0 + pre_b
                        pre_sig = T.float32(1.0) / (T.exp(T.float32(0.0) - pre_val) + T.float32(1.0))
                        pre_flat[v * _VEC + lane] = pre_sig + T.float32(mhc_pre_eps)

                        post_val = input_mixes_ub[tok, col3 + 4] * s1 + post_b
                        post_sig = T.float32(1.0) / (T.exp(T.float32(0.0) - post_val) + T.float32(1.0))
                        post_flat[v * _VEC + lane] = post_sig * T.float32(mhc_post_mult_value)

                    for v in T.serial(num_comb_vecs):
                        tok = v * 4 + tok_in4
                        comb_flat[v * _VEC + lane] = input_mixes_ub[tok, col15 + 8] * s2 + comb_b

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
    """Generic fallback: SimtVF implementation for arbitrary mhc_mult / dtype."""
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
    mhc_base: T.Tensor[mhc_mult3, dtype]
    input_mixes_grad: T.Tensor[(num_tokens, mhc_mult3), dtype]
    mhc_scale_grad_partial: T.Tensor[(num_vec_cores, 3), dtype]
    mhc_base_grad_partial: T.Tensor[(num_vec_cores, mhc_mult3), dtype]

    with T.Kernel(num_vec_cores) as pid:
        with T.SimtVF(threads=256):
            scale_grad_0 = T.alloc_reducer(1, dtype, op='sum')
            scale_grad_1 = T.alloc_reducer(1, dtype, op='sum')
            scale_grad_2 = T.alloc_reducer(1, dtype, op='sum')
            base_grad_reducer = T.alloc_reducer(mhc_mult3, dtype, op='sum')
            scale_grad_0_frag = T.alloc_fragment(1, dtype)
            scale_grad_1_frag = T.alloc_fragment(1, dtype)
            scale_grad_2_frag = T.alloc_fragment(1, dtype)
            base_grad_frag = T.alloc_fragment(mhc_mult3, dtype)
            T.reducer_init(scale_grad_0)
            T.reducer_init(scale_grad_1)
            T.reducer_init(scale_grad_2)
            T.reducer_init(base_grad_reducer)

            for t in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1):
                grad_frag = T.alloc_fragment((token_block_size, mhc_mult3), dtype)

                for i1, j in T.Parallel(token_block_size, mhc_mult3):
                    i = t * token_block_size + i1
                    if i < num_tokens:
                        inp = input_mixes[i, j]
                        if j < mhc_mult:
                            pre_act = T.sigmoid(inp * mhc_scale[0] + mhc_base[j])
                            grad_frag[i1, j] = pre_layer_mix_grad[i, j] * pre_act * (1 - pre_act)
                        if j >= mhc_mult and j < mhc_mult * 2:
                            post_act = post_layer_mix[i, j - mhc_mult]
                            grad_frag[i1, j] = post_layer_mix_grad[i, j - mhc_mult] * post_act * (1 - post_act / mhc_post_mult_value)
                        if j >= mhc_mult * 2:
                            grad_frag[i1, j] = comb_res_mix_grad[i, j - mhc_mult * 2]

                for i1, j in T.Parallel(token_block_size, mhc_mult3):
                    i = t * token_block_size + i1
                    if i < num_tokens:
                        inp = input_mixes[i, j]
                        if j < mhc_mult:
                            T.reducer_update(scale_grad_0[0], grad_frag[i1, j] * inp)
                            T.reducer_update(base_grad_reducer[j], grad_frag[i1, j])
                            input_mixes_grad[i, j] = grad_frag[i1, j] * mhc_scale[0]
                        if j >= mhc_mult and j < mhc_mult * 2:
                            T.reducer_update(scale_grad_1[0], grad_frag[i1, j] * inp)
                            T.reducer_update(base_grad_reducer[j], grad_frag[i1, j])
                            input_mixes_grad[i, j] = grad_frag[i1, j] * mhc_scale[1]
                        if j >= mhc_mult * 2:
                            T.reducer_update(scale_grad_2[0], grad_frag[i1, j] * inp)
                            T.reducer_update(base_grad_reducer[j], grad_frag[i1, j])
                            input_mixes_grad[i, j] = grad_frag[i1, j] * mhc_scale[2]

            T.finalize_reducer(scale_grad_0, scale_grad_0_frag)
            T.finalize_reducer(scale_grad_1, scale_grad_1_frag)
            T.finalize_reducer(scale_grad_2, scale_grad_2_frag)
            T.finalize_reducer(base_grad_reducer, base_grad_frag)
            mhc_scale_grad_partial[pid, 0] = scale_grad_0_frag[0]
            mhc_scale_grad_partial[pid, 1] = scale_grad_1_frag[0]
            mhc_scale_grad_partial[pid, 2] = scale_grad_2_frag[0]
            T.copy(base_grad_frag, mhc_base_grad_partial[pid, :])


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
    inv_post_mult = 1.0 / mhc_post_mult_value

    pre_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), T.float32]
    post_layer_mix_grad: T.Tensor[(num_tokens, mhc_mult), T.float32]
    comb_res_mix_grad: T.Tensor[(num_tokens, mhc_mult2), T.float32]
    input_mixes: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    post_layer_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[mhc_mult3, T.float32]
    input_mixes_grad: T.Tensor[(num_tokens, mhc_mult3), T.float32]
    mhc_scale_grad_partial: T.Tensor[(num_vec_cores, 3), T.float32]
    mhc_base_grad_partial: T.Tensor[(num_vec_cores, mhc_mult3), T.float32]

    num_pre_vecs = token_block_size // 16
    num_comb_vecs = token_block_size // 4

    with T.Kernel(num_vec_cores) as pid:
        meta_ub = T.alloc_shared((8,), T.int32)
        scale_ub = T.alloc_shared((3, 8), T.float32)
        base_ub = T.alloc_shared((mhc_mult3, 8), T.float32)
        base_vec_ub = T.alloc_shared((1, _VEC), T.float32)
        input_mixes_ub = T.alloc_shared((token_block_size, mhc_mult3), T.float32)
        input_mixes_grad_ub = T.alloc_shared((token_block_size, mhc_mult3), T.float32)
        pre_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        post_layer_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        post_layer_mix_ub = T.alloc_shared((token_block_size, mhc_mult), T.float32)
        comb_res_mix_grad_ub = T.alloc_shared((token_block_size, mhc_mult2), T.float32)
        scale_grad_acc_ub = T.alloc_shared((3, _VEC), T.float32)
        base_grad_acc_ub = T.alloc_shared((3, _VEC), T.float32)
        scale_grad_out_ub = T.alloc_shared((8,), T.float32)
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

        with T.SimtVF(threads=32):
            for i in T.Parallel(8):
                meta_ub[i] = num_tokens
            for i in T.Parallel(3):
                scale_ub[i, 0] = mhc_scale[i]
            for i in T.Parallel(mhc_mult3):
                base_ub[i, 0] = mhc_base[i]

        with T.SimdVF(lanes=_VEC):
            T.clear(scale_grad_acc_ub)
            T.clear(base_grad_acc_ub)
            for lane in T.Parallel(_VEC):
                base_vec_ub[0, lane] = base_ub[lane & 3, 0]

        for t_blk in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1, num_stages=num_stages):
            T.copy(input_mixes[t_blk * token_block_size, 0], input_mixes_ub)
            T.copy(pre_layer_mix_grad[t_blk * token_block_size, 0], pre_layer_mix_grad_ub)
            T.copy(post_layer_mix_grad[t_blk * token_block_size, 0], post_layer_mix_grad_ub)
            T.copy(post_layer_mix[t_blk * token_block_size, 0], post_layer_mix_ub)
            T.copy(comb_res_mix_grad[t_blk * token_block_size, 0], comb_res_mix_grad_ub)

            with T.SimdVF(lanes=_VEC):
                for lane in T.Parallel(_VEC):
                    valid_tokens = meta_ub[0] - t_blk * token_block_size
                    col3 = lane & 3
                    col15 = lane & 15
                    tok_in16 = lane >> 2
                    tok_in4 = lane >> 4
                    s0 = scale_ub[0, 0]
                    s1 = scale_ub[1, 0]
                    s2 = scale_ub[2, 0]
                    pre_b = base_vec_ub[0, lane]

                    sc0 = T.alloc_var(T.float32, init=scale_grad_acc_ub[0, lane])
                    sc1 = T.alloc_var(T.float32, init=scale_grad_acc_ub[1, lane])
                    sc2 = T.alloc_var(T.float32, init=scale_grad_acc_ub[2, lane])
                    bs0 = T.alloc_var(T.float32, init=base_grad_acc_ub[0, lane])
                    bs1 = T.alloc_var(T.float32, init=base_grad_acc_ub[1, lane])
                    bs2 = T.alloc_var(T.float32, init=base_grad_acc_ub[2, lane])

                    for v in T.serial(num_pre_vecs):
                        tok = v * 16 + tok_in16
                        is_valid = tok < valid_tokens

                        raw_pre_inp = input_mixes_ub[tok, col3]
                        pre_inp = T.Select(is_valid, raw_pre_inp, T.float32(0.0))
                        pre_g_out = pre_grad_flat[v * _VEC + lane]
                        pre_act = T.float32(1.0) / (T.exp(T.float32(0.0) - (pre_inp * s0 + pre_b)) + T.float32(1.0))
                        pre_g = T.Select(is_valid, pre_g_out * pre_act * (T.float32(1.0) - pre_act), T.float32(0.0))
                        input_mixes_grad_ub[tok, col3] = pre_g * s0
                        sc0 = sc0 + pre_g * pre_inp
                        bs0 = bs0 + pre_g

                        raw_post_inp = input_mixes_ub[tok, col3 + 4]
                        post_inp = T.Select(is_valid, raw_post_inp, T.float32(0.0))
                        post_g_out = post_grad_flat[v * _VEC + lane]
                        post_act = T.Select(is_valid, post_act_flat[v * _VEC + lane], T.float32(0.0))
                        post_g = T.Select(
                            is_valid,
                            post_g_out * post_act * (T.float32(1.0) - post_act * T.float32(inv_post_mult)),
                            T.float32(0.0),
                        )
                        input_mixes_grad_ub[tok, col3 + 4] = post_g * s1
                        sc1 = sc1 + post_g * post_inp
                        bs1 = bs1 + post_g

                    for v in T.serial(num_comb_vecs):
                        tok = v * 4 + tok_in4
                        is_valid_c = tok < valid_tokens
                        raw_comb_inp = input_mixes_ub[tok, col15 + 8]
                        comb_inp = T.Select(is_valid_c, raw_comb_inp, T.float32(0.0))
                        comb_g_out = comb_grad_flat[v * _VEC + lane]
                        comb_g = T.Select(is_valid_c, comb_g_out, T.float32(0.0))
                        input_mixes_grad_ub[tok, col15 + 8] = comb_g * s2
                        sc2 = sc2 + comb_g * comb_inp
                        bs2 = bs2 + comb_g

                    scale_grad_acc_ub[0, lane] = sc0
                    scale_grad_acc_ub[1, lane] = sc1
                    scale_grad_acc_ub[2, lane] = sc2
                    base_grad_acc_ub[0, lane] = bs0
                    base_grad_acc_ub[1, lane] = bs1
                    base_grad_acc_ub[2, lane] = bs2

            T.copy(input_mixes_grad_ub, input_mixes_grad[t_blk * token_block_size, 0])

        with T.SimdVF(lanes=_VEC):
            T.reduce_sum(scale_grad_acc_ub, scale_out_view, dim=1)

        with T.SimtVF(threads=32):
            for i in T.Parallel(3):
                mhc_scale_grad_partial[pid, i] = scale_out_view[i]
            for i in T.Parallel(mhc_mult):
                mhc_base_grad_partial[pid, i] = sum((base_grad_acc_ub[0, r * mhc_mult + i] for r in range(1, 16)), base_grad_acc_ub[0, i])
                mhc_base_grad_partial[pid, 4 + i] = sum((base_grad_acc_ub[1, r * mhc_mult + i] for r in range(1, 16)), base_grad_acc_ub[1, i])
            for i in T.Parallel(mhc_mult2):
                mhc_base_grad_partial[pid, 8 + i] = (
                    base_grad_acc_ub[2, i]
                    + base_grad_acc_ub[2, 16 + i]
                    + base_grad_acc_ub[2, 32 + i]
                    + base_grad_acc_ub[2, 48 + i]
                )
