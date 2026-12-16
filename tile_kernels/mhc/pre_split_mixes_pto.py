import tilelang
from tilelang.ascend import language as T

_VEC = 64


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _to_f32(x, dtype):
    return x if dtype == T.float32 else T.cast(x, T.float32)


def _from_f32(x, dtype):
    return x if dtype == T.float32 else T.cast(x, dtype)


def _divmod_const(idx, divisor: int, max_idx: int):
    if divisor == 1:
        return idx, 0
    if (divisor & (divisor - 1)) == 0:
        shift = divisor.bit_length() - 1
        return idx >> shift, idx & (divisor - 1)
    shift = (max(max_idx, 1) * divisor).bit_length()
    magic = (1 << shift) // divisor + 1
    q = (idx * magic) >> shift
    return q, idx - q * divisor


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

    in_elems = token_block_size * mhc_mult3
    pre_elems = token_block_size * mhc_mult
    comb_elems = token_block_size * mhc_mult2

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((16,), dtype)
        base_ub = T.alloc_shared((_align16(mhc_mult3),), dtype)
        base_pre_rep_ub = T.alloc_shared((_align16(pre_elems),), T.float32)
        base_post_rep_ub = T.alloc_shared((_align16(pre_elems),), T.float32)
        base_comb_rep_ub = T.alloc_shared((_align16(comb_elems),), T.float32)
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub[:mhc_mult3])

        with T.SimdVF(lanes=_VEC):
            for k in T.Parallel(pre_elems):
                _, col = _divmod_const(k, mhc_mult, pre_elems)
                base_pre_rep_ub[k] = _to_f32(base_ub[col], dtype)
                base_post_rep_ub[k] = _to_f32(base_ub[mhc_mult + col], dtype)
            for k in T.Parallel(comb_elems):
                _, col = _divmod_const(k, mhc_mult2, comb_elems)
                base_comb_rep_ub[k] = _to_f32(base_ub[2 * mhc_mult + col], dtype)

        input_mixes_ub = T.alloc_shared((_align16(in_elems),), dtype)
        pre_layer_mix_ub = T.alloc_shared((_align16(pre_elems),), dtype)
        post_layer_mix_ub = T.alloc_shared((_align16(pre_elems),), dtype)
        comb_res_mix_ub = T.alloc_shared((_align16(comb_elems),), dtype)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: num_stages,
                pre_layer_mix_ub: num_stages,
                post_layer_mix_ub: num_stages,
                comb_res_mix_ub: num_stages,
            }
        )

        for pid in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, core_id, num_stages=num_stages):
            row = pid * token_block_size
            valid_rows = T.min(token_block_size, num_tokens - row)
            T.copy(input_mixes[row : row + valid_rows, :], input_mixes_ub[: valid_rows * mhc_mult3])

            with T.SimdVF(lanes=_VEC):
                for k in T.Parallel(pre_elems):
                    tok, col = _divmod_const(k, mhc_mult, pre_elems)
                    pre_val = _to_f32(input_mixes_ub[tok * mhc_mult3 + col], dtype) * _to_f32(scale_ub[0], dtype) + base_pre_rep_ub[k]
                    pre_layer_mix_ub[k] = _from_f32(1.0 / (T.exp(-pre_val) + 1.0) + mhc_pre_eps, dtype)

                    post_val = (
                        _to_f32(input_mixes_ub[tok * mhc_mult3 + mhc_mult + col], dtype) * _to_f32(scale_ub[1], dtype) + base_post_rep_ub[k]
                    )
                    post_layer_mix_ub[k] = _from_f32((1.0 / (T.exp(-post_val) + 1.0)) * mhc_post_mult_value, dtype)

                for k in T.Parallel(comb_elems):
                    tok, col = _divmod_const(k, mhc_mult2, comb_elems)
                    comb_res_mix_ub[k] = _from_f32(
                        _to_f32(input_mixes_ub[tok * mhc_mult3 + 2 * mhc_mult + col], dtype) * _to_f32(scale_ub[2], dtype)
                        + base_comb_rep_ub[k],
                        dtype,
                    )

            T.copy(pre_layer_mix_ub[: valid_rows * mhc_mult], pre_layer_mix[row : row + valid_rows, :])
            T.copy(post_layer_mix_ub[: valid_rows * mhc_mult], post_layer_mix[row : row + valid_rows, :])
            T.copy(comb_res_mix_ub[: valid_rows * mhc_mult2], comb_res_mix[row : row + valid_rows, :])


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
        base_vec_ub = T.alloc_shared((3, _VEC), T.float32)
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub)

        with T.SimdVF(lanes=_VEC):
            for lane in T.Parallel(_VEC):
                base_vec_ub[0, lane] = base_ub[lane & 3]
                base_vec_ub[1, lane] = base_ub[(lane & 3) + 4]
                base_vec_ub[2, lane] = base_ub[(lane & 15) + 8]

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
                    # Hoist loop-invariant UB loads outside T.serial so they stay in
                    # registers across all serial iterations instead of reloading UB.
                    s0, s1, s2 = scale_ub[0], scale_ub[1], scale_ub[2]
                    pre_b, post_b, comb_b = base_vec_ub[0, lane], base_vec_ub[1, lane], base_vec_ub[2, lane]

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
    """Generic SimdVF backward implementation for arbitrary mhc_mult / dtype."""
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

    in_elems = token_block_size * mhc_mult3
    pre_elems = token_block_size * mhc_mult
    comb_elems = token_block_size * mhc_mult2
    pre_elems_pad = _align16(pre_elems)
    comb_elems_pad = _align16(comb_elems)
    mhc_mult3_pad = _align16(mhc_mult3)
    num_stages = 2

    with T.Kernel(num_vec_cores) as pid:
        meta_ub = T.alloc_shared((8,), T.int32)
        scale_ub = T.alloc_shared((16,), dtype)
        base_ub = T.alloc_shared((mhc_mult3_pad,), dtype)
        base_pre_rep_ub = T.alloc_shared((pre_elems_pad,), T.float32)

        input_mixes_ub = T.alloc_shared((_align16(in_elems),), dtype)
        input_grad_ub = T.alloc_shared((_align16(in_elems),), dtype)
        pre_grad_ub = T.alloc_shared((pre_elems_pad,), dtype)
        post_grad_ub = T.alloc_shared((pre_elems_pad,), dtype)
        post_mix_ub = T.alloc_shared((pre_elems_pad,), dtype)
        comb_grad_ub = T.alloc_shared((comb_elems_pad,), dtype)
        T.annotate_buffer_versions(
            {
                input_mixes_ub: num_stages,
                input_grad_ub: num_stages,
                pre_grad_ub: num_stages,
                post_grad_ub: num_stages,
                post_mix_ub: num_stages,
                comb_grad_ub: num_stages,
            }
        )

        scale_acc_ub = T.alloc_shared((3, comb_elems_pad), T.float32)
        base_acc_ub = T.alloc_shared((token_block_size, mhc_mult3_pad), T.float32)
        scale_final_f32_ub = T.alloc_shared((16,), T.float32)
        base_final_f32_ub = T.alloc_shared((mhc_mult3_pad,), T.float32)
        scale_final_ub = T.alloc_shared((16,), dtype)
        base_final_ub = T.alloc_shared((mhc_mult3_pad,), dtype)
        scale_final_view = T.Tensor((3,), T.float32, data=scale_final_f32_ub.data, scope='shared.dyn')

        with T.SimtVF(threads=32):
            for i in T.Parallel(8):
                meta_ub[i] = num_tokens
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub[:mhc_mult3])

        with T.SimdVF(lanes=_VEC):
            T.clear(scale_acc_ub)
            T.clear(base_acc_ub)
            for k in T.Parallel(pre_elems):
                _, col = _divmod_const(k, mhc_mult, pre_elems)
                base_pre_rep_ub[k] = _to_f32(base_ub[col], dtype)

        for t in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1, num_stages=num_stages):
            row = t * token_block_size
            valid_rows = T.min(token_block_size, num_tokens - row)
            T.copy(input_mixes[row : row + valid_rows, :], input_mixes_ub[: valid_rows * mhc_mult3])
            T.copy(pre_layer_mix_grad[row : row + valid_rows, :], pre_grad_ub[: valid_rows * mhc_mult])
            T.copy(post_layer_mix_grad[row : row + valid_rows, :], post_grad_ub[: valid_rows * mhc_mult])
            T.copy(post_layer_mix[row : row + valid_rows, :], post_mix_ub[: valid_rows * mhc_mult])
            T.copy(comb_res_mix_grad[row : row + valid_rows, :], comb_grad_ub[: valid_rows * mhc_mult2])

            with T.SimdVF(lanes=_VEC):
                for k in T.Parallel(pre_elems):
                    tok, col = _divmod_const(k, mhc_mult, pre_elems)
                    is_valid = tok < (meta_ub[0] - t * token_block_size)

                    raw_pre_inp = _to_f32(input_mixes_ub[tok * mhc_mult3 + col], dtype)
                    pre_inp = T.Select(is_valid, raw_pre_inp, 0.0)
                    pre_act = 1.0 / (T.exp(0.0 - (pre_inp * _to_f32(scale_ub[0], dtype) + base_pre_rep_ub[k])) + 1.0)
                    pre_g = T.Select(is_valid, _to_f32(pre_grad_ub[k], dtype) * pre_act * (1.0 - pre_act), 0.0)
                    input_grad_ub[tok * mhc_mult3 + col] = _from_f32(pre_g * _to_f32(scale_ub[0], dtype), dtype)
                    scale_acc_ub[0, k] = scale_acc_ub[0, k] + pre_g * pre_inp
                    base_acc_ub[tok, col] = base_acc_ub[tok, col] + pre_g

                    raw_post_inp = _to_f32(input_mixes_ub[tok * mhc_mult3 + mhc_mult + col], dtype)
                    post_inp = T.Select(is_valid, raw_post_inp, 0.0)
                    post_act = T.Select(is_valid, _to_f32(post_mix_ub[k], dtype), 0.0)
                    post_g = T.Select(
                        is_valid,
                        _to_f32(post_grad_ub[k], dtype) * post_act * (1.0 - post_act * (1.0 / mhc_post_mult_value)),
                        0.0,
                    )
                    input_grad_ub[tok * mhc_mult3 + mhc_mult + col] = _from_f32(post_g * _to_f32(scale_ub[1], dtype), dtype)
                    scale_acc_ub[1, k] = scale_acc_ub[1, k] + post_g * post_inp
                    base_acc_ub[tok, mhc_mult + col] = base_acc_ub[tok, mhc_mult + col] + post_g

                for k in T.Parallel(comb_elems):
                    tok, col = _divmod_const(k, mhc_mult2, comb_elems)
                    is_valid_c = tok < (meta_ub[0] - t * token_block_size)
                    raw_comb_inp = _to_f32(input_mixes_ub[tok * mhc_mult3 + 2 * mhc_mult + col], dtype)
                    comb_inp = T.Select(is_valid_c, raw_comb_inp, 0.0)
                    comb_g = T.Select(is_valid_c, _to_f32(comb_grad_ub[k], dtype), 0.0)
                    input_grad_ub[tok * mhc_mult3 + 2 * mhc_mult + col] = _from_f32(comb_g * _to_f32(scale_ub[2], dtype), dtype)
                    scale_acc_ub[2, k] = scale_acc_ub[2, k] + comb_g * comb_inp
                    base_acc_ub[tok, 2 * mhc_mult + col] = base_acc_ub[tok, 2 * mhc_mult + col] + comb_g

            T.copy(input_grad_ub[: valid_rows * mhc_mult3], input_mixes_grad[row : row + valid_rows, :])

        with T.SimdVF(lanes=_VEC):
            T.reduce_sum(scale_acc_ub, scale_final_view, dim=1)
            T.reduce_sum(base_acc_ub, base_final_f32_ub, dim=0)
            for i in T.Parallel(3):
                scale_final_ub[i] = _from_f32(scale_final_view[i], dtype)
            for j in T.Parallel(mhc_mult3):
                base_final_ub[j] = _from_f32(base_final_f32_ub[j], dtype)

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
        meta_ub = T.alloc_shared((8,), T.int32)
        scale_ub = T.alloc_shared((8,), T.float32)
        base_ub = T.alloc_shared((mhc_mult3,), T.float32)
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

        with T.SimtVF(threads=32):
            for i in T.Parallel(8):
                meta_ub[i] = num_tokens
        T.copy(mhc_scale, scale_ub[:3])
        T.copy(mhc_base, base_ub)

        with T.SimdVF(lanes=_VEC):
            T.clear(scale_grad_acc_ub)
            T.clear(base_grad_acc_ub)
            for lane in T.Parallel(_VEC):
                base_vec_ub[0, lane] = base_ub[lane & 3]

        for t_blk in T.Persistent([T.ceildiv(num_tokens, token_block_size)], num_vec_cores, pid, group_size=1, num_stages=num_stages):
            T.copy(input_mixes[t_blk * token_block_size, 0], input_mixes_ub)
            T.copy(pre_layer_mix_grad[t_blk * token_block_size, 0], pre_layer_mix_grad_ub)
            T.copy(post_layer_mix_grad[t_blk * token_block_size, 0], post_layer_mix_grad_ub)
            T.copy(post_layer_mix[t_blk * token_block_size, 0], post_layer_mix_ub)
            T.copy(comb_res_mix_grad[t_blk * token_block_size, 0], comb_res_mix_grad_ub)

            with T.SimdVF(lanes=_VEC):
                for lane in T.Parallel(_VEC):
                    # Hoist loop-invariant UB loads outside T.serial so ptoas does not
                    # emit VST_LD barriers after vscatter on every serial iteration.
                    valid_tokens = meta_ub[0] - t_blk * token_block_size
                    s0, s1, s2 = scale_ub[0], scale_ub[1], scale_ub[2]
                    pre_b = base_vec_ub[0, lane]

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

            T.copy(input_mixes_grad_ub, input_mixes_grad[t_blk * token_block_size, 0])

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
