import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from tile_kernels.quant.common import CastOutputConfig, get_packed_ue8m0_pack_factor, get_sf_shape
from tile_kernels.utils import align


@tilelang.jit(target='pto')
def get_swiglu_forward_kernel_pto(
    hidden: int,
    num_experts: int,
    alignment: int,
    with_weight: bool,
    with_routed_scaling: bool,
    clamp_value,
    count_clamp: bool,
    in_dtype: T.dtype,
    out_config: CastOutputConfig,
    num_vec_cores: int,
):
    has_clamp = clamp_value is not None
    has_psum = num_experts > 0

    assert not count_clamp or has_clamp
    assert not with_routed_scaling or with_weight
    assert hidden % 128 == 0, f'Ascend swiglu requires hidden % 128 == 0, got {hidden}'
    assert not out_config.use_tma_aligned_col_major_sf or out_config.use_packed_ue8m0
    if out_config.with_sf:
        assert out_config.sf_block == (1, 32), 'Ascend swiglu only supports sf_block=(1, 32)'

    token_group = 32 if out_config.with_sf and out_config.use_tma_aligned_col_major_sf else 1
    if has_psum:
        assert alignment % token_group == 0, f'Ascend swiglu col-major path requires alignment % {token_group} == 0, got {alignment}'
    use_compact_groups = has_psum and token_group > 1
    # Fast certificate is only enabled for bf16 -> e4m3 with power-of-two sf.
    # It checks that fast and exact division give the same e4m3/sf result;
    # unsafe tokens fall back to exact division.
    use_fast_certificate = in_dtype == T.bfloat16 and out_config.with_sf and out_config.round_sf and out_config.use_tma_aligned_col_major_sf
    num_stages = 3
    # Multiplication by a weight requires a larger certificate error bound.
    certificate_error = 5 if with_weight else 2
    vec_size = 64
    num_vecs = hidden // vec_size
    hidden_aligned = align(hidden, 256)

    num_expanded_tokens = T.dynamic('num_expanded_tokens')
    sf_stride = T.dynamic('sf_stride')
    sf_shape = get_sf_shape((num_expanded_tokens, hidden), out_config) if out_config.with_sf else (1, 1)
    num_groups = hidden // 32
    pack_factor = get_packed_ue8m0_pack_factor()

    @T.macro
    def init_transpose_indices(indices):
        with T.SimdVF(lanes=128):
            for lane in T.Parallel(128):
                row = lane % token_group
                group = lane // token_group
                indices[lane] = T.cast(row * align(num_groups, 64) + group * pack_factor, T.uint16, sat=False)

    @T.macro
    def transpose_packed_scales(src, dst, indices):
        with T.SimdVF(lanes=128):
            groups_per_vector = 128 // token_group
            num_output_values = num_groups // pack_factor * token_group
            num_full_vectors = num_output_values // 128
            num_tail_values = num_output_values % 128
            src_bytes = T.Tensor((token_group * align(num_groups, 64),), T.uint8, src.data)
            dst_words = T.Tensor((num_output_values,), T.uint16, dst.data)
            for vector in T.unroll(num_full_vectors, explicit=True):
                for lane in T.Parallel(128):
                    index = T.cast(vector * groups_per_vector * pack_factor + T.int32(indices[lane]), T.uint16, sat=False)
                    low = T.cast(src_bytes[index], T.uint16)
                    high = T.cast(src_bytes[T.cast(T.int32(index) + 1, T.uint16, sat=False)], T.uint16)
                    dst_words[vector * 128 + lane] = low | (high << T.uint16(8))
            if num_tail_values > 0:
                for lane in T.Parallel(num_tail_values):
                    index = T.cast(num_full_vectors * groups_per_vector * pack_factor + T.int32(indices[lane]), T.uint16, sat=False)
                    low = T.cast(src_bytes[index], T.uint16)
                    high = T.cast(src_bytes[T.cast(T.int32(index) + 1, T.uint16, sat=False)], T.uint16)
                    dst_words[num_full_vectors * 128 + lane] = low | (high << T.uint16(8))

    @T.macro
    def compute_swiglu(xl_ub, xr_ub, values_ub, out_ub, weight, precision, amax_ub, pacc_buf, count_clamp, metric_min, metric_max):
        logical_size = (256 if hidden % 256 == 0 else 128) if out_config.with_sf and not count_clamp else 64
        logical_vectors = hidden // logical_size
        compute_unroll = 1 if logical_size > 64 else 4
        if count_clamp:
            clamp_acc = T.alloc_shared((3, vec_size), T.float32)
            T.clear(clamp_acc)
            S.mem_bar('VST_VLD')
        if metric_min is not None:
            T.reducer_init(metric_min)
            T.reducer_init(metric_max)
        for vector_id in T.serial(logical_vectors, annotations={'pragma_unroll_factor': compute_unroll}):
            col = vector_id * logical_size
            for lane in T.Parallel(logical_size):
                val_l = T.cast(xl_ub[col + lane], T.float32)
                val_r = T.cast(xr_ub[col + lane], T.float32)
                if has_clamp:
                    silu_l = T.min(val_l, T.float32(clamp_value))
                    mul_r = T.max(T.min(val_r, T.float32(clamp_value)), T.float32(-clamp_value))
                else:
                    silu_l = val_l
                    mul_r = val_r
                denominator = T.float32(1.0) + T.exp(T.float32(0.0) - silu_l)
                quotient = T.div_ftz(silu_l, denominator) if precision == 'ftz_true' else silu_l / denominator
                val = quotient * mul_r
                out_val = val * weight if with_weight else val
                if out_config.with_sf:
                    values_ub[col + lane] = out_val
                elif out_config.dtype == T.bfloat16:
                    out_ub[col + lane] = T.cast(out_val, T.bfloat16, round='rn', sat=False)
                else:
                    out_ub[col + lane] = out_val
                if metric_min is not None:
                    metric = T.reinterpret(out_val, T.uint32) & T.uint32(0x7FFFF)
                    T.reducer_update(metric_min[0], metric)
                    T.reducer_update(metric_max[0], metric)
                if count_clamp:
                    clamp_acc[0, lane] += T.Select(val_l > T.float32(clamp_value), T.float32(1), T.float32(0))
                    clamp_acc[1, lane] += T.Select(val_r > T.float32(clamp_value), T.float32(1), T.float32(0))
                    clamp_acc[2, lane] += T.Select(val_r < T.float32(-clamp_value), T.float32(1), T.float32(0))
            if count_clamp:
                S.mem_bar('VST_VLD')
        if count_clamp:
            for i in T.unroll(3, explicit=True):
                for lane in T.Parallel(vec_size):
                    pacc_buf[i, lane] += clamp_acc[i, lane]

        if out_config.with_sf:
            S.mem_bar('VST_VLD')
            groups = T.Tensor((num_groups, 32), T.float32, values_ub.data)
            amax_groups = T.Tensor((num_groups,), T.float32, amax_ub.data)
            T.reduce_absmax(groups, amax_groups, dim=1)
            S.mem_bar('VST_VLD')

    @T.macro
    def quantize_f32(values_ub, amax_ub, inverse_ub, sf_dense_ub, out_ub, token_offset):
        with T.SimdVF(lanes=64):
            for group_batch in T.serial(T.ceildiv(num_groups, 64)):
                for lane in T.Parallel(64):
                    group = group_batch * 64 + lane
                    amax = T.bind(amax_ub[group])
                    clamped_amax = T.max(amax, T.float32(out_config.clamp_min_value))
                    if out_config.round_sf:
                        scale_bits = T.reinterpret(clamped_amax * T.float32(1.0 / 448.0), T.uint32)
                        exponent = ((scale_bits - T.uint32(1)) >> T.uint32(23)) + T.uint32(1)
                        if out_config.use_packed_ue8m0:
                            sf_dense_ub[token_offset, group] = T.cast(exponent, T.uint8, sat=False)
                        else:
                            sf_dense_ub[token_offset, group] = T.reinterpret(exponent << T.uint32(23), T.float32)
                        inverse_ub[group] = T.reinterpret((T.uint32(254) - exponent) << T.uint32(23), T.float32)
                    else:
                        sf_dense_ub[token_offset, group] = clamped_amax / T.float32(448.0)
                        inverse_ub[group] = T.float32(448.0) / clamped_amax

            S.mem_bar('VST_VLD')
            for group_batch in T.unroll(T.ceildiv(num_groups, 64), explicit=True):
                vector_base = group_batch * 32
                for vector in T.serial(T.min(32, num_vecs - vector_base)):
                    col = (vector_base + vector) * vec_size
                    for lane in T.Parallel(vec_size):
                        scaled = values_ub[col + lane] * inverse_ub[(col + lane) // 32]
                        out_ub[col + lane] = T.cast(scaled, T.float8_e4m3fn, round='rn', sat=False)

    @T.macro
    def load_weight(topk_weights, token_id, routed_scaling_factor):
        weight = T.alloc_var(T.float32, init=1.0)
        if with_weight:
            weight = topk_weights[token_id]
            if with_routed_scaling:
                weight = weight * routed_scaling_factor
        return weight

    @T.macro
    def is_valid_token(token_id, expert_id, psum_ub):
        valid = T.alloc_var(T.bool, init=token_id < num_expanded_tokens)
        if has_psum:
            valid = valid and (expert_id < num_experts) and (token_id < psum_ub[expert_id])
        return valid

    @T.macro
    def store_sf_row(sf_dense_ub, out_sf, row, token_id):
        if out_config.with_sf and not out_config.use_tma_aligned_col_major_sf:
            T.copy(sf_dense_ub[row, 0:num_groups], out_sf[token_id, 0])

    @T.macro
    def load_inputs(x_gm, xl, xr, topk_w, rsf, tid):
        weight = load_weight(topk_w, tid, rsf)
        T.copy(x_gm[tid, 0], xl)
        T.copy(x_gm[tid, hidden], xr)
        return weight

    @T.macro
    def finish_token(vals, out, amax, inv, sf, out_gm, out_sf_gm, off, tid, acc_buf, count_clamp):
        if out_config.with_sf:
            quantize_f32(vals, amax, inv, sf, out, off)
        T.copy(out, out_gm[tid, 0])
        store_sf_row(sf, out_sf_gm, off, tid)
        if count_clamp:
            acc_buf[3] += hidden

    @T.prim_func
    def swiglu_forward_kernel(
        x: T.Tensor[(num_expanded_tokens, hidden * 2), in_dtype],
        out: T.Tensor[(num_expanded_tokens, hidden), out_config.dtype],
        out_sf: T.StridedTensor[sf_shape, (sf_stride, 1), out_config.sf_dtype],
        psum_num_tokens_per_expert: T.Tensor[num_experts, T.int32],
        topk_weights: T.Tensor[(num_expanded_tokens,), T.float32],
        routed_scaling_factor: T.float32,
        clamped_count: T.Tensor[(4,), T.int64],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            if count_clamp:
                acc_ub = T.alloc_shared((4,), T.int32)
                pacc_ub = T.alloc_shared((3, vec_size), T.float32)

                for i in T.serial(4):
                    acc_ub[i] = 0
                with T.SimdVF():
                    T.clear(pacc_ub)
            else:
                acc_ub = None
                pacc_ub = None

            if has_psum:
                psum_ub = T.alloc_shared((num_experts,), T.int32)
                T.copy(psum_num_tokens_per_expert, psum_ub)
                expert_id = T.alloc_var(T.int32, init=0)
                if use_compact_groups:
                    group_psum_ub = T.alloc_shared((num_experts,), T.int32)
                    group_psum_ub[0] = T.ceildiv(psum_ub[0], token_group)
                    for expert in T.serial(1, num_experts):
                        expert_start = (psum_ub[expert - 1] + alignment - 1) // alignment * alignment
                        expert_groups = T.ceildiv(psum_ub[expert] - expert_start, token_group)
                        group_psum_ub[expert] = group_psum_ub[expert - 1] + expert_groups

            xl_ub = T.alloc_shared((hidden_aligned,), in_dtype)
            xr_ub = T.alloc_shared((hidden_aligned,), in_dtype)
            out_ub = T.alloc_shared((hidden_aligned,), out_config.dtype)
            values_ub = T.alloc_shared((hidden_aligned,), T.float32)
            if use_fast_certificate:
                xl_fb_ub = T.alloc_shared((hidden_aligned,), in_dtype)
                xr_fb_ub = T.alloc_shared((hidden_aligned,), in_dtype)
                out_fb_ub = T.alloc_shared((hidden_aligned,), out_config.dtype)
                values_fb_ub = T.alloc_shared((hidden_aligned,), T.float32)
            if out_config.with_sf:
                amax_ub = T.alloc_shared((align(num_groups, 64),), T.float32)
                if use_fast_certificate:
                    certificate_ub = T.alloc_shared((token_group, 2), T.uint32)
                inverse_ub = T.alloc_shared((align(num_groups, 64),), T.float32)
                sf_dense_ub = T.alloc_shared(
                    (token_group, align(num_groups, 64)),
                    T.uint8 if out_config.use_packed_ue8m0 else T.float32,
                )
                if out_config.use_tma_aligned_col_major_sf:
                    sf_ub = T.alloc_shared((num_groups // pack_factor, token_group), T.uint16)
                    transpose_indices_ub = T.alloc_shared((128,), T.uint16)
            else:
                amax_ub = None
                inverse_ub = None
                sf_dense_ub = None
            T.annotate_buffer_versions({xl_ub: num_stages, xr_ub: num_stages, out_ub: num_stages})

            if out_config.with_sf and out_config.use_tma_aligned_col_major_sf:
                init_transpose_indices(transpose_indices_ub)

            for pid in T.Persistent(
                [T.ceildiv(num_expanded_tokens, token_group)],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                token_base = T.alloc_var(T.int32, init=pid * token_group)
                if use_compact_groups:
                    while expert_id < num_experts and pid >= group_psum_ub[expert_id]:
                        expert_id += 1
                    expert_group_base = T.alloc_var(T.int32, init=0)
                    expert_token_base = T.alloc_var(T.int32, init=0)
                    if expert_id > 0:
                        expert_group_base = group_psum_ub[expert_id - 1]
                        expert_token_base = (psum_ub[expert_id - 1] + alignment - 1) // alignment * alignment
                    token_base = expert_token_base + (pid - expert_group_base) * token_group
                elif has_psum:
                    while expert_id < num_experts and token_base >= (psum_ub[expert_id] + alignment - 1) // alignment * alignment:
                        expert_id += 1
                if has_psum:
                    valid_group = token_base < num_expanded_tokens and expert_id < num_experts and token_base < psum_ub[expert_id]
                else:
                    valid_group = token_base < num_expanded_tokens

                if valid_group:
                    for token_offset in T.serial(token_group):
                        token_id = T.alloc_var(T.int32, init=token_base + token_offset)
                        valid = is_valid_token(token_id, expert_id if has_psum else 0, psum_ub if has_psum else None)
                        if valid:
                            weight = load_inputs(x, xl_ub, xr_ub, topk_weights, routed_scaling_factor, token_id)
                            with T.SimdVF(lanes=(256 if hidden % 256 == 0 else 128) if out_config.with_sf and not count_clamp else 64):
                                precision = 'ftz_true' if use_fast_certificate else 'exact'
                                if use_fast_certificate:
                                    metric_min = T.alloc_reducer((1,), T.uint32, op='min')
                                    metric_max = T.alloc_reducer((1,), T.uint32, op='max')
                                    cert_min = T.alloc_local((1,), T.uint32)
                                    cert_max = T.alloc_local((1,), T.uint32)
                                else:
                                    metric_min = None
                                    metric_max = None
                                compute_swiglu(
                                    xl_ub, xr_ub, values_ub, out_ub, weight, precision, amax_ub, pacc_ub, count_clamp, metric_min, metric_max
                                )
                                if use_fast_certificate:
                                    T.finalize_reducer(metric_min, cert_min)
                                    T.finalize_reducer(metric_max, cert_max)
                                    for lane in T.Parallel(1):
                                        certificate_ub[token_offset, 0] = cert_min[0]
                                        certificate_ub[token_offset, 1] = cert_max[0]
                            finish_token(
                                values_ub, out_ub, amax_ub, inverse_ub, sf_dense_ub, out, out_sf, token_offset, token_id, acc_ub, count_clamp
                            )

                    if use_fast_certificate:  # fall back to exact vdiv for unsafe tokens
                        for fallback_offset in T.serial(token_group):
                            token_id = T.alloc_var(T.int32, init=token_base + fallback_offset)
                            valid = is_valid_token(token_id, expert_id if has_psum else 0, psum_ub if has_psum else None)
                            unsafe = T.alloc_var(
                                T.bool,
                                init=(
                                    certificate_ub[fallback_offset, 0] <= certificate_error
                                    or certificate_ub[fallback_offset, 1] >= 0x80000 - certificate_error
                                ),
                            )
                            if valid and unsafe:
                                weight = load_inputs(x, xl_fb_ub, xr_fb_ub, topk_weights, routed_scaling_factor, token_id)
                                with T.SimdVF(lanes=256 if hidden % 256 == 0 else 128):
                                    # The first pass already counted clamps.
                                    compute_swiglu(xl_fb_ub, xr_fb_ub, values_fb_ub, out_fb_ub, weight, 'exact', amax_ub, None, False, None, None)
                                finish_token(
                                    values_fb_ub, out_fb_ub, amax_ub, inverse_ub, sf_dense_ub, out, out_sf, fallback_offset, token_id, None, False
                                )

                if out_config.with_sf and out_config.use_tma_aligned_col_major_sf:
                    if valid_group:
                        transpose_packed_scales(sf_dense_ub, sf_ub, transpose_indices_ub)
                        output_sf = T.Tensor((sf_shape[0], sf_shape[1] // pack_factor), T.uint16, out_sf.data)
                        valid_token_end = psum_ub[expert_id] if has_psum else num_expanded_tokens
                        valid_tokens = T.alloc_var(T.int32, init=T.min(token_group, valid_token_end - token_base))
                        T.copy(sf_ub[:, 0:valid_tokens], output_sf[:, token_base : token_base + valid_tokens])

            if count_clamp:
                with T.SimdVF(lanes=64):
                    totals = T.alloc_shared((3,), T.float32)
                    T.reduce_sum(pacc_ub, totals, dim=1)
                    S.mem_bar('VST_VLD')
                    for i in T.Parallel(3):
                        acc_ub[i] = T.cast(totals[i], T.int32, sat=False)

                with T.SimtVF(threads=1):
                    for i in T.serial(4):
                        T.atomic_add(clamped_count[i], T.int64(acc_ub[i]))

    return swiglu_forward_kernel
