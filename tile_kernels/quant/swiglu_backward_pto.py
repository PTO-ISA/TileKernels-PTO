import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from tile_kernels.quant.common import CastOutputConfig, get_packed_ue8m0_pack_factor, get_sf_shape
from tile_kernels.utils import align


@tilelang.jit(target='pto')
def get_swiglu_backward_kernel_pto(
    hidden: int,
    num_experts: int,
    alignment: int,
    with_weight: bool,
    with_routed_scaling: bool,
    use_clamp: bool,
    x_dtype: T.dtype,
    act_x_grad_dtype: T.dtype,
    out_config: CastOutputConfig,
    do_recompute: bool,
    num_vec_cores: int,
):
    num_stages = 2

    with_quant = out_config.with_sf
    out_dtype = T.bfloat16 if with_quant else out_config.dtype

    if with_quant:
        assert x_dtype == T.float8_e4m3fn
        assert out_config.dtype == T.float8_e4m3fn
        assert out_config.sf_block == (1, 32)
        assert not out_config.use_packed_ue8m0 or out_config.round_sf
    else:
        assert x_dtype in (T.bfloat16, T.float32)
        assert out_dtype in (T.bfloat16, T.float32)
    assert hidden % 128 == 0

    # Keep each SF column at the 32-byte DMA granularity.
    block_m = (16 if out_config.use_packed_ue8m0 else 8) if with_quant else 1
    if num_experts:
        assert alignment % block_m == 0, f'Ascend swiglu backward requires alignment % {block_m} == 0, got {alignment}'

    vec_size = 64
    block_k = min(hidden, 4096)
    while hidden % block_k != 0:
        block_k -= vec_size
    assert block_k >= 128 and hidden % block_k == 0

    pack_factor = get_packed_ue8m0_pack_factor() if with_quant and out_config.use_packed_ue8m0 else 1
    num_hidden_blocks = hidden // block_k
    num_groups = hidden // 32 if with_quant else 0
    num_block_groups = block_k // 32 if with_quant else 0
    num_stored_groups = num_groups // pack_factor
    num_stored_block_groups = num_block_groups // pack_factor
    # Pad each hidden block to one full vector store.
    sf_block_stride = align(num_stored_block_groups, vec_size // pack_factor) if with_quant else 0
    sf_half_stride = sf_block_stride * num_hidden_blocks
    sf_row_stride = sf_half_stride * 2
    num_scale_vectors = (num_block_groups + vec_size - 1) // vec_size if with_quant else 0
    sf_storage_dtype = T.uint16 if out_config.use_packed_ue8m0 else T.float32
    stored_groups_per_vector = vec_size * pack_factor // block_m
    # Pad transpose UB to avoid unsupported partial-vector PAT_VL masks.
    aligned_num_stored_block_groups = align(num_stored_block_groups, stored_groups_per_vector)

    num_expanded_tokens = T.dynamic('num_expanded_tokens')
    out_sf_stride = T.dynamic('out_sf_stride')
    x_sf_shape = (num_expanded_tokens, num_groups * 2) if with_quant else (1, 1)
    out_sf_shape = get_sf_shape((num_expanded_tokens, hidden * 2), out_config) if with_quant else (1, 1)
    x_grad_fp8_shape = (num_expanded_tokens, hidden * 2) if with_quant else (1, 1)

    @T.macro
    def init_transpose_indices(indices):
        with T.SimdVF(lanes=128 if out_config.use_packed_ue8m0 else 64):
            for i in T.Parallel(128 if out_config.use_packed_ue8m0 else 64):
                indices[i] = T.cast((i % block_m) * sf_row_stride + i // block_m,
                                    'uint16' if out_config.use_packed_ue8m0 else 'uint32')

    @T.macro
    def transpose_sf(src, dst, indices, source_col):
        with T.SimdVF(lanes=128 if out_config.use_packed_ue8m0 else 64):
            for output_vector in T.unroll((num_stored_block_groups + stored_groups_per_vector - 1) // stored_groups_per_vector, explicit=True):
                for i in T.Parallel(128 if out_config.use_packed_ue8m0 else 64):
                    group_base = output_vector * stored_groups_per_vector
                    dst[group_base + i // block_m, i % block_m] = src[i % block_m, source_col + group_base + i // block_m]


    @T.prim_func
    def swiglu_backward_kernel_pto(
        x: T.Tensor[(num_expanded_tokens, hidden * 2), x_dtype],
        x_sf: T.Tensor[x_sf_shape, T.float32],
        act_x_grad: T.Tensor[(num_expanded_tokens, hidden), act_x_grad_dtype],
        topk_weights: T.Tensor[(num_expanded_tokens,), T.float32],
        routed_scaling_factor: T.float32,
        psum_num_tokens_per_expert: T.Tensor[(num_experts,), T.int32],
        out: T.Tensor[(num_expanded_tokens, hidden), out_dtype],
        x_grad_fp8: T.Tensor[x_grad_fp8_shape, out_config.dtype],
        x_grad_fp8_sf: T.StridedTensor[out_sf_shape, (out_sf_stride, 1), out_config.sf_dtype],
        x_grad: T.Tensor[(num_expanded_tokens, hidden * 2), out_dtype],
        weight_grad: T.Tensor[(num_expanded_tokens,), T.float32],
        clamp_value: T.float32,
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_k,), x_dtype)
            y_ub = T.alloc_shared((block_k,), x_dtype)
            grad_ub = T.alloc_shared((block_k,), act_x_grad_dtype)
            x_grad_ub = T.alloc_shared((block_k,), out_dtype)
            y_grad_ub = T.alloc_shared((block_k,), out_dtype)
            if with_quant:
                x_sf_ub = T.alloc_shared((sf_block_stride * pack_factor,), T.float32)
                y_sf_ub = T.alloc_shared((sf_block_stride * pack_factor,), T.float32)
                x_grad_f32_ub = T.alloc_shared((block_k,), T.float32)
                y_grad_f32_ub = T.alloc_shared((block_k,), T.float32)
                x_grad_fp8_ub = T.alloc_shared((block_k,), T.float8_e4m3fn)
                y_grad_fp8_ub = T.alloc_shared((block_k,), T.float8_e4m3fn)
                # Reused for expanded input scales, amax, and inverse scales.
                x_quant_scratch_ub = T.alloc_shared((sf_block_stride * pack_factor * 4,), T.float32)
                y_quant_scratch_ub = T.alloc_shared((sf_block_stride * pack_factor * 4,), T.float32)
                # Packed SF is written as bytes and transposed through a uint16 view.
                sf_dense_ub = T.alloc_shared((block_m, sf_row_stride), sf_storage_dtype)
                if out_config.use_packed_ue8m0:
                    sf_dense_u8 = T.Tensor((block_m, sf_row_stride * 2), T.uint8, sf_dense_ub.data)
                if out_config.use_tma_aligned_col_major_sf:
                    x_sf_out_ub = T.alloc_shared((aligned_num_stored_block_groups, block_m), sf_storage_dtype)
                    y_sf_out_ub = T.alloc_shared((aligned_num_stored_block_groups, block_m), sf_storage_dtype)
                    transpose_indices_ub = T.alloc_shared((vec_size * pack_factor,), T.uint16 if out_config.use_packed_ue8m0 else T.uint32)

            if with_weight:
                weight_acc_ub = T.alloc_shared((block_m, vec_size), T.float32)
                weight_out_ub = T.alloc_shared((vec_size,), T.float32)
            if do_recompute:
                act_out_ub = T.alloc_shared((block_k,), out_dtype)
            if num_experts:
                psum_ub = T.alloc_shared((num_experts,), T.int32)

            versions = {
                x_ub: num_stages,
                y_ub: num_stages,
                grad_ub: num_stages,
                x_grad_ub: num_stages,
                y_grad_ub: num_stages,
            }
            if with_quant:
                versions.update(
                    {
                        x_sf_ub: num_stages,
                        y_sf_ub: num_stages,
                        # Vector-local scratch does not need MTE overlap versions.
                        x_grad_f32_ub: 1,
                        y_grad_f32_ub: 1,
                        x_grad_fp8_ub: num_stages,
                        y_grad_fp8_ub: num_stages,
                        x_quant_scratch_ub: 1,
                        y_quant_scratch_ub: 1,
                        sf_dense_ub: 1,
                    }
                )
            if with_quant and out_config.use_tma_aligned_col_major_sf:
                versions[x_sf_out_ub] = 1
                versions[y_sf_out_ub] = 1
                versions[transpose_indices_ub] = 1
            if with_weight:
                versions[weight_acc_ub] = 1
                versions[weight_out_ub] = num_stages
            if do_recompute:
                versions[act_out_ub] = num_stages
            if num_experts:
                versions[psum_ub] = 1
            T.annotate_buffer_versions(versions)

            if with_quant and out_config.use_tma_aligned_col_major_sf:
                init_transpose_indices(transpose_indices_ub)
            if num_experts:
                T.copy(psum_num_tokens_per_expert, psum_ub[:num_experts])
                expert_id = T.alloc_var(T.int32, init=0)
                valid_token_end = T.alloc_var(T.int32, init=0)

            num_token_blocks = num_expanded_tokens // block_m
            blocks_per_core = num_token_blocks // num_vec_cores
            num_long_cores = num_token_blocks % num_vec_cores
            # Assign contiguous block ranges per core to spread concurrent GM traffic across L2 home paths.
            core_block_start = core_id * blocks_per_core + T.min(core_id, num_long_cores)

            for scheduler_pid in T.Persistent(
                [num_token_blocks],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                wave = scheduler_pid // num_vec_cores
                token_block = core_block_start + wave
                token_base = token_block * block_m
                if num_experts:
                    while expert_id < num_experts and token_base >= align(psum_ub[expert_id], alignment):
                        expert_id += 1
                    if expert_id < num_experts:
                        valid_token_end = psum_ub[expert_id]
                    else:
                        valid_token_end = 0

                for hidden_block in range(num_hidden_blocks):
                    col_offset = hidden_block * block_k
                    sf_offset = hidden_block * num_block_groups
                    sf_block_offset = hidden_block * sf_block_stride

                    for row in T.serial(block_m):
                        token_id = token_base + row
                        valid_token_f32 = T.alloc_var(T.float32, init=1.0)
                        if num_experts:
                            valid_token_f32 = T.cast(expert_id < num_experts and token_id < valid_token_end, T.float32)

                        effective_weight = T.alloc_var(T.float32, init=valid_token_f32)
                        if with_weight:
                            effective_weight = topk_weights[token_id] * valid_token_f32
                            if with_routed_scaling:
                                effective_weight = effective_weight * routed_scaling_factor

                        T.copy(x[token_id, col_offset : col_offset + block_k], x_ub)
                        T.copy(x[token_id, hidden + col_offset : hidden + col_offset + block_k], y_ub)
                        if with_quant:
                            T.copy(x_sf[token_id, sf_offset : sf_offset + num_block_groups], x_sf_ub[:num_block_groups])
                            T.copy(x_sf[token_id, num_groups + sf_offset : num_groups + sf_offset + num_block_groups], y_sf_ub[:num_block_groups])
                        T.copy(act_x_grad[token_id, col_offset : col_offset + block_k], grad_ub)

                        with T.SimdVF(lanes=vec_size):
                            if with_weight:
                                weight_sum = T.alloc_reducer((1,), T.float32, op='sum')
                                weight_scalar = T.alloc_local((1,), T.float32)
                                T.reducer_init(weight_sum)
                            for lane in T.Parallel(vec_size):
                                if with_weight:
                                    weight_acc = T.alloc_var(T.float32, init=0.0)
                                    if num_hidden_blocks > 1:
                                        if hidden_block != 0:
                                            weight_acc = weight_acc_ub[row, lane]
                                for vector in T.serial(block_k // vec_size):
                                    col = vector * vec_size + lane
                                    x_value = T.cast(x_ub[col], 'float32')
                                    y_value = T.cast(y_ub[col], 'float32')
                                    if with_quant:
                                        x_value = x_value * x_sf_ub[col // 32]
                                        y_value = y_value * y_sf_ub[col // 32]
                                    grad = T.cast(grad_ub[col], 'float32')
                                    if use_clamp:
                                        x_above_limit = x_value > clamp_value
                                        y_above_limit = y_value > clamp_value
                                        y_below_limit = y_value < -clamp_value
                                        x_compute_value = T.Select(x_above_limit, clamp_value, x_value)
                                        y_compute_value = T.Select(y_above_limit, clamp_value, T.Select(y_below_limit, -clamp_value, y_value))
                                    else:
                                        x_compute_value = x_value
                                        y_compute_value = y_value
                                    denominator = T.exp(-x_compute_value) + T.float32(1.0)
                                    # Preserve VMI's sigmoid neighbour test and fused residuals.
                                    z = T.div_ftz(T.float32(1.0), denominator)
                                    residual = T.call_intrin('float32', 'tirx.fma', z, -denominator, T.float32(1.0))
                                    residual_bits = T.reinterpret(residual, 'int32')
                                    delta = (residual_bits >> 31) | T.int32(1)
                                    adjacent = T.reinterpret(T.reinterpret(z, 'int32') + delta, 'float32')
                                    adjacent_residual = T.call_intrin('float32', 'tirx.fma', adjacent, -denominator, T.float32(1.0))
                                    take_adjacent = ((residual + adjacent_residual > T.float32(0.0)) != (residual_bits < 0)) & (z != T.float32(0.0))
                                    sigmoid = T.Select(take_adjacent, adjacent, z)
                                    if with_weight or do_recompute:
                                        # Recompute uses its own quotient and residual tie rule.
                                        quotient = T.div_ftz(x_compute_value, denominator)
                                        q_pre = T.reinterpret(T.reinterpret(quotient, 'int32') - T.int32(1), 'float32')
                                        q_next = T.reinterpret(T.reinterpret(quotient, 'int32') + T.int32(1), 'float32')
                                        r = T.abs(T.call_intrin('float32', 'tirx.fma', quotient, -denominator, x_compute_value))
                                        r_pre = T.abs(T.call_intrin('float32', 'tirx.fma', q_pre, -denominator, x_compute_value))
                                        r_next = T.abs(T.call_intrin('float32', 'tirx.fma', q_next, -denominator, x_compute_value))
                                        best_r = T.Select(r_pre <= r, r_pre, r)
                                        best_q = T.Select(r_pre <= r, q_pre, quotient)
                                        corrected = T.Select(r_next < best_r, q_next, best_q)
                                        act_value = T.Select(quotient == T.float32(0.0), quotient, corrected) * y_compute_value
                                    if with_weight:
                                        contribution = grad * act_value
                                        if num_experts:
                                            contribution = contribution * valid_token_f32
                                        weight_acc += contribution
                                    grad_ws = (grad * effective_weight) * sigmoid
                                    inner = T.float32(1.0) + x_compute_value * (T.float32(1.0) - sigmoid)
                                    x_grad_value = (grad_ws * y_compute_value) * inner
                                    y_grad_value = grad_ws * x_compute_value
                                    if use_clamp:
                                        x_grad_value = T.Select(x_above_limit, T.float32(0.0), x_grad_value)
                                        y_grad_value = T.Select(T.abs(y_value) > clamp_value, T.float32(0.0), y_grad_value)
                                    if with_quant:
                                        x_grad_f32_ub[col] = x_grad_value
                                        y_grad_f32_ub[col] = y_grad_value
                                    else:
                                        x_grad_ub[col] = T.cast(x_grad_value, 'bfloat16', sat=False) if out_dtype == T.bfloat16 else x_grad_value
                                        y_grad_ub[col] = T.cast(y_grad_value, 'bfloat16', sat=False) if out_dtype == T.bfloat16 else y_grad_value
                                    if do_recompute:
                                        act_out_ub[col] = T.cast(act_value * effective_weight, 'bfloat16', sat=False) if out_dtype == T.bfloat16 else act_value * effective_weight
                                if with_weight:
                                    T.reducer_update(weight_sum[0], weight_acc)
                                    weight_acc_ub[row, lane] = weight_acc
                            if with_weight:
                                T.finalize_reducer(weight_sum, weight_scalar)
                                for i in T.Parallel(1):
                                    weight_out_ub[i] = weight_scalar[0] * routed_scaling_factor if with_routed_scaling else weight_scalar[0]
                            if with_quant:
                                S.mem_bar('VST_VLD')
                                # Views retain the original scratch buffers and versions.
                                x_grad_groups = T.Tensor((num_block_groups, 32), T.float32, x_grad_f32_ub.data)
                                y_grad_groups = T.Tensor((num_block_groups, 32), T.float32, y_grad_f32_ub.data)
                                x_amax_groups = T.Tensor((num_block_groups,), T.float32, x_quant_scratch_ub.data)
                                y_amax_groups = T.Tensor((num_block_groups,), T.float32, y_quant_scratch_ub.data)
                                T.reduce_absmax(x_grad_groups, x_amax_groups, dim=1)
                                T.reduce_absmax(y_grad_groups, y_amax_groups, dim=1)
                                S.mem_bar('VST_VLD')
                                for i in T.Parallel(num_scale_vectors * vec_size):
                                    x_amax = T.max(x_quant_scratch_ub[i], T.float32(out_config.clamp_min_value))
                                    y_amax = T.max(y_quant_scratch_ub[i], T.float32(out_config.clamp_min_value))
                                    if out_config.round_sf:
                                        x_exp = (T.reinterpret(x_amax, 'uint32') + T.uint32(0x001FFFFF)) & T.uint32(0x7F800000)
                                        y_exp = (T.reinterpret(y_amax, 'uint32') + T.uint32(0x001FFFFF)) & T.uint32(0x7F800000)
                                        x_scale = T.reinterpret(x_exp - T.uint32(0x04000000), 'float32')
                                        y_scale = T.reinterpret(y_exp - T.uint32(0x04000000), 'float32')
                                        x_inv = T.reinterpret(T.uint32(0x83000000) - x_exp, 'float32')
                                        y_inv = T.reinterpret(T.uint32(0x83000000) - y_exp, 'float32')
                                    else:
                                        x_scale = x_amax / T.float32(448.0)
                                        y_scale = y_amax / T.float32(448.0)
                                        x_inv = T.float32(448.0) / x_amax
                                        y_inv = T.float32(448.0) / y_amax
                                    x_quant_scratch_ub[i] = x_inv
                                    y_quant_scratch_ub[i] = y_inv
                                    if num_experts:
                                        x_scale = x_scale * valid_token_f32
                                        y_scale = y_scale * valid_token_f32
                                    if out_config.use_packed_ue8m0:
                                        sf_dense_u8[row, sf_block_offset * 2 + i] = T.cast(T.reinterpret(x_scale, 'uint32') >> 23, 'uint8', sat=False)
                                        sf_dense_u8[row, sf_half_stride * 2 + sf_block_offset * 2 + i] = T.cast(T.reinterpret(y_scale, 'uint32') >> 23, 'uint8', sat=False)
                                    else:
                                        sf_dense_ub[row, sf_block_offset + i] = x_scale
                                        sf_dense_ub[row, sf_half_stride + sf_block_offset + i] = y_scale
                                S.mem_bar('VST_VLD')
                                for i in T.Parallel(block_k):
                                    x_value = x_grad_f32_ub[i]
                                    y_value = y_grad_f32_ub[i]
                                    x_scaled = x_value * x_quant_scratch_ub[i // 32]
                                    y_scaled = y_value * y_quant_scratch_ub[i // 32]
                                    x_grad_ub[i] = T.cast(x_value, 'bfloat16', sat=False)
                                    y_grad_ub[i] = T.cast(y_value, 'bfloat16', sat=False)
                                    if num_experts:
                                        x_scaled = T.Select(valid_token_f32 > T.float32(0.0), x_scaled, T.float32(0.0))
                                        y_scaled = T.Select(valid_token_f32 > T.float32(0.0), y_scaled, T.float32(0.0))
                                    x_grad_fp8_ub[i] = T.cast(x_scaled, 'float8_e4m3fn', round='rn', sat=False)
                                    y_grad_fp8_ub[i] = T.cast(y_scaled, 'float8_e4m3fn', round='rn', sat=False)

                        T.copy(x_grad_ub, x_grad[token_id, col_offset : col_offset + block_k])
                        T.copy(y_grad_ub, x_grad[token_id, hidden + col_offset : hidden + col_offset + block_k])
                        if with_quant:
                            T.copy(x_grad_fp8_ub, x_grad_fp8[token_id, col_offset : col_offset + block_k])
                            T.copy(y_grad_fp8_ub, x_grad_fp8[token_id, hidden + col_offset : hidden + col_offset + block_k])
                        if do_recompute:
                            T.copy(act_out_ub, out[token_id, col_offset : col_offset + block_k])
                        if with_weight and hidden_block + 1 == num_hidden_blocks:
                            T.copy(weight_out_ub[:1], weight_grad[token_id : token_id + 1])

                if with_quant:
                    if out_config.use_packed_ue8m0:
                        if out_config.use_tma_aligned_col_major_sf:
                            output_sf = T.Tensor((num_stored_groups * 2, num_expanded_tokens), T.uint16, x_grad_fp8_sf.data)
                        else:
                            output_sf = T.Tensor((num_expanded_tokens, num_stored_groups * 2), T.uint16, x_grad_fp8_sf.data)
                    else:
                        output_sf = x_grad_fp8_sf

                    for output_block in range(num_hidden_blocks):
                        sf_source_offset = output_block * sf_block_stride
                        sf_output_offset = output_block * num_stored_block_groups
                        if out_config.use_tma_aligned_col_major_sf:
                            transpose_sf(sf_dense_ub, x_sf_out_ub, transpose_indices_ub, sf_source_offset)
                            T.copy(x_sf_out_ub[0:num_stored_block_groups, 0:block_m], output_sf[sf_output_offset, token_base])
                            transpose_sf(sf_dense_ub, y_sf_out_ub, transpose_indices_ub, sf_half_stride + sf_source_offset)
                            T.copy(y_sf_out_ub[0:num_stored_block_groups, 0:block_m], output_sf[num_stored_groups + sf_output_offset, token_base])
                        else:
                            T.copy(
                                sf_dense_ub[0:block_m, sf_source_offset : sf_source_offset + num_stored_block_groups],
                                output_sf[token_base, sf_output_offset],
                            )
                            T.copy(
                                sf_dense_ub[
                                    0:block_m,
                                    sf_half_stride + sf_source_offset : sf_half_stride + sf_source_offset + num_stored_block_groups,
                                ],
                                output_sf[token_base, num_stored_groups + sf_output_offset],
                            )

    return swiglu_backward_kernel_pto
