"""Per-token (per-row) FP8/FP4 cast on the PTO Parallel pipeline.

Port of `per_token_cast_vmi.py`: everything outside `T.SimdVF` (buffer layout,
`T.Persistent` traversal, `T.copy` staging) is unchanged, and the VMI intrinsics
of each region are re-expressed as `T.Parallel` lane programs. One region per
pass, so the passes do not pay extra VF calls.

Two steps have no Parallel form yet, both marked TODO(tilelang):
  * fp4 data buffers -- `VerifyParallelToPTO` rejects sub-byte element types, so
    the `e2m1` stores only compile in `sf_only` mode;
  * the fp32 divide of the non-rounded sf row -- the Parallel `/` is the ISA
    hardware divide, which is not correctly rounded (see `compute_scale`).
"""

import math

import tilelang
from tilelang.ascend import language as T

from tile_kernels.quant.common import CastInputConfig, CastOutputConfig, get_packed_ue8m0_pack_factor, get_sf_shape
from tile_kernels.utils import align


@tilelang.jit(target='pto')
def get_per_token_cast_kernel_pto(
    hidden: int,
    token_stride: int,
    in_config: CastInputConfig,
    out_config: CastOutputConfig,
    sf_only: bool,
    cast_only: bool,
    stochastic_cast: bool,
    num_vec_cores: int,
):
    num_per_channels = out_config.sf_block[1]
    assert not stochastic_cast
    assert hidden % 128 == 0, 'Ascend per_token_cast hidden must be a multiple of 128'
    assert num_per_channels == 32, 'Ascend per_token_cast currently only supports 32 channels per scale'
    assert not in_config.with_sf or in_config.sf_block[1] == 32, 'Ascend per_token_cast expects 32 channels per input scale'

    quant_max = 6.0 if out_config.dtype == T.float4_e2m1fn else 448.0
    inv_quant_max = 1.0 / quant_max
    pack_factor = get_packed_ue8m0_pack_factor()

    value_dtype = T.float32
    if (
        hidden % 256 == 0
        and not cast_only
        and out_config.use_packed_ue8m0
        and out_config.round_sf
        and (in_config.dtype == T.bfloat16 or in_config.with_sf and in_config.use_packed_ue8m0)
    ):
        value_dtype = T.bfloat16
    if in_config.dtype == T.float8_e4m3fn and value_dtype == T.bfloat16:
        block_m = 16
        block_k_limit = 2048
    else:
        block_m = 32
        block_k_limit = 1024 if value_dtype == T.bfloat16 else 512
    block_k = math.gcd(block_k_limit, hidden)
    log2_block_m = block_m.bit_length() - 1
    num_stages = 2
    num_groups = block_k // num_per_channels
    num_hidden_tiles = hidden // block_k
    sf_stride = 64

    # Lane programs. A region keeps the logical lane count of the VMI vector it
    # replaces (2048-bit register: 64 f32 / 128 16-bit / 256 u8); the Parallel
    # units below may cover a smaller logical vector.
    hidden_lanes = 128                    # 128 columns per f32-domain chunk
    groups_per_hidden_vec = hidden_lanes // num_per_channels
    bf16_lanes = 256                      # 256 columns per bf16-domain chunk
    groups_per_bf16_vec = bf16_lanes // num_per_channels

    num_tokens = T.dynamic('num_tokens')
    out_sf_stride = T.dynamic('out_sf_stride')
    sf_shape = get_sf_shape((num_tokens, hidden), out_config)
    x_sf_shape = get_sf_shape((num_tokens, hidden), in_config) if in_config.with_sf else (1, 1)

    def compute_scale(amax):
        """Per-lane scale/inverse pair (source: `compute_scale` in the VMI kernel)."""
        clamped = T.max(amax, out_config.clamp_min_value)
        if not out_config.round_sf:
            # TODO(tilelang): `/` is the ISA hardware divide here and is not correctly
            # rounded; swap in the exact divide tier once the frontend exposes it.
            return clamped / quant_max, quant_max / clamped
        bits = T.reinterpret(clamped * inv_quant_max, T.uint32)
        exponent = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
        inverse = T.reinterpret((T.uint32(254) - exponent) << 23, T.float32)
        if out_config.use_packed_ue8m0:
            return T.cast(exponent, T.uint8, sat=False), inverse
        return T.reinterpret(exponent << 23, T.float32), inverse

    def f32_to_bf16_round_odd(x):
        """Round-half-to-odd f32 -> bf16 (source: `f32_to_bf16_round_odd`)."""
        bits = T.reinterpret(x, T.uint32)
        low = bits & T.uint32(0xFFFF)
        high = bits >> 16
        return T.reinterpret(T.cast(high | T.min(low, T.uint32(1)), T.uint16, sat=False), T.bfloat16)

    @T.macro
    def init_transpose_indices(indices):
        # Packed sf transposes u16 words (two groups per word), plain sf transposes f32.
        index_dtype = T.uint16 if out_config.use_packed_ue8m0 else T.uint32
        index_lanes = 128 if out_config.use_packed_ue8m0 else 64
        index_stride = sf_stride // pack_factor if out_config.use_packed_ue8m0 else sf_stride
        with T.SimdVF(lanes=index_lanes):
            for lane in T.Parallel(index_lanes):
                indices[lane] = T.cast((lane & (block_m - 1)) * index_stride + (lane >> log2_block_m), index_dtype)

    @T.macro
    def transpose_vectors(src, dst, indices, vector_lanes, num_output_groups):
        """dst[g, m] = src[m, g]: `src`/`dst` are flat views, `indices` the gather table."""
        with T.SimdVF(lanes=vector_lanes):
            groups_per_vector = vector_lanes // block_m
            num_output_values = num_output_groups * block_m
            num_full_vectors = num_output_values // vector_lanes
            num_tail_values = num_output_values % vector_lanes
            for output_vector in T.unroll(num_full_vectors, explicit=True):
                full_group_base = output_vector * groups_per_vector
                for lane in T.Parallel(vector_lanes):
                    dst[full_group_base * block_m + lane] = src[full_group_base + indices[lane]]
            if num_tail_values > 0:
                tail_group_base = num_full_vectors * groups_per_vector
                for lane in T.Parallel(num_tail_values):
                    dst[tail_group_base * block_m + lane] = src[tail_group_base + indices[lane]]

    @T.macro
    def transpose_output_sf(src, dst, indices):
        if out_config.use_packed_ue8m0:
            src_u16 = T.view(src, (block_m * (sf_stride // pack_factor),), T.uint16)
            dst_u16 = T.view(dst, ((num_groups // pack_factor) * block_m,), T.uint16)
            transpose_vectors(src_u16, dst_u16, indices, 128, num_groups // pack_factor)
        else:
            src_f32 = T.view(src, (block_m * sf_stride,), out_config.sf_dtype)
            dst_f32 = T.view(dst, (num_groups * block_m,), out_config.sf_dtype)
            transpose_vectors(src_f32, dst_f32, indices, 64, num_groups)

    @T.macro
    def dequantize_input(x_ub, scales_ub, out_ub):
        if in_config.use_packed_ue8m0:
            # Packed UE8M0: one byte per 32-channel block, contiguous in the single
            # scale row this tile loads (row-major and column-major staging alike).
            scale_bytes = T.view(scales_ub, (align(num_groups, 32),), T.uint8)
        with T.SimdVF(lanes=hidden_lanes):
            for pair in T.serial(block_k // hidden_lanes):
                for col in T.Parallel(hidden_lanes):
                    group = pair * groups_per_hidden_vec + col // num_per_channels
                    if in_config.use_packed_ue8m0:
                        scale = T.reinterpret(T.cast(scale_bytes[group], T.uint16) << 7, T.bfloat16)
                        if value_dtype != T.bfloat16:
                            scale = T.cast(scale, T.float32)
                    else:
                        scale = scales_ub[group]
                        if value_dtype == T.bfloat16:
                            scale = T.cast(scale, T.bfloat16)
                    for row in T.serial(block_m):
                        if value_dtype == T.bfloat16:
                            if in_config.dtype == T.float8_e4m3fn:
                                values = T.cast(T.cast(x_ub[row, pair * hidden_lanes + col], T.float32), T.bfloat16)
                            else:
                                values = T.cast(x_ub[row, pair * hidden_lanes + col], T.bfloat16)
                        else:
                            if in_config.dtype == T.float8_e4m3fn:
                                values = T.cast(x_ub[row, pair * hidden_lanes + col], T.float32)
                            else:
                                values = T.cast(T.cast(x_ub[row, pair * hidden_lanes + col], T.bfloat16), T.float32)
                        out_ub[row, pair * hidden_lanes + col] = values * scale

    @T.macro
    def quantize_bf16(x_ub, amax_ub, sf_inv_ub, sf_dense_ub, out_ub):
        with T.SimdVF(lanes=bf16_lanes):
            # One 32-channel block per Parallel unit (source: `vcmax(group=8)`).
            for row in T.serial(block_m):
                for group in range(num_groups):
                    acc = T.alloc_reducer((1,), T.float32, op='max')
                    amax = T.alloc_local((1,), T.float32)
                    T.reducer_init(acc, out_config.clamp_min_value)
                    for col in T.Parallel(num_per_channels):
                        T.reducer_update(acc[0], T.abs(T.cast(x_ub[row, group * num_per_channels + col], T.float32)))
                    T.finalize_reducer(acc, amax)
                    amax_ub[row, group] = amax[0]
            for row in T.serial(block_m):
                for group in T.Parallel(num_groups):
                    scale, inverse = compute_scale(amax_ub[row, group])
                    sf_dense_ub[row, group] = scale
                    sf_inv_ub[row, group] = T.cast(inverse, T.bfloat16)
            if not sf_only:
                for row in T.serial(block_m):
                    for tile in T.serial(block_k // bf16_lanes):
                        for col in T.Parallel(bf16_lanes):
                            inverse = sf_inv_ub[row, tile * groups_per_bf16_vec + col // num_per_channels]
                            quantized = x_ub[row, tile * bf16_lanes + col] * inverse
                            if out_config.dtype == T.float4_e2m1fn:
                                out_ub[row, tile * bf16_lanes + col] = T.cast(quantized, T.float4_e2m1fn, round='rn')
                            else:
                                out_ub[row, tile * bf16_lanes + col] = T.cast(
                                    T.cast(quantized, T.float32), T.float8_e4m3fn, round='rn', sat=True
                                )

    @T.macro
    def quantize_f32(x_ub, amax_ub, sf_inv_ub, sf_dense_ub, out_ub):
        # A SIMD_VF region is one VF call plus a flag handshake: one region per pass.
        with T.SimdVF(lanes=hidden_lanes):
            if cast_only:
                # The caller's sf *is* the scale; only the inverse is ours.
                for row in T.serial(block_m):
                    for group in T.Parallel(num_groups):
                        sf_inv_ub[row, group] = 1.0 / sf_dense_ub[row, group]
            else:
                for row in T.serial(block_m):
                    for group in range(num_groups):
                        acc = T.alloc_reducer((1,), T.float32, op='max')
                        amax = T.alloc_local((1,), T.float32)
                        T.reducer_init(acc, out_config.clamp_min_value)
                        for col in T.Parallel(num_per_channels):
                            T.reducer_update(
                                acc[0], T.abs(T.cast(x_ub[row, group * num_per_channels + col], T.float32))
                            )
                        T.finalize_reducer(acc, amax)
                        amax_ub[row, group] = amax[0]
                for row in T.serial(block_m):
                    for group in T.Parallel(num_groups):
                        scale, inverse = compute_scale(amax_ub[row, group])
                        sf_dense_ub[row, group] = scale
                        sf_inv_ub[row, group] = inverse
            if not sf_only:
                for row in T.serial(block_m):
                    for pair in T.serial(block_k // hidden_lanes):
                        for col in T.Parallel(hidden_lanes):
                            inverse = sf_inv_ub[row, pair * groups_per_hidden_vec + col // num_per_channels]
                            quantized = T.cast(x_ub[row, pair * hidden_lanes + col], T.float32) * inverse
                            if out_config.dtype == T.float4_e2m1fn:
                                quantized_bf16 = f32_to_bf16_round_odd(quantized)
                                out_ub[row, pair * hidden_lanes + col] = T.cast(quantized_bf16, T.float4_e2m1fn, round='rn')
                            else:
                                out_ub[row, pair * hidden_lanes + col] = T.cast(quantized, T.float8_e4m3fn, round='rn', sat=True)

    @T.prim_func
    def per_token_cast_kernel(
        x: T.StridedTensor[(num_tokens, hidden), (token_stride, 1), in_config.dtype],
        x_sf: T.Tensor[x_sf_shape, in_config.sf_dtype],
        out: T.Tensor[(num_tokens, hidden), out_config.dtype],
        out_sf: T.StridedTensor[sf_shape, (out_sf_stride, 1), out_config.sf_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), in_config.dtype)
            out_ub = T.alloc_shared((block_m, block_k), out_config.dtype)
            versions = {x_ub: num_stages}
            if not sf_only:
                versions[out_ub] = num_stages

            if in_config.with_sf:
                dequant_ub = T.alloc_shared((block_m, block_k), value_dtype)
                if in_config.use_packed_ue8m0:
                    sf_in_ub = T.alloc_shared((align(num_groups, 32) // pack_factor,), T.uint16)
                else:
                    sf_in_ub = T.alloc_shared((align(num_groups, 8),), T.float32)
                versions[sf_in_ub] = num_stages
                versions[dequant_ub] = 1
            values_ub = dequant_ub if in_config.with_sf else x_ub

            sf_dense_ub = T.alloc_shared((block_m, sf_stride), T.uint8 if out_config.use_packed_ue8m0 else out_config.sf_dtype)
            if out_config.use_tma_aligned_col_major_sf:
                sf_out_ub = T.alloc_shared(
                    (num_groups // pack_factor, block_m * pack_factor) if out_config.use_packed_ue8m0 else (num_groups, block_m),
                    out_config.sf_dtype,
                )
                transpose_index_dtype = T.uint16 if out_config.use_packed_ue8m0 else T.uint32
                transpose_index_lanes = 128 if out_config.use_packed_ue8m0 else 64
                transpose_indices_ub = T.alloc_shared((transpose_index_lanes,), transpose_index_dtype)
            else:
                sf_out_ub = sf_dense_ub

            amax_ub = T.alloc_shared((block_m, sf_stride), T.float32)
            scale_inv_ub = T.alloc_shared((block_m, sf_stride), value_dtype)
            if not in_config.with_sf:
                if not cast_only:
                    versions[amax_ub] = num_stages
                versions[scale_inv_ub] = num_stages
                if out_config.use_tma_aligned_col_major_sf:
                    versions[sf_dense_ub] = num_stages
            T.annotate_buffer_versions(versions)

            if out_config.use_tma_aligned_col_major_sf:
                init_transpose_indices(transpose_indices_ub)

            for pid_token, pid_hidden in T.Persistent(
                [T.ceildiv(num_tokens, block_m), num_hidden_tiles],
                num_vec_cores,
                core_id,
                # Full last dimension: keeps the traversal row-major (token outer,
                # hidden tile inner). A smaller group size makes the realigned
                # PersistentFor walk the domain column-major, which costs DMA
                # locality on the wide shapes.
                group_size=num_hidden_tiles,
                num_stages=num_stages,
            ):
                col_offset = pid_hidden * block_k
                group_offset = pid_hidden * num_groups

                T.copy(x[pid_token * block_m, col_offset], x_ub)

                if in_config.with_sf:
                    input_sf_row = pid_token * block_m // in_config.sf_block[0]
                    if in_config.use_tma_aligned_col_major_sf:
                        if in_config.use_packed_ue8m0:
                            sf_in_matrix = T.Tensor((align(num_groups, 32) // pack_factor, pack_factor), T.uint8, sf_in_ub.data)
                            T.copy(
                                x_sf[group_offset // pack_factor, input_sf_row * pack_factor],
                                sf_in_matrix[0 : num_groups // pack_factor, 0:pack_factor],
                            )
                        else:
                            sf_in_matrix = T.Tensor((align(num_groups, 8), 1), T.float32, sf_in_ub.data)
                            T.copy(
                                x_sf[group_offset : group_offset + num_groups, input_sf_row : input_sf_row + 1],
                                sf_in_matrix[0:num_groups, 0:1],
                            )
                    else:
                        sf_in_flat = T.Tensor((align(num_groups, 32),), T.uint8, sf_in_ub.data) if in_config.use_packed_ue8m0 else sf_in_ub
                        T.copy(x_sf[input_sf_row, group_offset], sf_in_flat[0:num_groups])
                    dequantize_input(x_ub, sf_in_ub, dequant_ub)

                if cast_only:
                    T.copy(out_sf[pid_token * block_m, group_offset], sf_out_ub[0:block_m, 0:num_groups])

                if value_dtype == T.bfloat16:
                    quantize_bf16(values_ub, amax_ub, scale_inv_ub, sf_dense_ub, out_ub)
                else:
                    quantize_f32(values_ub, amax_ub, scale_inv_ub, sf_dense_ub, out_ub)

                if out_config.use_tma_aligned_col_major_sf:
                    transpose_output_sf(sf_dense_ub, sf_out_ub, transpose_indices_ub)
                if not sf_only:
                    T.copy(out_ub, out[pid_token * block_m, col_offset])
                if not cast_only:
                    if out_config.use_tma_aligned_col_major_sf and out_config.use_packed_ue8m0:
                        T.copy(sf_out_ub, out_sf[group_offset // pack_factor, pid_token * block_m * pack_factor])
                    elif out_config.use_tma_aligned_col_major_sf:
                        T.copy(sf_out_ub, out_sf[group_offset, pid_token * block_m])
                    else:
                        T.copy(sf_out_ub[0:block_m, 0:num_groups], out_sf[pid_token * block_m, group_offset])

    return per_token_cast_kernel
