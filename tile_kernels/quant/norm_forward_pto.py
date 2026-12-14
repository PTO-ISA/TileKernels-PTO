import tilelang
from tilelang.ascend import language as T

from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.quant.common import CastOutputConfig, get_sf_shape
from tile_kernels.quant.rstd_pto import make_rstd_impl
from tile_kernels.utils import align, ceil_div


@T.macro
def get_sf_and_inv_pto(amax, out_config: CastOutputConfig):
    clamped = T.max(amax, T.float32(out_config.clamp_min_value))
    max_value = float(T.max_value(out_config.dtype))
    if not out_config.round_sf:
        return clamped / T.float32(max_value), T.float32(max_value) / clamped
    bits = T.reinterpret(clamped * T.float32(1.0 / max_value), T.uint32)
    exponent = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
    inverse = T.reinterpret((T.uint32(254) - exponent) << 23, T.float32)
    if out_config.use_packed_ue8m0:
        return exponent, inverse
    return T.reinterpret(exponent << 23, T.float32), inverse


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_norm_forward_kernel_pto(
    num_tokens: int,
    hidden: int,
    with_weight: bool,
    with_residual: bool,
    eps: float,
    out_scale: float,
    x_dtype: T.dtype,
    out_config: CastOutputConfig,
    num_vec_cores: int,
    with_out_bf16: bool = False,
    mega_moe_block_m: int = 0,
):
    assert hidden > 0
    assert x_dtype in (T.bfloat16, T.float32)
    assert not out_config.with_sf or out_config.sf_block == (1, 32)
    padded_hidden = align(hidden, 128)
    row_bytes = padded_hidden * x_dtype.bytes
    vec_size = 64
    num_accumulators = min(4, padded_hidden // vec_size)
    reduction_cols = num_accumulators * vec_size

    with_mega_sf = mega_moe_block_m > 0
    mega_sf_tile_rows = 128
    mega_sf_lane_rows = 32
    mega_sf_cols = mega_sf_tile_rows // mega_sf_lane_rows
    transpose_sf = out_config.with_sf and out_config.use_tma_aligned_col_major_sf
    num_groups = hidden // 32 if out_config.with_sf else 0
    sf_size = align(max(1, num_groups), vec_size * T.uint32.bytes if with_mega_sf else vec_size)
    sf_word_dtype = T.uint16 if out_config.use_packed_ue8m0 else T.uint32
    sf_pack = sf_word_dtype.bytes // out_config.sf_dtype.bytes
    sf_lanes = 256 // sf_word_dtype.bytes
    num_sf_words = ceil_div(num_groups, sf_pack)
    mega_dma_stride = 32 // T.uint32.bytes

    rows_per_core = max(min(num_tokens, 4), num_tokens // num_vec_cores)
    rows_per_block = min(128, 1 << (rows_per_core.bit_length() - 1))
    if transpose_sf:
        rows_per_block = min(sf_lanes // 4, rows_per_block)
    tile_capacity = max(1, 32768 // (1 + with_residual) // row_bytes)
    rows_per_tile = min(vec_size, rows_per_block, 1 << (tile_capacity.bit_length() - 1))
    while True:
        rows_per_block = min(rows_per_block, (64 if out_config.with_sf else 32) * rows_per_tile)
        sf_rows = max(rows_per_block, 32 // sf_word_dtype.bytes) if transpose_sf else rows_per_tile
        rstd_out_size = max(vec_size, rows_per_block)

        fixed_bytes = row_bytes * with_weight + (vec_size + rstd_out_size) * T.float32.bytes
        if out_config.with_sf:
            fixed_bytes += rows_per_tile * sf_size * T.float32.bytes
        if transpose_sf:
            fixed_bytes += 2 * sf_rows * sf_size * out_config.sf_dtype.bytes + vec_size * T.float32.bytes
        tile_bytes = rows_per_tile * row_bytes
        stage_bytes = (2 + with_residual) * tile_bytes
        if out_config.with_sf:
            stage_bytes += rows_per_tile * padded_hidden * out_config.dtype.bytes
            if not transpose_sf:
                stage_bytes += rows_per_tile * sf_size * out_config.sf_dtype.bytes
        if with_out_bf16 and x_dtype != T.bfloat16:
            stage_bytes += rows_per_tile * padded_hidden * T.bfloat16.bytes
        if with_mega_sf:
            fixed_bytes += rows_per_tile * sf_size * T.uint8.bytes
            stage_bytes += rows_per_tile * (sf_size // T.uint32.bytes) * 32
        available_bytes = get_max_ub_per_vector_core(use_simt=False) - fixed_bytes
        num_stages = min(4, available_bytes // stage_bytes)
        reused_stages = min(4, available_bytes // (stage_bytes - tile_bytes))
        reuse_input = num_stages < 3 and reused_stages > num_stages
        if reuse_input:
            num_stages = reused_stages
        if num_stages > 0:
            break
        assert rows_per_tile > 1, 'norm tile exceeds the available UB'
        rows_per_tile //= 2

    num_tokens = T.dynamic('num_tokens')
    batch = T.dynamic('batch')
    x_stride = T.dynamic('x_stride')
    x_batch_stride = T.dynamic('x_batch_stride')
    out_stride = T.dynamic('out_stride')
    out_batch_stride = T.dynamic('out_batch_stride')
    residual_stride = T.dynamic('residual_stride')
    residual_batch_stride = T.dynamic('residual_batch_stride')
    residual_out_stride = T.dynamic('residual_out_stride')
    residual_out_batch_stride = T.dynamic('residual_out_batch_stride')

    out_bf16_stride = T.dynamic('out_bf16_stride')
    out_bf16_batch_stride = T.dynamic('out_bf16_batch_stride')
    out_sf_stride = T.dynamic('out_sf_stride')
    out_sf_batch_stride = T.dynamic('out_sf_batch_stride')
    mega_moe_sf_rows = T.dynamic('mega_moe_sf_rows')
    sf_shape = get_sf_shape((num_tokens, hidden), out_config) if out_config.with_sf else (1, 1)

    @T.macro
    def clear_padding(buffer):
        for row in T.serial(T.uint16(rows_per_tile)):
            for col in T.Parallel(128):
                if col >= hidden % 128:
                    buffer[row * padded_hidden + padded_hidden - 128 + col] = T.cast(0, x_dtype)

    compute_rstd = make_rstd_impl(hidden, eps)

    @T.macro
    def square_partial(x_ub, residual_ub, offset, partial):
        x = x_ub[offset]
        if with_residual:
            x = T.cast(x + residual_ub[offset], x_dtype)
            residual_ub[offset] = x
        value = T.cast(x, T.float32)
        return value * value + partial

    @T.macro
    def reduce_row(x_ub, residual_ub, row_start, rstd_ub, row):
        acc = T.alloc_reducer((1,), T.float32, op='sum')
        result = T.alloc_local((1,), T.float32)
        T.reducer_init(acc)
        for lane in T.Parallel(128):
            first = T.alloc_var(T.float32, init=0.0)
            if reduction_cols == 256:
                second = T.alloc_var(T.float32, init=0.0)
            for group in T.serial(ceil_div(padded_hidden, reduction_cols)):
                offset = group * reduction_cols
                first = square_partial(x_ub, residual_ub, row_start + offset + lane, first)
                if reduction_cols == 256:
                    if offset + 128 < padded_hidden:
                        second = square_partial(x_ub, residual_ub, row_start + offset + 128 + lane, second)
            if reduction_cols == 256:
                T.reducer_update(acc[0], first + second)
            else:
                T.reducer_update(acc[0], first)
        T.finalize_reducer(acc, result)
        rstd_ub[row] = result[0]

    @T.macro
    def apply_tile(x_ub, weight_ub, out_ub, rstd_source):
        for pair in T.serial(T.uint16(padded_hidden // 128)):
            for row in T.serial(T.uint16(rows_per_tile)):
                for lane in T.Parallel(128):
                    col = pair * 128 + lane
                    offset = row * padded_hidden + col
                    y = T.cast(x_ub[offset], T.float32) * rstd_source[row]
                    if with_weight:
                        w = T.cast(weight_ub[col], T.float32)
                        if out_scale != 1.0:
                            w = w * out_scale
                        y = y * w
                    elif out_scale != 1.0:
                        y = y * out_scale
                    if out_ub.dtype == T.bfloat16:
                        out_ub[offset] = T.cast(y, T.bfloat16, round='rn', sat=True)
                    else:
                        out_ub[offset] = y

    @T.macro
    def compute_group_scales(source, scratch, scales, mega_packed, row, scale_row_base, group_base, group_count):
        with T.SimdVF(lanes=128):
            acc = T.alloc_reducer((group_count,), T.float32, op='max')
            maxima = T.alloc_shared((group_count,), T.float32)
            T.reducer_init(acc)
            for g, lane in T.Parallel(group_count, 32):
                absolute = T.abs(T.cast(source[row * padded_hidden + (group_base + g) * 32 + lane], T.float32))
                T.reducer_update(acc[g], absolute)
            T.finalize_reducer(acc, maxima)
            for g in T.Parallel(group_count):
                group = group_base + g
                sf, inv = get_sf_and_inv_pto(maxima[g], out_config)
                scratch[row * sf_size + group] = inv
                if out_config.use_packed_ue8m0:
                    scales[scale_row_base + row, group] = T.cast(sf, T.uint8)
                else:
                    scales[scale_row_base + row, group] = sf
                if with_mega_sf:
                    if out_config.use_packed_ue8m0:
                        exponent = sf
                    else:
                        exponent = T.reinterpret(sf, T.uint32) >> 23
                    mega_packed[row, group] = T.cast(exponent, T.uint8)

    @T.macro
    def quantize_tile(source, quantized, auxiliary, scratch, scales, scale_row_base, mega_packed, mega_dma):
        # A scale covers 32 channels. Batch 64 scales to fill an FP32 vector.
        for row in T.serial(T.uint16(rows_per_tile)):
            for part in T.serial(T.uint16(num_groups // 64)):
                compute_group_scales(source, scratch, scales, mega_packed, row, scale_row_base, part * 64, 64)
            if num_groups % 64:
                compute_group_scales(source, scratch, scales, mega_packed, row, scale_row_base, num_groups // 64 * 64, num_groups % 64)
        with T.SimdVF(lanes=128):
            if with_mega_sf:
                packed_words = T.Tensor((rows_per_tile, sf_size // T.uint32.bytes), T.uint32, mega_packed.data)
                for row in T.serial(T.uint16(rows_per_tile)):
                    for word in T.Parallel(sf_size // T.uint32.bytes):
                        mega_dma[row, word, 0] = packed_words[row, word]
            for row in T.serial(T.uint16(rows_per_tile)):
                if out_config.dtype == T.float4_e2m1fn and with_out_bf16 and x_dtype != T.bfloat16:
                    # A packed FP4 Parallel unit owns a single paired store.
                    for col in T.Parallel(padded_hidden):
                        offset = row * padded_hidden + col
                        auxiliary[offset] = T.cast(source[offset], T.bfloat16, round='rn', sat=True)
                for g, lane in T.Parallel(num_groups, 32):
                    col = g * 32 + lane
                    value = T.cast(source[row * padded_hidden + col], T.float32)
                    if out_config.dtype != T.float4_e2m1fn and with_out_bf16 and x_dtype != T.bfloat16:
                        auxiliary[row * padded_hidden + col] = T.cast(value, T.bfloat16, round='rn', sat=True)
                    scaled = value * scratch[row * sf_size + g]
                    if out_config.dtype == T.float4_e2m1fn:
                        # Preserve the FP32 low-half sticky bit before BF16 -> FP4.
                        bits = T.reinterpret(scaled, T.uint32)
                        lo = T.cast(bits & T.uint32(0xFFFF), T.uint16, sat=False)
                        hi = T.cast(bits >> 16, T.uint16, sat=False)
                        packed = T.reinterpret(hi | T.min(lo, T.uint16(1)), T.bfloat16)
                        quantized[row, col] = T.cast(packed, T.float4_e2m1fn, round='rn')
                    else:
                        quantized[row, col] = T.cast(scaled, T.float8_e4m3fn, round='rn', sat=True)

    @T.macro
    def store_tile_scales(scales, out_sf, mega_sf, mega_dma, batch_id, token_start):
        if not transpose_sf:
            T.copy(scales[:, :num_groups], out_sf[batch_id, token_start : token_start + rows_per_tile, :num_groups])
        if with_mega_sf:
            for row in T.serial(rows_per_tile):
                token = token_start + row
                if token < num_tokens:
                    i = token % mega_moe_block_m
                    mega_row = (
                        token // mega_moe_block_m * align(mega_moe_block_m, mega_sf_tile_rows)
                        + i // mega_sf_tile_rows * mega_sf_tile_rows
                        + i % mega_sf_lane_rows * mega_sf_cols
                        + i % mega_sf_tile_rows // mega_sf_lane_rows
                    )
                    T.copy(
                        mega_dma[row, : num_groups // T.uint32.bytes, : T.uint32.bytes],
                        mega_sf[:, mega_row * T.uint32.bytes : (mega_row + 1) * T.uint32.bytes],
                    )

    @T.prim_func
    def norm_forward_kernel_pto(
        x: T.StridedTensor[(batch, num_tokens, hidden), (x_batch_stride, x_stride, 1), x_dtype],
        out: T.StridedTensor[(batch, num_tokens, hidden), (out_batch_stride, out_stride, 1), out_config.dtype],
        out_sf: T.StridedTensor[(batch, *sf_shape), (out_sf_batch_stride, out_sf_stride, 1), out_config.sf_dtype],
        out_bf16: T.StridedTensor[(batch, num_tokens, hidden), (out_bf16_batch_stride, out_bf16_stride, 1), T.bfloat16],
        mega_moe_sf: T.StridedTensor[(mega_moe_sf_rows, hidden // 128, 4), (4, mega_moe_sf_rows * 4, 1), T.uint8],
        weight: T.Tensor[(hidden,), x_dtype],
        rstd: T.Tensor[(batch, num_tokens), T.float32],
        residual: T.StridedTensor[(batch, num_tokens, hidden), (residual_batch_stride, residual_stride, 1), x_dtype],
        residual_out: T.StridedTensor[(batch, num_tokens, hidden), (residual_out_batch_stride, residual_out_stride, 1), x_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((rows_per_tile * padded_hidden,), x_dtype)
            out_ub = x_ub if reuse_input else T.alloc_shared((rows_per_tile * padded_hidden,), x_dtype)
            weight_ub = T.alloc_shared((padded_hidden,), x_dtype)
            residual_ub = T.alloc_shared((rows_per_tile * padded_hidden,), x_dtype)
            out_bf16_ub = out_ub if x_dtype == T.bfloat16 else T.alloc_shared((rows_per_tile * padded_hidden,), T.bfloat16)
            rstd_ub = T.alloc_shared((vec_size,), T.float32)
            rstd_out_ub = T.alloc_shared((rstd_out_size,), T.float32)
            quantized_ub = T.alloc_shared((rows_per_tile, padded_hidden), out_config.dtype)
            sf_scratch_ub = T.alloc_shared((rows_per_tile * sf_size,), T.float32)
            scales_ub = T.alloc_shared((sf_rows, sf_size), out_config.sf_dtype)
            mega_packed_ub = T.alloc_shared((rows_per_tile, sf_size), T.uint8)
            mega_dma_ub = T.alloc_shared((rows_per_tile, sf_size // T.uint32.bytes, mega_dma_stride), T.uint32)
            mega_dma_bytes = T.view(
                mega_dma_ub, (rows_per_tile, sf_size // T.uint32.bytes, mega_dma_stride * T.uint32.bytes), T.uint8
            )
            mega_sf_bytes = T.StridedTensor(
                (hidden // 128, mega_moe_sf_rows * T.uint32.bytes),
                (mega_moe_sf_rows * T.uint32.bytes, 1),
                T.uint8,
                data=mega_moe_sf.data,
            )
            if transpose_sf:
                transposed_sf_ub = T.alloc_shared((sf_size // sf_pack, sf_rows), sf_word_dtype)
                transpose_indices_ub = T.alloc_shared((sf_lanes,), sf_word_dtype)
                scale_words = T.Tensor((sf_rows, sf_size // sf_pack), sf_word_dtype, scales_ub.data)
                transposed_sf_bytes = T.view(transposed_sf_ub, (sf_size // sf_pack, sf_rows * sf_word_dtype.bytes), T.uint8)
                out_sf_bytes = T.StridedTensor(
                    (batch, num_sf_words, num_tokens * sf_word_dtype.bytes),
                    (out_sf_batch_stride * out_config.sf_dtype.bytes, out_sf_stride * out_config.sf_dtype.bytes, 1),
                    T.uint8,
                    data=out_sf.data,
                )
            versions = {
                x_ub: num_stages,
                out_ub: num_stages,
                residual_ub: num_stages if with_residual else 1,
                quantized_ub: num_stages if out_config.with_sf else 1,
                mega_dma_ub: num_stages if with_mega_sf else 1,
                scales_ub: num_stages if out_config.with_sf and not transpose_sf else 1,
                rstd_ub: 1,
                sf_scratch_ub: 1,
                mega_packed_ub: 1,
            }
            if with_out_bf16:
                versions[out_bf16_ub] = num_stages
            T.annotate_buffer_versions(versions)
            if transpose_sf:
                with T.SimdVF(lanes=sf_lanes):
                    for pack in T.serial(sf_lanes // sf_rows):
                        for row in T.Parallel(sf_rows):
                            index = row * (sf_size // sf_pack) + pack
                            if sf_word_dtype == T.uint32:
                                transpose_indices_ub[pack * sf_rows + row] = T.cast(index, T.uint32)
                            else:
                                transpose_indices_ub[pack * sf_rows + row] = T.cast(index, T.uint16, sat=False)
            if with_weight:
                T.copy(weight, weight_ub[:hidden])
            num_token_blocks = T.ceildiv(num_tokens, rows_per_block)
            for batch_id, pid_token in T.Persistent(
                [batch, num_token_blocks], num_vec_cores, core_id, group_size=num_token_blocks, num_stages=num_stages
            ):
                token_base = pid_token * rows_per_block
                for tile_index in T.serial(rows_per_block // rows_per_tile):
                    row_base = tile_index * rows_per_tile
                    token_start = token_base + row_base
                    if token_start < num_tokens:
                        T.copy(
                            x[batch_id, token_start : token_start + rows_per_tile, :hidden],
                            T.reshape(x_ub, (rows_per_tile, padded_hidden))[:, :hidden],
                            l2_cache_ctrl='NOTALLOC_KEEP',
                        )
                        if with_residual:
                            T.copy(
                                residual[batch_id, token_start : token_start + rows_per_tile, :hidden],
                                T.reshape(residual_ub, (rows_per_tile, padded_hidden))[:, :hidden],
                                l2_cache_ctrl='NOTALLOC_KEEP',
                            )
                        with T.SimdVF(lanes=128):
                            if hidden != padded_hidden:
                                clear_padding(x_ub)
                                if with_residual:
                                    clear_padding(residual_ub)
                            for row in T.serial(T.uint16(rows_per_tile)):
                                reduce_row(x_ub, residual_ub, row * padded_hidden, rstd_ub, row)
                            for row in T.Parallel(rows_per_tile):
                                inv_rms = compute_rstd(rstd_ub[row])
                                rstd_ub[row] = inv_rms
                                rstd_out_ub[row_base + row] = inv_rms
                            apply_tile(residual_ub if with_residual else x_ub, weight_ub, out_ub, rstd_ub)
                        if out_config.with_sf:
                            quantize_tile(
                                out_ub,
                                quantized_ub,
                                out_bf16_ub,
                                sf_scratch_ub,
                                scales_ub,
                                row_base if transpose_sf else 0,
                                mega_packed_ub,
                                mega_dma_ub,
                            )
                        T.copy(
                            T.reshape(quantized_ub if out_config.with_sf else out_ub, (rows_per_tile, padded_hidden))[:, :hidden],
                            out[batch_id, token_start : token_start + rows_per_tile, :hidden],
                        )
                        if out_config.with_sf:
                            store_tile_scales(scales_ub, out_sf, mega_sf_bytes, mega_dma_bytes, batch_id, token_start)
                        if with_out_bf16:
                            T.copy(
                                T.reshape(out_bf16_ub, (rows_per_tile, padded_hidden))[:, :hidden],
                                out_bf16[batch_id, token_start : token_start + rows_per_tile, :hidden],
                            )
                        if with_residual:
                            T.copy(
                                T.reshape(residual_ub, (rows_per_tile, padded_hidden))[:, :hidden],
                                residual_out[batch_id, token_start : token_start + rows_per_tile, :hidden],
                            )
                valid_rows = T.min(rows_per_block, num_tokens - token_base)
                if transpose_sf:
                    with T.SimdVF(lanes=sf_lanes):
                        for vector in T.unroll(T.ceildiv(num_sf_words * sf_rows, sf_lanes), explicit=True):
                            pack = vector * (sf_lanes // sf_rows)
                            for lane in T.Parallel(sf_lanes):
                                index = transpose_indices_ub[lane]
                                transposed_sf_ub[pack + lane // sf_rows, lane % sf_rows] = scale_words[index // (sf_size // sf_pack), pack + index % (sf_size // sf_pack)]
                    T.copy(
                        transposed_sf_bytes[:num_sf_words, : valid_rows * sf_word_dtype.bytes],
                        out_sf_bytes[batch_id, :, token_base * sf_word_dtype.bytes : (token_base + valid_rows) * sf_word_dtype.bytes],
                    )
                T.copy(rstd_out_ub[:valid_rows], rstd[batch_id, token_base])

    return norm_forward_kernel_pto
