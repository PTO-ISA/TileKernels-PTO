import math

import tilelang
from tilelang.ascend import language as T

from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.quant.common import CastInputConfig, get_packed_ue8m0_pack_factor, get_sf_shape
from tile_kernels.utils import align, ceil_div


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_cast_back_kernel_pto(
    hidden: int,
    in_config: CastInputConfig,
    out_dtype: T.dtype,
    num_vec_cores: int,
):
    num_per_tokens, num_per_channels = in_config.sf_block
    pack_factor = get_packed_ue8m0_pack_factor() if in_config.use_packed_ue8m0 else 1
    assert (num_per_tokens, num_per_channels) in ((1, 32), (32, 1), (32, 32))
    assert not ((num_per_tokens, num_per_channels) == (32, 1) and in_config.use_tma_aligned_col_major_sf)

    min_k = 128 if in_config.dtype == T.float4_e2m1fn else 64
    block_k_limit = (128 if out_dtype == T.float32 else 512) if num_per_tokens == 1 else 256
    block_k = min(block_k_limit, max(min_k, ceil_div(hidden, min_k) * min_k))

    num_stages = 3 if num_per_tokens == 1 and out_dtype != T.float32 else 2
    sf_stages = num_stages if num_per_tokens == 1 else 1
    use_e2b_scale = (
        num_per_tokens == 1 and in_config.use_packed_ue8m0 and in_config.dtype == T.float4_e2m1fn and out_dtype != T.float32 and block_k % 256 == 0
    )
    ub_bytes_per_token = num_stages * block_k * (in_config.dtype.bits + out_dtype.bits) // 8 + sf_stages * 64  # 64 for worst case
    if num_per_tokens > 1:
        block_m_alignment = num_per_tokens
    elif use_e2b_scale:
        block_m_alignment = 128 // math.gcd(128, ceil_div(block_k, num_per_channels))
    else:
        block_m_alignment = 8
    block_m = get_max_ub_per_vector_core(use_simt=False) // ub_bytes_per_token // block_m_alignment * block_m_alignment

    num_sf_rows = ceil_div(block_m, num_per_tokens)
    num_sf_cols = ceil_div(block_k, num_per_channels)

    sf_raw_rows, sf_raw_cols = get_sf_shape((block_m, block_k), in_config)
    sf_raw_cols //= pack_factor
    sf_raw_dtype = T.uint16 if in_config.use_packed_ue8m0 else in_config.sf_dtype
    sf_raw_cols = align(sf_raw_cols, 32 // sf_raw_dtype.bytes)

    num_tokens = T.dynamic('num_tokens')
    sf_shape = get_sf_shape((num_tokens, hidden), in_config)
    sf_input_shape = (sf_shape[0], sf_shape[1] // pack_factor) if in_config.use_packed_ue8m0 else sf_shape
    sf_stride = T.dynamic('sf_stride')
    num_token_tiles = T.ceildiv(num_tokens, block_m)
    num_hidden_tiles = T.ceildiv(hidden, block_k)

    use_lazy_packed_scale = in_config.use_packed_ue8m0 and not use_e2b_scale and num_per_channels == 32
    use_scale_pair = (
        num_per_tokens == 1
        and use_lazy_packed_scale
        and in_config.use_tma_aligned_col_major_sf
        and in_config.dtype in (T.float8_e4m3fn, T.float4_e2m1fn)
        and block_k % 128 == 0
    )
    pair_lanes = 64 if in_config.dtype == T.float8_e4m3fn else 128
    keep_unpacked_col_major = in_config.use_tma_aligned_col_major_sf and not in_config.use_packed_ue8m0
    sf_ub_shape = (num_sf_cols, num_sf_rows) if keep_unpacked_col_major else (num_sf_rows, num_sf_cols)
    if not in_config.use_packed_ue8m0:
        sf_ub_shape = (sf_ub_shape[0], align(sf_ub_shape[1], 32 // in_config.sf_dtype.bytes))
    num_sf_rows_padded = sf_ub_shape[1]

    @T.macro
    def load_scale_tile(x_sf_raw, sf_raw_ub, sf_ub, token_base, channel_base):
        if num_per_channels == 1:
            source = x_sf_raw[token_base // pack_factor, channel_base]
        elif in_config.use_tma_aligned_col_major_sf:
            source = x_sf_raw[channel_base // pack_factor, token_base]
        else:
            source_channel = channel_base // pack_factor if in_config.use_packed_ue8m0 else channel_base
            source = x_sf_raw[token_base, source_channel]
        if in_config.use_packed_ue8m0:
            T.copy(source, sf_raw_ub)
            if use_e2b_scale:
                assert num_sf_rows * num_sf_cols % 128 == 0
                with T.SimdVF(lanes=128):
                    for row, col in T.Parallel(num_sf_rows, num_sf_cols):
                        if in_config.use_tma_aligned_col_major_sf:
                            raw = sf_raw_ub[col // 2, row]
                        else:
                            raw = sf_raw_ub[row, col // 2]
                        exponent = (raw >> ((col % 2) * 8)) & T.uint16(0xFF)
                        sf_ub[row, col] = T.reinterpret(T.cast(exponent << 7, T.uint16, sat=False), T.bfloat16)
            elif num_per_channels == 1:
                with T.SimdVF(lanes=64):
                    for group in T.serial(num_sf_rows):
                        # An aligned tile begins at the first exponent in a packed word.
                        if (block_m // num_per_tokens) % pack_factor == 0:
                            packed_index = group
                        else:
                            packed_index = group + token_base % pack_factor
                        shift = (packed_index & (pack_factor - 1)) * 8
                        for col in T.Parallel(num_sf_cols):
                            raw = sf_raw_ub[packed_index // pack_factor, col]
                            exponent = (raw >> shift) & T.uint16(0xFF)
                            sf_ub[group, col] = T.reinterpret(T.cast(exponent, T.uint32) << 23, T.float32)
        else:
            T.copy(source, sf_ub)

    @T.macro
    def load_scale_word_or_value(sf_ub, group, sf_col):
        if use_lazy_packed_scale:
            # UE8M0 stores adjacent exponent bytes in each 16-bit word.
            if in_config.use_tma_aligned_col_major_sf:
                word = sf_ub[sf_col // 2, group]
            else:
                word = sf_ub[group, sf_col // 2]
            exponent = T.cast((word >> ((sf_col % 2) * 8)) & T.uint16(255), T.uint32)
            return exponent << 23
        if keep_unpacked_col_major:
            return sf_ub[sf_col, group]
        return sf_ub[group, sf_col]

    @T.macro
    def transform_tile(x_ub, sf_ub, out_ub):
        # Three full vectors avoid the masked 128-lane tail for 192 columns.
        if num_per_tokens == 32 and block_k == 192 and (use_lazy_packed_scale or num_per_channels == 1):
            with T.SimdVF(lanes=64):
                for group in T.serial(num_sf_rows):
                    for chunk in T.serial(block_k // 64):
                        if use_lazy_packed_scale:
                            if in_config.use_tma_aligned_col_major_sf:
                                raw = sf_ub[chunk, group]
                            else:
                                raw = sf_ub[group, chunk]
                        for row in T.serial(num_per_tokens):
                            for lane in T.Parallel(64):
                                col = chunk * 64 + lane
                                if use_lazy_packed_scale:
                                    shift = T.Select(lane < 32, T.uint32(23), T.uint32(15))
                                    scale = T.reinterpret((T.cast(raw, T.uint32) << shift) & T.uint32(0x7F800000), T.float32)
                                else:
                                    scale = sf_ub[group, col]
                                value = T.cast(x_ub[group * num_per_tokens + row, col], T.float32)
                                out_ub[group * num_per_tokens + row, col] = T.cast(value * scale, out_dtype)

        elif use_scale_pair:
            # Each packed word covers 64 columns. Load both words once instead of gathering per lane.
            with T.SimdVF(lanes=pair_lanes):
                for group in T.serial(num_sf_rows):
                    for chunk in T.serial(block_k // 128):
                        r0 = sf_ub[chunk * 2, group]
                        r1 = sf_ub[chunk * 2 + 1, group]
                        for lane in T.Parallel(pair_lanes):
                            col = chunk * 128 + lane
                            if in_config.dtype == T.float8_e4m3fn:
                                # Select the exponent byte before widening so both loads can broadcast uint16.
                                mask = T.Select(lane < 32, T.uint16(0x00FF), T.uint16(0xFF00))
                                shift = T.Select(lane < 32, T.uint32(23), T.uint32(15))
                                s0 = T.reinterpret(T.cast(r0 & mask, T.uint32) << shift, T.float32)
                                s1 = T.reinterpret(T.cast(r1 & mask, T.uint32) << shift, T.float32)
                                x0 = T.cast(x_ub[group, col], T.float32)
                                x1 = T.cast(x_ub[group, col + 64], T.float32)
                                out_ub[group, col] = T.cast(x0 * s0, out_dtype)
                                out_ub[group, col + 64] = T.cast(x1 * s1, out_dtype)
                            else:
                                # Packed FP4 conversion requires at least 128 logical lanes.
                                raw = T.Select(lane < 64, r0, r1)
                                shift = T.Select(lane % 64 < 32, T.uint32(23), T.uint32(15))
                                scale = T.reinterpret((T.cast(raw, T.uint32) << shift) & T.uint32(0x7F800000), T.float32)
                                value = T.cast(x_ub[group, col], T.float32)
                                out_ub[group, col] = T.cast(value * scale, out_dtype)

        elif use_e2b_scale:
            # Broadcast eight BF16 scales over 256 lanes while retaining BF16 multiplication.
            with T.SimdVF(lanes=256):
                for row in T.serial(block_m):
                    for col in T.Parallel(block_k):
                        value = T.cast(x_ub[row, col], T.bfloat16)
                        out_ub[row, col] = T.cast(value * sf_ub[row, col // 32], T.bfloat16)
        else:
            with T.SimdVF(lanes=128):
                if num_per_tokens == 32 and num_per_channels == 32 and block_k % 128 == 0:
                    # Decode each set of four scales once and reuse it across 32 rows.
                    for group in T.serial(num_sf_rows):
                        for chunk in T.serial(block_k // 128):
                            s0 = load_scale_word_or_value(sf_ub, group, chunk * 4)
                            s1 = load_scale_word_or_value(sf_ub, group, chunk * 4 + 1)
                            s2 = load_scale_word_or_value(sf_ub, group, chunk * 4 + 2)
                            s3 = load_scale_word_or_value(sf_ub, group, chunk * 4 + 3)
                            for row in T.serial(num_per_tokens):
                                for lane in T.Parallel(128):
                                    scale = T.Select(lane < 64, T.Select(lane < 32, s0, s1), T.Select(lane < 96, s2, s3))
                                    if use_lazy_packed_scale:
                                        scale = T.reinterpret(scale, T.float32)
                                    col = chunk * 128 + lane
                                    value = T.cast(x_ub[group * num_per_tokens + row, col], T.float32)
                                    out_ub[group * num_per_tokens + row, col] = T.cast(value * scale, out_dtype)
                else:
                    for group in T.serial(num_sf_rows):
                        for row in T.serial(num_per_tokens):
                            for col in T.Parallel(block_k):
                                if use_lazy_packed_scale:
                                    if in_config.use_tma_aligned_col_major_sf:
                                        raw = sf_ub[col // 64, group]
                                    else:
                                        raw = sf_ub[group, col // 64]
                                    # Move the selected byte directly into the FP32 exponent field.
                                    shift = T.Select((col // 32) % 2 == 0, T.uint32(23), T.uint32(15))
                                    scale = T.reinterpret((T.cast(raw, T.uint32) << shift) & T.uint32(0x7F800000), T.float32)
                                elif num_per_channels == 1:
                                    scale = sf_ub[group, col]
                                elif keep_unpacked_col_major:
                                    scale = sf_ub[col // 32, group]
                                else:
                                    scale = sf_ub[group, col // 32]
                                value = T.cast(x_ub[group * num_per_tokens + row, col], T.float32)
                                out_ub[group * num_per_tokens + row, col] = T.cast(value * scale, out_dtype)

    @T.prim_func
    def cast_back_kernel_pto(
        x: T.Tensor[(num_tokens, hidden), in_config.dtype],
        x_sf: T.StridedTensor[sf_input_shape, (sf_stride, 1), sf_raw_dtype],
        out: T.Tensor[(num_tokens, hidden), out_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), in_config.dtype)
            sf_ub = T.alloc_shared(
                (sf_raw_rows, sf_raw_cols) if use_lazy_packed_scale else sf_ub_shape,
                T.uint16 if use_lazy_packed_scale else (T.bfloat16 if use_e2b_scale else T.float32),
            )
            sf_raw_ub = (
                T.alloc_shared((sf_raw_rows, sf_raw_cols), sf_raw_dtype) if in_config.use_packed_ue8m0 and not use_lazy_packed_scale else sf_ub
            )
            out_ub = T.alloc_shared((block_m, block_k), out_dtype)
            T.annotate_buffer_versions({x_ub: num_stages, sf_raw_ub: sf_stages, sf_ub: sf_stages, out_ub: num_stages})
            # Full last dimension: see per_token_cast - a smaller group size walks the
            # realigned PersistentFor domain column-major and loses DMA locality.
            for pid_token, pid_hidden in T.Persistent(
                [num_token_tiles, num_hidden_tiles], num_vec_cores, core_id, group_size=num_hidden_tiles, num_stages=num_stages
            ):
                token_base = pid_token * block_m // num_per_tokens
                channel_base = pid_hidden * block_k // num_per_channels
                T.copy(x[pid_token * block_m, pid_hidden * block_k], x_ub)
                load_scale_tile(x_sf, sf_raw_ub, sf_ub, token_base, channel_base)
                transform_tile(x_ub, sf_ub, out_ub)
                T.copy(out_ub, out[pid_token * block_m, pid_hidden * block_k])

    return cast_back_kernel_pto
