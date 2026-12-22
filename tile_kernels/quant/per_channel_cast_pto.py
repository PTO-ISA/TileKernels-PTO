import math

import tilelang

from tile_kernels.quant.common import *

# Re-bind below the star import: tile_kernels.quant.common exports its own `T`.
from tilelang.ascend import language as T
from tile_kernels.quant.common import get_packed_ue8m0_pack_factor
from tile_kernels.utils import align


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_per_channel_cast_kernel_pto(
    hidden: int,
    in_config: CastInputConfig,
    out_config: CastOutputConfig,
    num_vec_cores: int,
):
    num_per_tokens = out_config.sf_block[0]
    assert num_per_tokens == 32, 'Ascend cast supports num_per_tokens == 32 only'
    if in_config.with_sf:
        num_per_channels = in_config.sf_block[1]
        assert num_per_channels == 32, 'Ascend rescale supports num_per_channels == 32 only'
    else:
        assert in_config.dtype == T.bfloat16, 'per_channel_cast supports bf16 or e4m3 (rescale) input only'

    quant_max = 448.0
    assert out_config.clamp_min_value >= quant_max * (2 ** (-126)), 'Ascend scale exponent fast path requires clamp to normal number'

    use_bf16_compute = not in_config.with_sf or in_config.use_packed_ue8m0
    # Packed input with rounded output decode at 1024x256, the other bf16 paths pick 256x128.
    use_large_block = in_config.with_sf and in_config.use_packed_ue8m0 and out_config.round_sf
    vector_width = 256  # SIMD vector width in bytes
    vector_alignment = 32  # Minimum byte alignment for vector loads
    max_block_k = 1024 if use_large_block else 256
    block_k = math.gcd(max_block_k, hidden)
    block_m = min(128, 32768 // block_k)
    sf_rows_per_group = block_m // num_per_tokens

    assert block_m % num_per_tokens == 0, (
        f'Ascend per channel cast requires block_m % num_per_tokens == 0, got block_m={block_m}, num_per_tokens={num_per_tokens}'
    )
    assert block_k % 128 == 0, f'Ascend per channel cast requires block_k % 128 == 0, got block_k={block_k} (hidden={hidden})'
    num_k_blocks = hidden // block_k

    pack_factor = get_packed_ue8m0_pack_factor()
    assert pack_factor == 2
    if in_config.with_sf:
        sf_in_block_k = num_per_channels * pack_factor if in_config.use_packed_ue8m0 else num_per_channels
    num_blocks_per_group = pack_factor if out_config.use_packed_ue8m0 else 1

    num_stages = 2

    num_tokens = T.dynamic('num_tokens')
    sf_stride = T.dynamic('sf_stride')
    num_groups = T.ceildiv(num_tokens, block_m * num_blocks_per_group) * num_k_blocks
    num_waves = T.ceildiv(num_groups, num_vec_cores) * num_blocks_per_group
    sf_out_shape = get_sf_shape((num_tokens, hidden), out_config)
    x_sf_shape = get_sf_shape((num_tokens, hidden), in_config)
    packed_col_major_sf = in_config.use_tma_aligned_col_major_sf and in_config.use_packed_ue8m0
    if packed_col_major_sf:
        x_sf_shape = (x_sf_shape[0], x_sf_shape[1] // pack_factor)
    in_sf_stride = T.dynamic('in_sf_stride') if in_config.with_sf else x_sf_shape[1]
    sf_in_dtype = T.int16 if packed_col_major_sf else in_config.sf_dtype
    quant_chunk_size = 128 if use_bf16_compute and not use_large_block else min(256, block_k)
    compute_vec_factor = 2 if use_bf16_compute else 1
    vec_cols = 64 * compute_vec_factor
    num_vecs = quant_chunk_size // vec_cols
    num_chunks = block_k // quant_chunk_size
    amax_dtype = T.bfloat16 if use_bf16_compute else T.float32
    pack_lanes = min(256, block_k)
    assert block_k % pack_lanes == 0

    if in_config.with_sf:
        if in_config.use_tma_aligned_col_major_sf:
            # Col-major layout is read via per-lane gather, not wide loads, so no tail padding needed.
            sf_in_ub_shape = (block_k // sf_in_block_k, block_m)
        else:
            # Row stride stays vector_alignment-byte aligned for the aligned vector loads; vector_alignment // bytes = element floor.
            sf_in_cols = max(block_k // num_per_channels, vector_alignment // sf_in_dtype.bytes)
            # Pad the tail: a full vector_width (256B) load spills past the last row.
            sf_load_elements = vector_width // sf_in_dtype.bytes
            sf_in_rows = block_m + T.ceildiv(sf_load_elements, sf_in_cols) - 1
            sf_in_ub_shape = (sf_in_rows, sf_in_cols)
        dequant_ub_dtype = T.bfloat16 if use_bf16_compute else T.float32

    @T.macro
    def compute_sf_and_inv(amax):
        clamped_amax = T.max(amax, out_config.clamp_min_value)
        if not out_config.round_sf:
            return clamped_amax / quant_max, quant_max / clamped_amax
        raw_sf = clamped_amax * (1.0 / quant_max)
        raw_sf_bits = T.reinterpret(raw_sf, T.uint32)
        sf_exponent = ((raw_sf_bits - T.uint32(1)) >> 23) + T.uint32(1)
        sf_inv = T.reinterpret((T.uint32(254) - sf_exponent) << 23, T.float32)
        if out_config.use_packed_ue8m0:
            return T.cast(sf_exponent, T.uint8, sat=True), sf_inv
        return T.reinterpret(sf_exponent << 23, T.float32), sf_inv

    @T.macro
    def quantize_block(x_ub, out_ub, sf_out_ub, sf_in_ub, dequant_ub, sf_row_base=0):
        if in_config.with_sf and in_config.use_packed_ue8m0:
            if packed_col_major_sf:
                sf_flat_ub = T.view(sf_in_ub, (block_k // sf_in_block_k * block_m * pack_factor,), T.uint8)
                sf_row_stride = pack_factor
                sf_group_stride = block_m * pack_factor
            else:
                sf_flat_ub = T.view(sf_in_ub, (sf_in_rows * sf_in_cols,), T.uint8)
                sf_row_stride = sf_in_cols
                sf_group_stride = 64 // num_per_channels
        with T.SimdVF(lanes=vec_cols):
            for sf_row in T.serial(sf_rows_per_group):
                row_base = sf_row * num_per_tokens
                for chunk in T.serial(num_chunks):
                    chunk_base = chunk * quant_chunk_size
                    for vec in T.serial(num_vecs):
                        vec_col = vec * vec_cols
                        col_base = chunk_base + vec_col
                        for col in T.Parallel(vec_cols):
                            col_amax = T.alloc_var(amax_dtype, init=T.cast(0.0, amax_dtype))
                            if in_config.with_sf and in_config.use_packed_ue8m0:
                                # Narrow only the lane offset to preserve the scalar gather base.
                                sf_base = row_base * sf_row_stride + (col_base // 64) * sf_group_stride
                                sf_offset = T.cast(
                                    (col // 64) * sf_group_stride + (col % 64) // num_per_channels, T.uint16)
                            for row in T.serial(num_per_tokens):
                                if in_config.with_sf:
                                    if use_bf16_compute:
                                        sf_index = sf_base + row * sf_row_stride + T.cast(sf_offset, T.int32)
                                        input_scale = T.reinterpret(T.cast(sf_flat_ub[sf_index], T.uint16) << 7, T.bfloat16)
                                        value = T.cast(T.cast(x_ub[row_base + row, col_base + col], T.float32), T.bfloat16) * input_scale
                                    else:
                                        sf_block = (col_base + col) // num_per_channels
                                        if in_config.use_tma_aligned_col_major_sf:
                                            input_scale = sf_in_ub[sf_block, row_base + row]
                                        else:
                                            input_scale = sf_in_ub[row_base + row, sf_block]
                                        value = T.cast(x_ub[row_base + row, col_base + col], T.float32) * input_scale
                                    dequant_ub[row, vec_col + col] = value
                                else:
                                    value = x_ub[row_base + row, col_base + col]
                                col_amax = T.max(col_amax, T.abs(value))

                            amax = T.cast(col_amax, T.float32)
                            sf, sf_inv = compute_sf_and_inv(amax)
                            sf_out_ub[sf_row_base + sf_row, col_base + col] = sf

                            for row in T.serial(num_per_tokens):
                                if use_bf16_compute:
                                    value_ub, value_row, value_col = (
                                        (dequant_ub, row, vec_col + col) if in_config.with_sf else (x_ub, row_base + row, col_base + col))
                                    value_f32 = T.cast(value_ub[value_row, value_col], T.float32)
                                else:
                                    value_f32 = dequant_ub[row, vec_col + col]
                                out_ub[row_base + row, col_base + col] = T.cast(
                                    value_f32 * sf_inv, T.float8_e4m3fn, round='rn', sat=True)

    @T.macro
    def pack_sf_rows(unpacked_sf_ub, packed_sf_ub, unpacked_row, packed_row):
        with T.SimdVF(lanes=pack_lanes):
            for col in T.Parallel(block_k):
                packed_sf_ub[packed_row, col * pack_factor] = unpacked_sf_ub[unpacked_row, col]
                packed_sf_ub[packed_row, col * pack_factor + 1] = unpacked_sf_ub[unpacked_row + 1, col]

    @T.prim_func
    def per_channel_cast_kernel_pto(
        x: T.Tensor[(num_tokens, hidden), in_config.dtype],
        out: T.Tensor[(num_tokens, hidden), out_config.dtype],
        out_sf: T.StridedTensor[sf_out_shape, (sf_stride, 1), out_config.sf_dtype],
        x_sf_invs: T.StridedTensor[x_sf_shape, (in_sf_stride, 1), sf_in_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), in_config.dtype)
            out_ub = T.alloc_shared((block_m, block_k), out_config.dtype)
            versions = {x_ub: num_stages, out_ub: num_stages}

            if in_config.with_sf:
                sf_in_ub = T.alloc_shared(sf_in_ub_shape, sf_in_dtype)
                dequant_ub = T.alloc_shared((num_per_tokens, quant_chunk_size), dequant_ub_dtype)
                versions[sf_in_ub] = num_stages

            sf_out_ub_dtype = T.uint8 if out_config.use_packed_ue8m0 else T.float32
            aligned_block_k = align(block_k, vector_width // sf_out_ub_dtype.bytes)
            sf_out_ub = T.alloc_shared((sf_rows_per_group * num_blocks_per_group, aligned_block_k), sf_out_ub_dtype)
            versions[sf_out_ub] = 1 if out_config.use_packed_ue8m0 else num_stages
            if out_config.use_packed_ue8m0:
                packed_sf_ub = T.alloc_shared((sf_rows_per_group, block_k * pack_factor), T.uint8)
                versions[packed_sf_ub] = num_stages
            T.annotate_buffer_versions(versions)

            for wave_id in T.Persistent(
                [num_waves],
                1,
                0,
                group_size=1,
                num_stages=num_stages,
                annotations={'multi_buffer_eligible': [buf for buf, n in versions.items() if n != 1]},
            ):
                # Map `wave_id` into (`group_id`, `block_id_in_group`)
                group_id = (wave_id // num_blocks_per_group) * num_vec_cores + core_id
                block_id_in_group = wave_id % num_blocks_per_group

                if group_id < num_groups:
                    # Map (`group_id`, `block_id_in_group`) to (`m_block_id`, `k_block_id`)
                    m_group_id = group_id // num_k_blocks
                    k_block_id = group_id % num_k_blocks
                    m_block_id = m_group_id * num_blocks_per_group + block_id_in_group

                    col = k_block_id * block_k
                    if num_blocks_per_group == 1 or m_block_id * block_m < num_tokens:
                        T.copy(x[m_block_id * block_m, col], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                        if in_config.with_sf:
                            if in_config.use_tma_aligned_col_major_sf:
                                T.copy(
                                    x_sf_invs[col // sf_in_block_k, m_block_id * block_m],
                                    sf_in_ub[: block_k // sf_in_block_k, :block_m],
                                )
                            else:
                                T.copy(
                                    x_sf_invs[m_block_id * block_m, col // num_per_channels],
                                    sf_in_ub[:block_m, : block_k // num_per_channels],
                                )
                        quantize_block(
                            x_ub,
                            out_ub,
                            sf_out_ub,
                            sf_in_ub if in_config.with_sf else None,
                            dequant_ub if in_config.with_sf else None,
                            sf_row_base=block_id_in_group * sf_rows_per_group,
                        )
                        T.copy(out_ub, out[m_block_id * block_m, col])

                    if block_id_in_group == num_blocks_per_group - 1:
                        sf_row = m_group_id * sf_rows_per_group
                        # Pack two stage output sf together if using ue8m0 scale factor output
                        if out_config.use_packed_ue8m0:
                            for packed_row in T.serial(sf_rows_per_group):
                                if m_group_id * (block_m * num_blocks_per_group) + 2 * packed_row * num_per_tokens < num_tokens:
                                    pack_sf_rows(sf_out_ub, packed_sf_ub, 2 * packed_row, packed_row)
                            valid_rows = T.alloc_var(T.int32, init=T.min(sf_rows_per_group, sf_out_shape[0] - sf_row))
                            T.copy(packed_sf_ub[0:valid_rows, :], out_sf[sf_row, col * pack_factor])
                        else:
                            T.copy(sf_out_ub, out_sf[sf_row, col])

    return per_channel_cast_kernel_pto
