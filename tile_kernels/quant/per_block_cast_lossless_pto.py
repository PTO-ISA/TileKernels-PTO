import math

import tilelang

from tile_kernels.quant.common import *

# Re-bind below the star import: tile_kernels.quant.common exports its own `T`.
from tilelang.ascend import language as T


def get_sf_storage(config, dtype):
    if config.use_packed_ue8m0:
        return T.uint16, get_packed_ue8m0_pack_factor()
    return dtype, 1


@T.macro
def init_fp4_to_fp8_map(fp4_to_fp8_map_ub, invalid_exp_ub):
    with T.SimdVF(lanes=256):
        # `lanes` is the lane index (source: vci over 256 byte lanes).
        for lanes in T.Parallel(256):
            code = lanes & 0x0F
            magnitude = code & 0x07

            # E4M3 magnitude encodings for FP4 magnitudes 0, 0.5, 1, 1.5,
            # 2, 3, 4, 6.
            base = (magnitude << 2) + 0x30
            base = T.Select(magnitude == 1, 0x30, base)

            # The lookup index packs exponent delta in the high nibble and the
            # E2M1 code in the low nibble.  Bias by -5 output exponents here.
            delta = ((lanes >> 1) & 0x78) + 216
            scaled = base + delta
            scaled = T.Select(magnitude != 0, scaled, 0)
            sign = (code & 0x08) << 4
            # uint8 wrap: the source adds and shifts in 8-bit lanes.
            fp4_to_fp8_map_ub[lanes] = T.cast((scaled | sign) & 0xFF, T.uint8)
        invalid_exp_ub[0] = 0


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_per_block_cast_lossless_kernel_pto(
    hidden: int,
    in_config: CastInputConfig,
    out_config: CastOutputConfig,
    num_vec_cores: int,
):
    assert in_config.dtype == T.float4_e2m1fn and out_config.dtype == T.float8_e4m3fn
    assert in_config.sf_block == (1, 32) and out_config.sf_block == (32, 32)
    assert out_config.round_sf
    assert not in_config.use_tma_aligned_col_major_sf or in_config.use_packed_ue8m0
    assert not out_config.use_tma_aligned_col_major_sf or out_config.use_packed_ue8m0
    assert hidden % 256 == 0

    block_k = math.gcd(2048, hidden)
    block_m = 32
    num_stages = 2
    num_per_channels = in_config.sf_block[1]
    num_sf_cols_per_block = block_k // num_per_channels
    vec_size = 64
    assert vec_size * num_per_channels >= block_k

    sf_dtype, in_pack_factor = get_sf_storage(in_config, T.uint32)
    num_sf_load_cols = num_sf_cols_per_block // in_pack_factor
    out_sf_dtype, out_pack_factor = get_sf_storage(out_config, T.float32)
    num_sf_store_cols = num_sf_cols_per_block // out_pack_factor
    if in_config.use_tma_aligned_col_major_sf:
        sf_load_ub_shape = (num_sf_load_cols, block_m * in_pack_factor)
    else:
        sf_load_ub_shape = (block_m, vec_size * in_pack_factor)
    if out_config.use_tma_aligned_col_major_sf:
        num_batched_tiles = 2
        out_sf_shape_ub = (max(num_sf_store_cols, 4 * out_pack_factor), num_batched_tiles * out_pack_factor)
    else:
        num_batched_tiles = 1
        out_sf_shape_ub = (1, max(num_sf_store_cols, 8 * out_pack_factor) * out_pack_factor)
    num_tokens = T.dynamic('num_tokens')
    in_sf_shape = get_sf_shape((num_tokens, hidden), in_config)
    out_sf_shape = get_sf_shape((num_tokens, hidden), out_config)
    if in_config.use_tma_aligned_col_major_sf:
        in_sf_stride = T.dynamic('in_sf_stride')
    else:
        in_sf_stride = in_sf_shape[1]
    if out_config.use_tma_aligned_col_major_sf:
        out_sf_stride = T.dynamic('out_sf_stride')
    else:
        out_sf_stride = out_sf_shape[1]

    # One lane per packed FP4 byte, so a unit covers 2 * quant_vec_size columns.
    # 256 lanes (512 columns per body) whenever a row is that wide: the table
    # promotion that turns `map[idx]` into a hoisted `vload(size=256) + vselr`
    # needs the unit width to match the 256-entry table (`vselr` requires equal
    # source/index lane counts), so the 256-lane form is the one that can use it.
    # block_k == 256 (a 256-column row) stays at 128 lanes.
    # groups_per_chunk is the number of 32-channel blocks per chunk, and
    # bytes_per_group the packed bytes one input scale covers -- also the run of
    # lanes that shares one exponent.
    quant_vec_size = min(256, block_k // 2)
    num_quant_chunks = block_k // (2 * quant_vec_size)
    groups_per_chunk = 2 * quant_vec_size // num_per_channels
    bytes_per_group = num_per_channels // 2
    sf_exp_cols = max(num_sf_cols_per_block, 16)

    @T.macro
    def load_sf(sf_load_ub, row, k):
        # One input scale exponent per (token row, SF column): the ue8m0 byte,
        # or the f32 exponent field (source: vld + vshrs/vpack).  Returned as
        # int32 so max/min fold scalar lanes; stored back as uint16.
        if in_config.use_tma_aligned_col_major_sf:
            # Column-major SF: the source gathers by lane, so index directly.
            sf_load_flat = T.view(sf_load_ub, (num_sf_load_cols * block_m * in_pack_factor,))
            if in_config.use_packed_ue8m0:
                offsets = (k // in_pack_factor) * block_m * in_pack_factor + (k % in_pack_factor) + row * in_pack_factor
            else:
                offsets = k * block_m + row
            values = sf_load_flat[T.cast(offsets, T.uint16)]
        else:
            values = sf_load_ub[row, k]
        if sf_dtype == T.uint16:
            return T.cast(values, T.int32)
        return T.cast(T.reinterpret(values, T.uint32) >> 23, T.int32)

    @T.macro
    def copy_sf(x_sf, sf_load_ub, row_start, pid_k):
        if in_config.use_tma_aligned_col_major_sf:
            col_start = T.alloc_var(T.int32, init=pid_k * num_sf_load_cols)
            T.copy(x_sf[col_start, row_start * in_pack_factor], sf_load_ub[:num_sf_load_cols, : block_m * in_pack_factor])
        else:
            col_start = T.alloc_var(T.int32, init=pid_k * num_sf_cols_per_block)
            T.copy(x_sf[row_start, col_start], sf_load_ub[:block_m, :num_sf_cols_per_block])

    @T.macro
    def reduce_sf(sf_load_ub, sf_exp_ub, out_sf_ub, invalid_exp_ub, store_row):
        if out_config.use_tma_aligned_col_major_sf:
            # Byte-relative offsets (source: vscatter over pair_index/byte_index).
            out_sf_flat = T.view(out_sf_ub, (out_sf_shape_ub[0] * num_batched_tiles * out_pack_factor,))
        with T.SimdVF(lanes=vec_size):
            # No mask / vdup temporaries: the Parallel unit carries the lanes and
            # `zero` / `six` are plain scalars.  The cross-lane max of `invalid`
            # (source: vcmax, then vmax against UB) is an int32 max reducer
            # seeded with the value already accumulated in UB.
            max_invalid = T.alloc_reducer((1,), T.int32, op='max')
            acc_invalid = T.alloc_local((1,), T.int32)
            T.reducer_init(max_invalid, invalid_exp_ub[0])
            for k in T.Parallel(num_sf_cols_per_block):
                max_exp = T.alloc_var(T.int32, init=0)
                min_exp = T.alloc_var(T.int32, init=T.max_value(T.uint16))
                for row in T.serial(block_m):
                    in_exp = load_sf(sf_load_ub, row, k)
                    sf_exp_ub[row, k] = T.cast(in_exp, T.uint16)
                    max_exp = T.max(max_exp, in_exp)
                    min_exp = T.min(min_exp, in_exp)
                out_exp = T.max(max_exp, 6) - 6
                sf_exp_ub[block_m, k] = T.cast(out_exp - 5, T.uint16)
                invalid = out_exp - T.min(out_exp, min_exp + 5)
                T.reducer_update(max_invalid[0], invalid)

                # out_sf: one ue8m0 byte, or its f32 bit pattern, per SF column.
                if out_config.use_tma_aligned_col_major_sf:
                    offsets = (k // out_pack_factor) * (num_batched_tiles * out_pack_factor) + store_row * out_pack_factor + k % out_pack_factor
                    out_sf_flat[T.cast(offsets, T.uint16)] = T.cast(out_exp, T.uint8)
                elif out_sf_dtype == T.uint16:
                    out_sf_ub[0, k] = T.cast(out_exp, T.uint8)
                else:
                    out_sf_ub[0, k] = T.reinterpret(T.cast(out_exp, T.uint32) << 23, T.float32)
            T.finalize_reducer(max_invalid, acc_invalid)
            invalid_exp_ub[0] = acc_invalid[0]

    @T.macro
    def quant_chunk(sf_exp_flat, x_u8_ub, out_u16_ub, fp4_to_fp8_map_ub, out_exp, lane, row, chunk):
        # in_exp for this lane's 32-channel block (source: vld E2B_B16, then
        # vbrc group=8); `out_exp` is the same table row for block_m.  Both are
        # truncated to 8 bits first: the staging row holds `out_exp - 5`, and the
        # source's vcvt to uint8 is what turns that into the -5-biased nibble.
        offsets = row * sf_exp_cols + chunk * groups_per_chunk + lane // bytes_per_group
        in_exp = T.cast(sf_exp_flat[T.cast(offsets, T.uint16)], T.int32) & 0xFF
        # Nibble arithmetic stays in uint8 lanes: the lookup index is modulo 256
        # by construction, so widening the packed byte to int32, masking every
        # add and multiplying the exponent delta cost 16 statements per row body
        # for nothing (48 -> 32 statements; 62.3 -> 46.4us at 8064x6144).
        delta = T.cast(in_exp - out_exp, T.uint8)
        packed = x_u8_ub[row, chunk * quant_vec_size + lane]
        fp4_codes_u8_0 = packed & T.uint8(0x0F)
        fp4_codes_u8_1 = packed >> 4
        index_0 = fp4_codes_u8_0 + T.cast(delta << 4, T.uint8)
        index_1 = fp4_codes_u8_1 + T.cast(delta << 4, T.uint8)
        quantized_0 = T.cast(fp4_to_fp8_map_ub[T.cast(index_0, T.uint16)], T.uint16)
        quantized_1 = T.cast(fp4_to_fp8_map_ub[T.cast(index_1, T.uint16)], T.uint16)
        # The two FP8 codes of one packed FP4 byte are adjacent in memory.
        out_u16_ub[row, chunk * quant_vec_size + lane] = quantized_0 | (quantized_1 << 8)

    @T.macro
    def quant(sf_exp_ub, x_ub, out_ub, fp4_to_fp8_map_ub):
        # No `mask` / `fp4_to_fp8_map` register temporaries: 0x0F is a literal in
        # quant_chunk and the table is read out of UB by the lookup.  The source's
        # `block_k == 256` branch only exists to pair two rows per vintlv; with
        # byte lanes both cases take the chunk loop (block_k == 256 is one chunk).
        # Byte views of the kernel buffers: the unit owns packed bytes, not FP4
        # elements, and writes each pair as one uint16 word.
        x_u8_ub = T.view(x_ub, (block_m, block_k // 2), T.uint8)
        out_u16_ub = T.view(out_ub, (block_m, block_k // 2), T.uint16)
        sf_exp_flat = T.view(sf_exp_ub, ((block_m + 1) * sf_exp_cols,))
        with T.SimdVF(lanes=quant_vec_size):
            for chunk in T.serial(num_quant_chunks):
                for lane in T.Parallel(quant_vec_size):
                    offsets = block_m * sf_exp_cols + chunk * groups_per_chunk + lane // bytes_per_group
                    out_exp = T.cast(sf_exp_flat[T.cast(offsets, T.uint16)], T.int32) & 0xFF
                    for row in T.serial(block_m):
                        quant_chunk(sf_exp_flat, x_u8_ub, out_u16_ub, fp4_to_fp8_map_ub, out_exp, lane, row, chunk)

    @T.prim_func
    def kernel(
        x: T.Tensor[(num_tokens, hidden), in_config.dtype],
        x_sf: T.StridedTensor[in_sf_shape, (in_sf_stride, 1), in_config.sf_dtype],
        out: T.Tensor[(num_tokens, hidden), out_config.dtype],
        out_sf: T.StridedTensor[out_sf_shape, (out_sf_stride, 1), out_config.sf_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), in_config.dtype)
            sf_exp_ub = T.alloc_shared((block_m + 1, sf_exp_cols), T.uint16)
            out_ub = T.alloc_shared((block_m, block_k), out_config.dtype)
            fp4_to_fp8_map_ub = T.alloc_shared((256,), T.uint8)
            sf_load_ub = T.alloc_shared(sf_load_ub_shape, in_config.sf_dtype)
            out_sf_ub = T.alloc_shared(out_sf_shape_ub, out_config.sf_dtype)
            invalid_exp_ub = T.alloc_shared((16,), T.int32)
            T.annotate_buffer_versions(
                {
                    x_ub: num_stages,
                    sf_load_ub: num_stages,
                    sf_exp_ub: num_stages,
                    out_ub: num_stages,
                    out_sf_ub: num_stages,
                    invalid_exp_ub: 1,
                }
            )
            init_fp4_to_fp8_map(fp4_to_fp8_map_ub, invalid_exp_ub)
            for pid_m, pid_k in T.Persistent(
                [num_tokens // (block_m * num_batched_tiles), hidden // block_k],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                for batch in T.serial(num_batched_tiles):
                    tile_m = T.alloc_var(T.int32, init=pid_m * num_batched_tiles + batch)
                    row_start = T.alloc_var(T.int32, init=tile_m * block_m)
                    T.copy(x[row_start, pid_k * block_k], x_ub[:block_m, :])
                    copy_sf(x_sf, sf_load_ub, row_start, pid_k)
                    reduce_sf(sf_load_ub, sf_exp_ub, out_sf_ub, invalid_exp_ub, batch)
                    quant(sf_exp_ub, x_ub, out_ub, fp4_to_fp8_map_ub)
                    T.copy(out_ub, out[row_start, pid_k * block_k])
                first_tile = T.alloc_var(T.int32, init=pid_m * num_batched_tiles)
                store_base = T.alloc_var(T.int32, init=pid_k * num_sf_store_cols)
                if out_config.use_tma_aligned_col_major_sf:
                    T.copy(out_sf_ub[:num_sf_store_cols, : num_batched_tiles * out_pack_factor], out_sf[store_base, first_tile * out_pack_factor])
                else:
                    T.copy(out_sf_ub[0, :num_sf_cols_per_block], out_sf[first_tile, store_base * out_pack_factor])
            T.device_assert(invalid_exp_ub[0] == 0)

    return kernel
