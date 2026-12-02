import math
import tilelang

from tile_kernels.utils import align
from tile_kernels.quant.common import *

# Re-bind below the star import: tile_kernels.quant.common exports its own `T`.
from tilelang.ascend import language as T


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_per_block_cast_kernel_pto(
    hidden: int,
    in_config: CastInputConfig,
    out_config: CastOutputConfig,
    sf_only: bool,
    cast_only: bool,
    num_vec_cores: int,
):
    num_per_tokens, num_per_channels = out_config.sf_block
    assert (num_per_tokens, num_per_channels) == (32, 32)
    assert out_config.dtype in (T.float4_e2m1fn, T.float8_e4m3fn)
    quant_max = 6.0 if out_config.dtype == T.float4_e2m1fn else 448.0

    block_k_limit = 512 if in_config.dtype == T.float32 else 1024
    block_k = align(math.gcd(block_k_limit, hidden), 128)
    block_m = num_per_tokens
    num_stages = 2

    num_sf_cols_per_block = block_k // num_per_channels
    pack_factor = get_packed_ue8m0_pack_factor()
    assert num_sf_cols_per_block % pack_factor == 0
    packed_sf_cols_per_block = num_sf_cols_per_block // pack_factor
    num_stored_sf_cols_per_block = packed_sf_cols_per_block if out_config.use_packed_ue8m0 else num_sf_cols_per_block
    sf_ub_dtype = T.uint8 if out_config.use_packed_ue8m0 else T.float32

    token_group = 4 if out_config.use_tma_aligned_col_major_sf and out_config.use_packed_ue8m0 else 1

    num_tokens = T.dynamic('num_tokens')
    sf_shape = get_sf_shape((num_tokens, hidden), out_config)
    sf_stride = T.dynamic('sf_stride')

    vec_size = 128
    num_blk_per_vec = vec_size // num_per_channels  # blocks (reducers) per 128-column chunk
    num_chunks = block_k // vec_size
    # One scale per (num_per_channels, num_per_channels) block: a chunk's segment
    # is exactly num_blk_per_vec elements. The vectorizer emits the store as a
    # static prefix predicate, which lowers to an exact unaligned streaming store
    # (vstus/vstas), so the segment no longer has to be padded to 32 bytes.
    sf_chunk_stride = num_blk_per_vec


    @T.macro
    def f32_to_bf16_round_odd(x):  # round_odd=False means round_to_zero here
        # in this kernel, we ensure that round_odd=False is used only when the low 16bit of fp32 inputs are all zero.
        bits = T.reinterpret(x, T.uint32)
        low = bits & 0xFFFF
        high = bits >> 16
        return T.reinterpret(T.cast(high | T.min(low, 1), T.uint16, sat=False), T.bfloat16)

    @T.macro
    def get_scale_and_inv(amax):
        if not out_config.round_sf:
            return amax / quant_max, quant_max / amax
        raw = amax * (1.0 / quant_max)
        bits = T.reinterpret(raw, T.uint32)
        exp = ((bits - 1) >> 23) + 1
        scale = T.reinterpret(exp << 23, T.float32)
        inv = T.reinterpret((254 - exp) << 23, T.float32)
        return scale, inv

    def accumulate_block_max(accs, col, value):
        for k, acc in enumerate(accs):
            keep = T.Select(col < (k + 1) * num_per_channels, T.Select(col < k * num_per_channels, 0.0, value), 0.0)
            T.evaluate(T.reducer_update(acc[0], keep))

    def select_ub_block(values, base, col):
        # Plain Python (untraced): expand "which block owns this lane" into a
        # comparison chain over lane-uniform UB reads.  Indexing by col directly
        # would be a per-lane load of a scalar array (gather), which costs a vgather
        # and feeds the layout solver the strided pattern that makes it blow up.
        # TODO(support runtime indexing of a reducer array): with that, this chain
        # becomes one grouped read plus a broadcast (PTO-ISA/tilelang#18).
        value = values[base + num_blk_per_vec - 1]
        for k in range(num_blk_per_vec - 1):
            value = T.Select(col < (k + 1) * num_per_channels, values[base + k], value)
        return value

    @T.macro
    def store_scale(sf_ub, sf_row, index, value):
        if out_config.use_packed_ue8m0:
            byte = T.cast(T.reinterpret(value, T.uint32) >> 23, T.uint8, sat=False)
            if out_config.use_tma_aligned_col_major_sf:
                sf_ub[index, sf_row] = byte
            else:
                sf_ub[sf_row, index] = byte
        else:
            if out_config.use_tma_aligned_col_major_sf:
                sf_ub[index, sf_row] = value
            else:
                sf_ub[sf_row, index] = value

    @T.macro
    def quant_block(x_ub, sf_ub, amax_ub, inv_ub, out_ub, sf_row):
        with T.SimdVF(lanes=vec_size):
            for chunk in T.serial(block_k // vec_size):
                block_amax = [T.alloc_local((1,), T.float32) for _ in range(num_blk_per_vec)]

                if not cast_only:
                    accs = [T.alloc_reducer((1,), T.float32, op='max') for _ in range(num_blk_per_vec)]
                    for acc in accs:
                        T.reducer_init(acc, out_config.clamp_min_value)
                    for col in T.Parallel(vec_size):
                        # Row pass first: one per-lane register accumulator holds the
                        # column maximum, so x is loaded once per row.  The block
                        # routing then runs once per column instead of once per row.
                        if in_config.dtype == T.bfloat16:
                            # bf16 input accumulates in bf16 and widens once, like the
                            # ASC and VMI kernels: no cast inside the row loop.
                            col_amax = T.alloc_var(T.bfloat16, init=T.bfloat16(0.0))
                        else:
                            col_amax = T.alloc_var(T.float32, init=0.0)
                        for row in T.serial(num_per_tokens):
                            col_amax = T.max(col_amax, T.abs(x_ub[row, chunk * vec_size + col]))
                        accumulate_block_max(accs, col, T.cast(col_amax, T.float32))
                    for acc, amax in zip(accs, block_amax):
                        T.finalize_reducer(acc, amax)
                else:
                    for k, amax in enumerate(block_amax):
                        amax[0] = sf_ub[0, chunk * sf_chunk_stride + k]

                # Stage the per-block maxima in UB: the derive unit addresses them
                # by lane, one lane per block.
                for k, amax in enumerate(block_amax):
                    amax_ub[chunk * num_blk_per_vec + k] = amax[0]

                # One lane per reducer result: the scale goes out contiguously and the
                # inverse is staged in UB for the quantization unit.
                for sf_col in T.Parallel(num_blk_per_vec):
                    index = chunk * num_blk_per_vec + sf_col
                    if cast_only:
                        # The caller's sf *is* the scale; only the inverse is ours.
                        scale = amax_ub[index]
                        if out_config.round_sf:
                            exponent = T.reinterpret(scale, T.uint32) >> 23
                            inverse = T.reinterpret((254 - exponent) << 23, T.float32)
                        else:
                            inverse = 1.0 / scale
                    else:
                        scale, inverse = get_scale_and_inv(amax_ub[index])
                        store_scale(sf_ub, sf_row, chunk * sf_chunk_stride + sf_col, scale)
                    inv_ub[chunk * sf_chunk_stride + sf_col] = inverse

                if not sf_only:
                    for col in T.Parallel(vec_size):
                        inverse = select_ub_block(inv_ub, chunk * sf_chunk_stride, col)
                        inverse = T.cast(inverse, T.bfloat16) if get_sf_inv_dtype(in_config.dtype, out_config) == T.bfloat16 else inverse
                        for row in T.serial(num_per_tokens):
                            x = x_ub[row, chunk * vec_size + col]
                            if in_config.dtype == T.bfloat16 and out_config.round_sf:
                                quantized_bf16 = x * inverse
                                if out_config.dtype == T.float8_e4m3fn:
                                    quantized = T.cast(quantized_bf16, T.float32)
                            else:
                                if in_config.dtype == T.bfloat16:
                                    values_f32 = T.cast(x, T.float32)
                                else:
                                    values_f32 = x
                                quantized = values_f32 * inverse
                                if out_config.dtype == T.float4_e2m1fn:
                                    quantized_bf16 = f32_to_bf16_round_odd(quantized)

                            if out_config.dtype == T.float4_e2m1fn:
                                out_ub[row, chunk * vec_size + col] = T.cast(
                                    quantized_bf16, T.float4_e2m1fn, round='rn'
                                )
                            else:
                                out_ub[row, chunk * vec_size + col] = T.cast(
                                    quantized, T.float8_e4m3fn, round='rn', sat=True
                                )

    @T.prim_func
    def per_block_cast_kernel_pto(
        x: T.Tensor[(num_tokens, hidden), in_config.dtype],
        out: T.Tensor[(num_tokens, hidden), out_config.dtype],
        out_sf: T.StridedTensor[sf_shape, (sf_stride, 1), out_config.sf_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), in_config.dtype)
            # The store stride is unpadded (see sf_chunk_stride), but a versioned
            # buffer still needs a 32-byte-aligned version slot: pad the row tail
            # only, so the per-chunk segments keep their exact length.
            sf_cols = align(num_sf_cols_per_block, 32 * 8 // sf_ub_dtype.bits)
            if out_config.use_tma_aligned_col_major_sf:
                sf_ub = T.alloc_shared((sf_cols, token_group), sf_ub_dtype)
            else:
                sf_ub = T.alloc_shared((token_group, sf_cols), sf_ub_dtype)
            out_ub = T.alloc_shared((block_m, block_k), out_config.dtype)
            # Per-block staging: maxima for the derive unit, inverses for the
            # quantization unit.
            amax_ub = T.alloc_shared((num_sf_cols_per_block,), T.float32)
            inv_ub = T.alloc_shared((num_chunks * sf_chunk_stride,), T.float32)

            versions = {
                x_ub: (num_stages, 'iteration'),
                sf_ub: (num_stages, 'iteration'),
                amax_ub: 1,
                inv_ub: 1,
            }
            if not sf_only:
                versions[out_ub] = (num_stages, 'iteration')
            T.annotate_buffer_versions(versions)

            for pid_x, pid_y in T.Persistent(
                [T.ceildiv(num_tokens, block_m * token_group), T.ceildiv(hidden, block_k)],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                sf_m_base = T.alloc_var(T.int32, init=pid_x * token_group)
                sf_k_base = T.alloc_var(T.int32, init=pid_y * num_sf_cols_per_block)
                stored_sf_k_base = T.alloc_var(T.int32, init=pid_y * num_stored_sf_cols_per_block)
                for token_offset in T.serial(token_group):
                    token_block = sf_m_base + token_offset
                    T.copy(x[token_block * block_m, pid_y * block_k], x_ub[0:block_m, 0:block_k])
                    if cast_only:
                        T.copy(out_sf[token_block, sf_k_base], sf_ub[0:1, 0:num_sf_cols_per_block])
                    quant_block(x_ub, sf_ub, amax_ub, inv_ub, out_ub, token_offset)
                    if not sf_only:
                        T.copy(out_ub[0:block_m, 0:block_k], out[token_block * block_m, pid_y * block_k])
                if not cast_only:
                    if out_config.use_packed_ue8m0:
                        output_sf = T.Tensor((sf_shape[0], sf_shape[1] * pack_factor), T.uint8, out_sf.data)
                        output_sf_base = stored_sf_k_base * pack_factor
                    else:
                        output_sf = out_sf
                        output_sf_base = stored_sf_k_base
                    if out_config.use_tma_aligned_col_major_sf:
                        T.copy(sf_ub[0:num_sf_cols_per_block, 0:token_group], output_sf[output_sf_base, sf_m_base])
                    else:
                        T.copy(sf_ub[0:token_group, 0:num_sf_cols_per_block], output_sf[sf_m_base, output_sf_base])

    return per_block_cast_kernel_pto
