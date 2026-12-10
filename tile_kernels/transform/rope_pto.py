from typing import Any

import tilelang
import tilelang.ascend.language as T

from tile_kernels.config import get_max_ub_per_vector_core, get_num_vec_cores

SIMD_LANES = 64


@tilelang.jit(target='pto')
def get_rope_kernel_pto(
    dtype: T.dtype,
    positions_dtype: T.dtype,
    nheads: int,
    rotary_dim: int,
    has_position_tensor: bool,
    interleaved: bool,
    conjugate: bool,
    cos_sin_stride: int,
    x_stride_0: int,
    x_stride_1: int,
) -> Any:
    assert dtype in (T.bfloat16, T.float32)
    assert positions_dtype in (T.int32, T.int64)
    assert rotary_dim in (64, 128)

    half_dim = rotary_dim // 2
    num_vec_cores = get_num_vec_cores()
    dtype_size = dtype.bytes
    bytes_per_row = nheads * rotary_dim * dtype_size + rotary_dim * 4
    max_ub_size = get_max_ub_per_vector_core(use_simt=False)
    num_stages = min(3, max_ub_size // bytes_per_row)
    ub_block_tokens = min(SIMD_LANES, max_ub_size // (num_stages * bytes_per_row))
    block_tokens = 1 << (ub_block_tokens.bit_length() - 1)
    can_bulk_copy = x_stride_0 == nheads * x_stride_1 or x_stride_1 == rotary_dim

    batch = T.dynamic('batch')
    seqlen = T.dynamic('seqlen')
    seqlen_ro = T.dynamic('seqlen_ro')
    x_stride_b = T.dynamic('x_stride_b')
    positions_stride_b = T.dynamic('positions_stride_b')

    @T.prim_func
    def _rope_kernel(
        x: T.StridedTensor((batch, seqlen, nheads, rotary_dim), (x_stride_b, x_stride_0, x_stride_1, 1), dtype),  # type: ignore
        cos_sin_cache: T.StridedTensor((seqlen_ro, rotary_dim), (cos_sin_stride, 1), T.float32),  # type: ignore
        positions: T.StridedTensor((batch, seqlen), (positions_stride_b, 1), positions_dtype),  # type: ignore
        seqlen_offsets: T.int32,
    ) -> None:
        T.assume(seqlen > 0)
        with T.Kernel(num_vec_cores) as core:
            x_ub = T.alloc_shared((block_tokens, nheads, rotary_dim), dtype)
            cos_sin_ub = T.alloc_shared((block_tokens, rotary_dim), T.float32)
            T.annotate_buffer_versions({x_ub: num_stages, cos_sin_ub: num_stages})

            for batch_id, token_block in T.Persistent(
                [batch, T.ceildiv(seqlen, block_tokens)], num_vec_cores, core, group_size=1, num_stages=num_stages
            ):
                token_start = token_block * block_tokens
                rows = T.min(block_tokens, seqlen - token_start)
                if can_bulk_copy:
                    T.copy(x[batch_id, token_start, 0, 0], x_ub[:rows, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                else:
                    for row in T.serial(block_tokens):
                        if row < rows:
                            T.copy(x[batch_id, token_start + row, 0, 0], x_ub[row, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                if has_position_tensor:
                    for row in T.serial(block_tokens):
                        if row < rows:
                            position = positions[batch_id, token_start + row] + seqlen_offsets
                            T.copy(cos_sin_cache[position, 0], cos_sin_ub[row, :])
                else:
                    position = token_start + seqlen_offsets
                    T.copy(cos_sin_cache[position, 0], cos_sin_ub[:rows, :])

                with T.SimdVF(lanes=SIMD_LANES):
                    for row in T.serial(block_tokens):
                        for head in T.serial(nheads):
                            for i in T.Parallel(half_dim):
                                first_col = i * 2 if interleaved else i
                                second_col = i * 2 + 1 if interleaved else i + half_dim
                                first = T.cast(x_ub[row, head, first_col], T.float32)
                                second = T.cast(x_ub[row, head, second_col], T.float32)
                                cosine = cos_sin_ub[row, i]
                                sine = cos_sin_ub[row, i + half_dim]
                                signed_sine, neg_sine = (sine, -sine) if conjugate else (-sine, sine)
                                # VMI rounds the second-product before the fused add.
                                out_first = T.call_intrin('float32', 'tirx.fma', first, cosine, second * signed_sine)
                                out_second = T.call_intrin('float32', 'tirx.fma', first, neg_sine, second * cosine)
                                x_ub[row, head, first_col] = T.cast(out_first, dtype)
                                x_ub[row, head, second_col] = T.cast(out_second, dtype)
                if can_bulk_copy:
                    T.copy(x_ub[:rows, :, :], x[batch_id, token_start, 0, 0])
                else:
                    for row in T.serial(block_tokens):
                        if row < rows:
                            T.copy(x_ub[row, :, :], x[batch_id, token_start + row, 0, 0])

    return _rope_kernel
