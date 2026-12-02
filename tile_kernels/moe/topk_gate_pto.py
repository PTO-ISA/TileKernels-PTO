import tilelang
from tilelang.ascend import language as T

from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.utils import align, ceil_div


@tilelang.jit(target='pto')
def get_topk_gate_kernel_pto(num_experts: int, num_topk: int, num_vec_cores: int):
    num_stages = 6
    vector_length = 64  # SIMD vector length (float32 lanes per vreg)

    # Adaptive: use only as many vregs as needed when num_experts <= 256.
    max_vregs_per_group = 6
    num_vregs_per_group = ceil_div(min(num_experts, max_vregs_per_group * vector_length), vector_length)
    experts_per_group = num_vregs_per_group * vector_length
    num_groups = ceil_div(num_experts, experts_per_group)
    num_aligned_experts = num_groups * experts_per_group

    # Round up to a multiple of vector_length for UB alignment of the index output.
    # The index is written as int32 (low + high), so a row holds `2 * num_topk`.
    num_aligned_topk = align(num_topk * 2, vector_length)

    # One tile of `block_m` rows; the buffers are `num_stages`-versioned.
    # A core owns at most this many rows at the smallest benchmark batch, and a
    # taller tile would spend the same vector work on padded rows.
    rows_per_core = ceil_div(512, num_vec_cores)
    max_ub_size = get_max_ub_per_vector_core(use_simt=False)
    ub_budget = max_ub_size * 4 // 5
    per_row_bytes = 4 * (2 * num_aligned_experts + num_aligned_topk) + 8
    # Keep six versions when they hold a full tile; drop stages only when they
    # cannot (E=1025/k=32 needs 2 to fit the same rows).
    while num_stages > 1 and ub_budget // num_stages // per_row_bytes < rows_per_core:
        num_stages -= 1
    block_m = max(1, min(64, rows_per_core, ub_budget // num_stages // per_row_bytes))

    num_tokens = T.dynamic('num_tokens')

    @T.prim_func
    def topk_gate_kernel_pto(
        scores: T.Tensor[(num_tokens, num_experts), T.float32],
        topk_idx: T.Tensor[(num_tokens, num_topk), T.int64],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            scores_ub = T.alloc_shared((block_m, num_aligned_experts), T.float32)
            index_ub = T.alloc_shared((block_m, num_aligned_experts), T.int32)
            out_ub = T.alloc_shared((block_m, num_aligned_topk), T.int32)
            invalid_logits_ub = T.alloc_shared((num_aligned_experts,), T.int32)
            max_ub = T.alloc_shared((block_m,), T.float32)
            winner_ub = T.alloc_shared((block_m,), T.int32)
            num_rows_ub = T.alloc_shared((1,), T.int32)
            invalid_one_ub = T.alloc_shared((1,), T.int32)
            topk_idx_view = T.view(topk_idx, (num_tokens, num_topk * 2), T.int32)
            # Keyed by iteration: a plain version count makes the index a runtime
            # counter, which the verifier cannot classify.
            T.annotate_buffer_versions({
                scores_ub: (num_stages, 'iteration'),
                index_ub: (num_stages, 'iteration'),
                out_ub: (num_stages, 'iteration'),
                invalid_logits_ub: (num_stages, 'iteration'),
                num_rows_ub: (num_stages, 'iteration'),
                invalid_one_ub: (num_stages, 'iteration'),
            })

            num_rows = T.min(block_m, T.max(1, T.ceildiv(num_tokens, num_vec_cores)))
            for w in T.Persistent(
                [T.ceildiv(num_tokens, num_rows)],
                num_vec_cores,
                core_id,
                num_stages=num_stages,
            ):
                row_start = w * num_rows
                rows_here = T.min(num_rows, num_tokens - row_start)
                num_rows_ub[0] = rows_here
                T.copy(scores[row_start : row_start + rows_here, :], scores_ub[:rows_here, :num_experts])

                with T.SimdVF(lanes=vector_length):
                    # Padding lanes score -inf; `(s - s) != 0` folds to a constant
                    # on the host, so test finiteness with a hardware compare.
                    for r, i in T.Parallel(block_m, num_aligned_experts):
                        s = scores_ub[r, i]
                        in_bound = T.Select(
                            (i < num_experts) and (r < num_rows_ub[0]),
                            T.int32(1),
                            T.int32(0),
                        )
                        nonfinite = T.Select(
                            T.abs(s) < T.infinity(T.float32), T.int32(0), T.int32(1)
                        )
                        index_ub[r, i] = in_bound * nonfinite
                        if not (i < num_experts):
                            scores_ub[r, i] = -T.infinity(T.float32)
                    T.reduce_max(index_ub, invalid_logits_ub, dim=0)
                    T.reduce_max(invalid_logits_ub, invalid_one_ub, dim=0)
                T.device_assert(invalid_one_ub[0] == 0, msg='topk_gate input contains nan or inf!')

                with T.SimdVF(lanes=vector_length):
                    for k in T.serial(num_topk):
                        # Get max value.
                        T.reduce_max(scores_ub, max_ub, dim=1)
                        # Get minimal idx for all values equal to max.
                        for r, i in T.Parallel(block_m, num_aligned_experts):
                            index_ub[r, i] = T.Select(
                                scores_ub[r, i] == max_ub[r],
                                i,
                                T.max_value(T.int32),
                            )
                        T.reduce_min(index_ub, winner_ub, dim=1)
                        # Mask out the winner lane so the next k picks the next best.
                        for r, i in T.Parallel(block_m, num_aligned_experts):
                            if i == winner_ub[r]:
                                scores_ub[r, i] = -T.infinity(T.float32)
                        for r in T.Parallel(block_m):
                            out_ub[r, 2 * k] = winner_ub[r]
                            out_ub[r, 2 * k + 1] = T.int32(0)

                T.copy(out_ub[:rows_here, : num_topk * 2], topk_idx_view[row_start : row_start + rows_here, :])

    return topk_gate_kernel_pto
