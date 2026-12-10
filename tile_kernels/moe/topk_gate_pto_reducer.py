import tilelang
from tilelang.ascend import language as T

from tile_kernels.utils import align, ceil_div


@tilelang.jit(target='pto')
def get_topk_gate_kernel_par1d_red(num_experts: int, num_topk: int, num_vec_cores: int):
    num_stages = 6
    vector_length = 64

    max_vregs_per_group = 6
    num_vregs_per_group = ceil_div(min(num_experts, max_vregs_per_group * vector_length), vector_length)
    experts_per_group = num_vregs_per_group * vector_length
    num_groups = ceil_div(num_experts, experts_per_group)
    num_aligned_experts = num_groups * experts_per_group
    num_aligned_topk = align(num_topk * 2, vector_length)

    num_tokens = T.dynamic('num_tokens')

    @T.prim_func
    def topk_gate_kernel_par1d_red(
        scores: T.Tensor[(num_tokens, num_experts), T.float32],
        topk_idx: T.Tensor[(num_tokens, num_topk), T.int64],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            scores_ub = T.alloc_shared((num_aligned_experts,), T.float32)
            out_ub = T.alloc_shared((num_aligned_topk,), T.int32)
            nonfinite_ub = T.alloc_shared((num_aligned_experts,), T.int32)
            invalid_row_ub = T.alloc_shared((1,), T.int32)
            invalid_all_ub = T.alloc_shared((1,), T.int32)
            topk_idx_view = T.view(topk_idx, (num_tokens, num_topk * 2), T.int32)
            T.annotate_buffer_versions({
                scores_ub: (num_stages, 'iteration'),
                out_ub: (num_stages, 'iteration'),
                invalid_all_ub: 1,
                invalid_row_ub: 1,
            })

            invalid_all_ub[0] = 0

            for w in T.Pipelined(
                T.ceildiv(num_tokens, num_vec_cores),
                num_stages=num_stages,
                annotations={'multi_buffer_eligible': [scores_ub, out_ub]},
            ):
                row = w * num_vec_cores + core_id
                if row < num_tokens:
                    T.copy(scores[row, :], scores_ub[:num_experts])
                    with T.SimdVF(lanes=vector_length):
                        max_score_ub = T.alloc_local((1,), T.float32)
                        winner_ub = T.alloc_local((1,), T.int32)
                        max_red = T.alloc_reducer((1,), T.float32, op='max')
                        idx_red = T.alloc_reducer((1,), T.int32, op='min')
                        for j in T.Parallel(num_aligned_experts):
                            s = scores_ub[j]
                            in_bound = T.Select(j < num_experts, 1, 0)
                            nonfinite_ub[j] = in_bound * T.Select(T.abs(s) < float('inf'), 0, 1)
                            scores_ub[j] = T.Select(j < num_experts, s, float('-inf'))
                        T.reduce_max(nonfinite_ub, invalid_row_ub, dim=0)
                        # Region-level scalar arithmetic is rejected once a
                        # reducer epoch exists, so fold the flag in a 1-lane
                        # unit instead.
                        for _ in T.Parallel(1):
                            invalid_all_ub[0] = T.max(invalid_all_ub[0], invalid_row_ub[0])

                        for k in T.serial(num_topk):
                            # max over the row: vreg partial + one cross-lane fold
                            T.reducer_init(max_red)
                            for j in T.Parallel(num_aligned_experts):
                                sj = scores_ub[j]
                                T.reducer_update(max_red[0], sj)
                            T.finalize_reducer(max_red, max_score_ub)

                            # argmin over (score == max ? idx : INT_MAX), folded
                            # straight into the reducer: no 64-lane candidate
                            # buffer and no second full-row store/load.
                            T.reducer_init(idx_red)
                            for j in T.Parallel(num_aligned_experts):
                                cand = T.Select(scores_ub[j] == max_score_ub[0], j, 2147483647)
                                T.reducer_update(idx_red[0], cand)
                            T.finalize_reducer(idx_red, winner_ub)

                            out_ub[2 * k] = winner_ub[0]
                            out_ub[2 * k + 1] = 0
                            for j in T.Parallel(num_aligned_experts):
                                if j == winner_ub[0]:
                                    scores_ub[j] = float('-inf')

                    T.copy(out_ub[:num_topk * 2], topk_idx_view[row, :])

            T.device_assert(invalid_all_ub[0] == 0, msg='topk_gate input contains nan or inf!')

    return topk_gate_kernel_par1d_red
