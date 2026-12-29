import tilelang
from tilelang.ascend import language as T

from tile_kernels.config import get_num_vec_cores
from tile_kernels.moe.sqrt_softplus import sqrt_softplus_backward_pto
from tile_kernels.utils import align


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True})
def get_moe_topk_gate_backward_kernel_pto(num_topk: int, num_routed_experts: int, aux_exists: bool):
    num_stages = 2
    vector_length = 64  # SIMD vector length (float32 lanes per vreg)
    max_num_topk = 32  # Keep the same top-k limit as forward.

    # One power-of-two shuffle group per token, as in the ASC kernel.
    assert 1 <= num_topk <= max_num_topk
    reduction_steps = (num_topk - 1).bit_length()
    topk_width = 1 << reduction_steps
    rows_per_vec = vector_length // topk_width
    idx_stride = align(num_topk * 2, 8)  # int64 indices viewed as pairs of int32.
    weight_stride = align(num_topk, 8)
    num_vec_cores = get_num_vec_cores()
    num_aligned_experts = align(num_routed_experts, vector_length)
    num_vregs = num_aligned_experts // vector_length
    experts_aligned = num_routed_experts == num_aligned_experts
    if num_aligned_experts <= 256 or (not aux_exists and num_aligned_experts <= 384):
        block_m = 32
    else:
        block_m = 16

    num_tokens = T.dynamic('num_tokens')
    num_seqs = T.dynamic('num_seqs')

    @T.prim_func
    def moe_topk_gate_backward_kernel_pto(
        scores: T.Tensor[(num_tokens, num_routed_experts), T.float32],
        topk_idx: T.Tensor[(num_tokens, num_topk), T.int64],
        topk_weights: T.Tensor[(num_tokens, num_topk), T.float32],
        grad_topk_weights: T.Tensor[(num_tokens, num_topk), T.float32],
        mask: T.Tensor[(num_tokens,), T.bool],
        grad_scores_sum: T.Tensor[(num_seqs, num_routed_experts), T.float32],
        grad_logits: T.Tensor[(num_tokens, num_routed_experts), T.float32],
        routed_scaling_factor: T.float32,
    ):
        with T.Kernel(num_vec_cores) as core_id:
            scores_ub = T.alloc_shared((block_m, num_aligned_experts), T.float32)
            # Temporary sink row for unpredicated vscatter; never copied to GM.
            grad_ub = T.alloc_shared((block_m + 1, num_aligned_experts), T.float32)
            idx_ub = T.alloc_shared((block_m, idx_stride), T.int32)
            weight_ub = T.alloc_shared((block_m, weight_stride), T.float32)
            grad_weight_ub = T.alloc_shared((block_m, weight_stride), T.float32)

            topk_idx_view = T.view(topk_idx, (num_tokens, num_topk * 2), T.int32)
            versions = {
                scores_ub: num_stages,
                grad_ub: num_stages,
                idx_ub: num_stages,
                weight_ub: num_stages,
                grad_weight_ub: num_stages,
            }
            if aux_exists:
                aux_grad_ub = T.alloc_shared((block_m, num_aligned_experts), T.float32)
                mask_ub = T.alloc_shared((block_m,), T.bool)
                versions.update({aux_grad_ub: num_stages, mask_ub: num_stages})
            T.annotate_buffer_versions(versions)

            num_rows = T.min(block_m, T.max(1, T.ceildiv(num_tokens, num_vec_cores)))
            for tile_id in T.Persistent(
                [T.ceildiv(num_tokens, num_rows)],
                num_vec_cores,
                core_id,
                num_stages=num_stages,
                annotations={'multi_buffer_eligible': [grad_ub]},
            ):
                row_start = tile_id * num_rows
                tile_rows = T.min(num_rows, num_tokens - row_start)
                T.copy(scores[row_start : row_start + num_rows, :], scores_ub[:num_rows, :num_routed_experts])
                T.copy(topk_idx_view[row_start : row_start + num_rows, :], idx_ub[:num_rows, : num_topk * 2])
                T.copy(topk_weights[row_start : row_start + num_rows, :], weight_ub[:num_rows, :num_topk])
                T.copy(grad_topk_weights[row_start : row_start + num_rows, :], grad_weight_ub[:num_rows, :num_topk])
                # Bind dynamic loop extents once to avoid symbolic expression explosion in lowering.
                tile_rows_var = T.alloc_var(T.int32, init=tile_rows)
                if aux_exists:
                    tokens_per_seq = T.truncdiv(num_tokens, num_seqs)
                    seq_first = T.truncdiv(row_start, tokens_per_seq)
                    seq_span = T.truncdiv(row_start + tile_rows - 1, tokens_per_seq) - seq_first + 1
                    T.copy(mask[row_start : row_start + num_rows], mask_ub[:num_rows])
                    T.copy(grad_scores_sum[seq_first : seq_first + seq_span, :], aux_grad_ub[:seq_span, :num_routed_experts])
                    tokens_per_seq_var = T.alloc_var(T.int32, init=tokens_per_seq)
                    boundary_var = T.alloc_var(T.int32, init=(seq_first + 1) * tokens_per_seq - row_start)

                with T.SimdVF(lanes=vector_length):
                    rows = T.bind(tile_rows_var)
                    T.clear(grad_ub)

                    for lane in T.Parallel(vector_length):
                        r = lane // topk_width
                        k = lane % topk_width
                        src_k = T.alloc_var(T.int32, init=T.Select(k < num_topk, k, 0))
                        for group in T.serial(T.ceildiv(rows, rows_per_vec)):
                            row = group * rows_per_vec + r
                            topk_lane = (row < rows) & (k < num_topk)

                            src_row = T.alloc_var(T.int32, init=T.Select(row < rows, row, 0))
                            raw_idx = idx_ub[src_row, 2 * src_k]
                            idx = T.bind(T.Select(topk_lane, raw_idx, -1))
                            valid = idx >= 0
                            expert = T.alloc_var(T.int32, init=T.Select(valid, idx, 0))
                            raw_score = scores_ub[src_row, expert]
                            raw_weight = weight_ub[src_row, src_k]
                            raw_grad = grad_weight_ub[src_row, src_k]
                            score = T.bind(T.Select(valid, raw_score, 0.0))
                            weight = T.Select(valid, raw_weight, 0.0)
                            grad_weight = T.bind(T.Select(valid, raw_grad, 0.0))

                            denom = T.alloc_var(T.float32, init=score)
                            dot = T.alloc_var(T.float32, init=weight * grad_weight)
                            for stride in tuple(1 << step for step in reversed(range(reduction_steps))):
                                denom = denom + T.shfl_xor(denom, stride, width=topk_width)
                                dot = dot + T.shfl_xor(dot, stride, width=topk_width)
                            # Use hardware division like ASC's ftz_true, not the 0-ULP T.fdiv.
                            delta = T.bind((routed_scaling_factor * grad_weight - dot) / (denom + 1e-20))

                            # Merge repeated experts in slot order. Only the last match writes.
                            # Keep K > 8 serial to stay within Bisheng's 6 KiB VF stack.
                            combined = T.alloc_var(T.float32, init=0.0)
                            last_lane = T.alloc_var(T.int32, init=-1)
                            for slot in (tuple(range(num_topk)) if num_topk <= 8 else range(num_topk)):
                                same = T.bind(idx == T.shfl_sync(idx, slot, width=topk_width))
                                slot_delta = T.bind(T.shfl_sync(delta, slot, width=topk_width))
                                combined = combined + T.Select(same, slot_delta, 0.0)
                                last_lane = T.Select(same, slot, last_lane)
                            unique = valid & (k == last_lane)
                            if not aux_exists:
                                combined = combined * sqrt_softplus_backward_pto(score)

                            # Give each suppressed lane a distinct sink to avoid write conflicts.
                            dst_row = T.alloc_var(T.int32, init=T.Select(unique, row, block_m))
                            dst_col = T.alloc_var(T.int32, init=T.Select(unique, idx, lane))
                            grad_ub[dst_row, dst_col] = combined

                    if aux_exists:
                        tps = T.bind(tokens_per_seq_var)
                        hrow = T.alloc_var(T.int32, init=0)
                        boundary = T.alloc_var(T.int32, init=T.bind(boundary_var))
                        for row in T.serial(T.min(block_m, rows)):
                            if row >= boundary:
                                hrow = hrow + 1
                                boundary = boundary + tps
                            score_sum_acc = T.alloc_reducer((1,), T.float32, op='sum')
                            aux_dot_acc = T.alloc_reducer((1,), T.float32, op='sum')
                            score_sum_val = T.alloc_local((1,), T.float32)
                            aux_dot_val = T.alloc_local((1,), T.float32)
                            T.reducer_init(score_sum_acc)
                            T.reducer_init(aux_dot_acc)
                            # Explicit 64-lane + num_vregs accumulation keeps aux=True ~1.3x faster than flat T.Parallel(num_aligned_experts).
                            for lane in T.Parallel(vector_length):
                                s_acc = T.alloc_var(T.float32, init=T.float32(0.0))
                                d_acc = T.alloc_var(T.float32, init=T.float32(0.0))
                                for j in T.serial(num_vregs):
                                    col = j * vector_length + lane
                                    score = scores_ub[row, col]
                                    aux_grad = aux_grad_ub[hrow, col]
                                    if not experts_aligned:
                                        valid = col < num_routed_experts
                                        score = T.Select(valid, score, T.float32(0.0))
                                        aux_grad = T.Select(valid, aux_grad, T.float32(0.0))
                                    s_acc = s_acc + score
                                    d_acc = d_acc + aux_grad * score
                                T.reducer_update(score_sum_acc[0], s_acc)
                                T.reducer_update(aux_dot_acc[0], d_acc)
                            T.finalize_reducer(score_sum_acc, score_sum_val)
                            T.finalize_reducer(aux_dot_acc, aux_dot_val)

                            for lane in T.Parallel(vector_length):
                                inv_score_sum = T.Select(mask_ub[row], T.float32(1.0) / score_sum_val[0], T.float32(0.0))
                                aux_bias = -(aux_dot_val[0] * inv_score_sum) * inv_score_sum
                                for j in T.serial(num_vregs):
                                    col = j * vector_length + lane
                                    score = scores_ub[row, col]
                                    aux_grad = aux_grad_ub[hrow, col]
                                    grad_score = grad_ub[row, col] + (aux_grad * inv_score_sum + aux_bias)
                                    grad_ub[row, col] = grad_score * sqrt_softplus_backward_pto(score)

                T.copy(grad_ub[:num_rows, :num_routed_experts], grad_logits[row_start : row_start + num_rows, :])

    return moe_topk_gate_backward_kernel_pto
