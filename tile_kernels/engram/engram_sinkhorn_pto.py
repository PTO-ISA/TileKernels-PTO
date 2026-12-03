# PTOAS --vmi-fastmath=true (the default) contracts FP32 multiply-add
# expressions to fused instructions, preserving the VMI accumulation rounding.
import tilelang
from tilelang.ascend import language as T


@tilelang.jit(target='pto')
def get_engram_sinkhorn_momentum_kernel_pto(
    grad_dtype: T.dtype,
    momentum_dtype: T.dtype,
    nesterov: bool,
    beta1: float,
    num_vec_cores: int,
):
    vec_size = 64
    row_size = 256
    rows_per_tile = 16
    num_stages = 4

    num_rows = T.dynamic('num_rows')
    num_chunks = row_size // vec_size
    grad_is_bf16 = grad_dtype == T.bfloat16
    momentum_is_bf16 = momentum_dtype == T.bfloat16

    @T.prim_func
    def engram_sinkhorn_momentum_kernel_pto(
        grad: T.Tensor[(num_rows, row_size), grad_dtype],
        momentum_buffer: T.Tensor[(num_rows, row_size), momentum_dtype],
        sinkhorn_input: T.Tensor[(num_rows, row_size), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            grad_ub = T.alloc_shared((rows_per_tile, row_size), grad_dtype)
            momentum_ub = T.alloc_shared((rows_per_tile, row_size), momentum_dtype)
            sinkhorn_ub = T.alloc_shared((rows_per_tile, row_size), T.float32)
            T.annotate_buffer_versions(
                {
                    grad_ub: num_stages,
                    momentum_ub: num_stages,
                    sinkhorn_ub: num_stages,
                }
            )

            for tile_id in T.Persistent(
                [T.ceildiv(num_rows, rows_per_tile)],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                row_start = tile_id * rows_per_tile
                T.copy(grad[row_start : row_start + rows_per_tile, :], grad_ub)
                T.copy(momentum_buffer[row_start : row_start + rows_per_tile, :], momentum_ub)

                with T.SimdVF(lanes=vec_size):
                    for row in T.serial(rows_per_tile):
                        for chunk in T.unroll(num_chunks, explicit=True):
                            for lane in T.Parallel(vec_size):
                                col = chunk * vec_size + lane
                                grad_f32 = T.cast(grad_ub[row, col], T.float32) if grad_is_bf16 else grad_ub[row, col]
                                old_momentum = T.cast(momentum_ub[row, col], T.float32) if momentum_is_bf16 else momentum_ub[row, col]
                                scaled_grad = grad_f32 * T.float32(1.0 - beta1)
                                momentum = T.float32(beta1) * old_momentum + scaled_grad
                                if momentum_is_bf16:
                                    momentum_ub[row, col] = T.cast(momentum, T.bfloat16, round='rn')
                                else:
                                    momentum_ub[row, col] = momentum

                                if nesterov:
                                    sinkhorn_ub[row, col] = momentum * T.float32(beta1) + scaled_grad
                                else:
                                    sinkhorn_ub[row, col] = momentum

                T.copy(momentum_ub, momentum_buffer[row_start : row_start + rows_per_tile, :])
                T.copy(sinkhorn_ub, sinkhorn_input[row_start : row_start + rows_per_tile, :])

    return engram_sinkhorn_momentum_kernel_pto


@tilelang.jit(target='pto')
def get_engram_sinkhorn_step_kernel_pto(
    head_dim: int,
    eps: float,
    num_vec_cores: int,
):
    vec_size = 64
    num_accs = 4
    assert head_dim % (vec_size * num_accs) == 0
    num_rows = T.dynamic('num_rows')
    num_chunks = head_dim // vec_size
    num_stages = 4
    batch_size = 256

    @T.prim_func
    def engram_sinkhorn_step_kernel_pto(
        matrix: T.Tensor[(num_rows, head_dim), T.float32],
        row_scale: T.Tensor[(num_rows,), T.float32],
        col_scale: T.Tensor[(head_dim,), T.float32],
        row_norm: T.Tensor[(num_rows,), T.float32],
        col_sumsq_partial: T.Tensor[(num_vec_cores, head_dim), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            col_scale_ub = T.alloc_shared((head_dim,), T.float32)
            col_sumsq_ub = T.alloc_shared((head_dim,), T.float32)
            matrix_ub = T.alloc_shared((head_dim,), T.float32)
            row_stats_batch_ub = T.alloc_shared((2, batch_size), T.float32)
            T.annotate_buffer_versions(
                {
                    matrix_ub: num_stages,
                    row_stats_batch_ub: num_stages,
                }
            )

            T.copy(col_scale, col_scale_ub)
            with T.SimdVF(lanes=vec_size):
                T.clear(col_sumsq_ub)


            num_batches = T.ceildiv(num_rows, batch_size)
            for batch_id in T.Persistent([num_batches], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                row_start = batch_id * batch_size
                batch_rows = T.min(batch_size, num_rows - row_start)
                T.copy(row_scale[row_start : row_start + batch_rows], row_stats_batch_ub[0, :batch_rows])
                for output_slot in T.serial(batch_rows):
                    row = row_start + output_slot
                    T.copy(matrix[row, :], matrix_ub)

                    with T.SimdVF(lanes=vec_size):
                        sumsq = T.alloc_reducer((1,), T.float32, op='sum')
                        sumsq_scalar = T.alloc_local((1,), T.float32)
                        T.reducer_init(sumsq)

                        for lane in T.Parallel(vec_size):
                            # Preserve the four fused accumulation chains and their merge order.
                            acc0 = T.alloc_var(T.float32, init=0.0)
                            acc1 = T.alloc_var(T.float32, init=0.0)
                            acc2 = T.alloc_var(T.float32, init=0.0)
                            acc3 = T.alloc_var(T.float32, init=0.0)
                            for chunk_group in T.serial(num_chunks // num_accs):
                                col = chunk_group * num_accs * vec_size + lane
                                scale = row_stats_batch_ub[0, output_slot]
                                value0 = (scale * matrix_ub[col]) * col_scale_ub[col]
                                acc0 = value0 * value0 + acc0
                                matrix_ub[col] = value0
                                value1 = (scale * matrix_ub[col + 1 * vec_size]) * col_scale_ub[col + 1 * vec_size]
                                acc1 = value1 * value1 + acc1
                                matrix_ub[col + 1 * vec_size] = value1
                                value2 = (scale * matrix_ub[col + 2 * vec_size]) * col_scale_ub[col + 2 * vec_size]
                                acc2 = value2 * value2 + acc2
                                matrix_ub[col + 2 * vec_size] = value2
                                value3 = (scale * matrix_ub[col + 3 * vec_size]) * col_scale_ub[col + 3 * vec_size]
                                acc3 = value3 * value3 + acc3
                                matrix_ub[col + 3 * vec_size] = value3
                            T.reducer_update(sumsq[0], (acc0 + acc2) + (acc1 + acc3))
                        T.finalize_reducer(sumsq, sumsq_scalar)

                        norm = T.bind(T.sqrt(sumsq_scalar[0]))
                        denom = T.bind(norm + T.float32(eps))

                        # T.fdiv produces a full vector even in Parallel(1). Finalize
                        # its only active lane for the scalar row_scale update.
                        inv_acc = T.alloc_reducer((1,), T.float32, op='sum')
                        inv = T.alloc_local((1,), T.float32)
                        T.reducer_init(inv_acc)
                        for lane in T.Parallel(1):
                            row_stats_batch_ub[1, output_slot + lane] = norm
                            T.reducer_update(inv_acc[0], T.fdiv(T.float32(1.0), denom, ulp=0, ftz=True))
                        T.finalize_reducer(inv_acc, inv)

                        # PTOAS shares the division. Use its vector result directly
                        # so the column loop need not wait for scalar finalization.
                        for lane in T.Parallel(vec_size):
                            inv_norm = T.fdiv(T.float32(1.0), denom, ulp=0, ftz=True)
                            for chunk in T.serial(num_chunks):
                                col = chunk * vec_size + lane
                                normalized = matrix_ub[col] * inv_norm
                                col_sumsq_ub[col] = normalized * normalized + col_sumsq_ub[col]

                        for lane in T.Parallel(1):
                            row_stats_batch_ub[0, output_slot + lane] = row_stats_batch_ub[0, output_slot + lane] * inv[0]

                T.copy(row_stats_batch_ub[1, :batch_rows], row_norm[row_start : row_start + batch_rows])
                T.copy(row_stats_batch_ub[0, :batch_rows], row_scale[row_start : row_start + batch_rows])

            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(col_sumsq_ub, col_sumsq_partial[core_id, :])

    return engram_sinkhorn_step_kernel_pto


@tilelang.jit(target='pto')
def get_engram_sinkhorn_step_reduce_kernel_pto(
    head_dim: int,
    num_partials: int,
    num_vec_cores: int,
):
    vec_size = 64
    num_accs = 4
    blk_d = vec_size * num_accs
    assert head_dim % blk_d == 0
    num_col_blocks = head_dim // blk_d
    reduce_cores = min(num_vec_cores, num_col_blocks)

    @T.prim_func
    def engram_sinkhorn_step_reduce_kernel_pto(
        col_sumsq_partial: T.Tensor[(num_partials, head_dim), T.float32],
        col_sumsq: T.Tensor[(head_dim,), T.float32],
    ):
        with T.Kernel(reduce_cores) as core_id:
            partial_ub = T.alloc_shared((num_partials, blk_d), T.float32)
            col_sumsq_ub = T.alloc_shared((blk_d,), T.float32)

            for col_block in T.Persistent([num_col_blocks], reduce_cores, core_id, group_size=1, num_stages=0):
                col_start = col_block * blk_d
                T.copy(col_sumsq_partial[:, col_start : col_start + blk_d], partial_ub)

                with T.SimdVF(lanes=vec_size):
                    for lane in T.Parallel(vec_size):
                        total0 = T.alloc_var(T.float32, init=0.0)
                        total1 = T.alloc_var(T.float32, init=0.0)
                        total2 = T.alloc_var(T.float32, init=0.0)
                        total3 = T.alloc_var(T.float32, init=0.0)
                        for partial_id in T.serial(num_partials):
                            total0 = total0 + partial_ub[partial_id, lane]
                            total1 = total1 + partial_ub[partial_id, lane + vec_size]
                            total2 = total2 + partial_ub[partial_id, lane + 2 * vec_size]
                            total3 = total3 + partial_ub[partial_id, lane + 3 * vec_size]
                        col_sumsq_ub[lane] = total0
                        col_sumsq_ub[lane + vec_size] = total1
                        col_sumsq_ub[lane + 2 * vec_size] = total2
                        col_sumsq_ub[lane + 3 * vec_size] = total3

                T.copy(col_sumsq_ub, col_sumsq[col_start : col_start + blk_d])

    return engram_sinkhorn_step_reduce_kernel_pto


@tilelang.jit(target='pto')
def get_engram_sinkhorn_finalize_kernel_pto(
    head_dim: int,
    eps: float,
    alpha: float,
    num_vec_cores: int,
):
    vec_size = 64
    num_accs = 4
    assert head_dim % (vec_size * num_accs) == 0
    num_rows = T.dynamic('num_rows')
    num_chunks = head_dim // vec_size
    num_stages = 4

    @T.prim_func
    def engram_sinkhorn_finalize_kernel_pto(
        matrix: T.Tensor[(num_rows, head_dim), T.float32],
        row_scale: T.Tensor[(num_rows,), T.float32],
        col_scale: T.Tensor[(head_dim,), T.float32],
        out: T.Tensor[(num_rows, head_dim), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            col_scale_ub = T.alloc_shared((head_dim,), T.float32)
            matrix_ub = T.alloc_shared((head_dim,), T.float32)
            out_ub = T.alloc_shared((head_dim,), T.float32)
            row_scale_ub = T.alloc_shared((8,), T.float32)
            T.annotate_buffer_versions(
                {
                    matrix_ub: num_stages,
                    out_ub: num_stages,
                    row_scale_ub: num_stages,
                }
            )

            T.copy(col_scale, col_scale_ub)
            for row in T.Persistent([num_rows], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                T.copy(matrix[row, :], matrix_ub)
                T.copy(row_scale[row : row + 1], row_scale_ub[:1])

                with T.SimdVF(lanes=vec_size):
                    sumsq = T.alloc_reducer((1,), T.float32, op='sum')
                    sumsq_scalar = T.alloc_local((1,), T.float32)
                    T.reducer_init(sumsq)

                    for lane in T.Parallel(vec_size):
                        # Preserve the four fused accumulation chains and their merge order.
                        acc0 = T.alloc_var(T.float32, init=0.0)
                        acc1 = T.alloc_var(T.float32, init=0.0)
                        acc2 = T.alloc_var(T.float32, init=0.0)
                        acc3 = T.alloc_var(T.float32, init=0.0)
                        for chunk_group in T.serial(num_chunks // num_accs):
                            col = chunk_group * num_accs * vec_size + lane
                            scale = row_scale_ub[0]
                            value0 = (scale * matrix_ub[col]) * col_scale_ub[col]
                            acc0 = value0 * value0 + acc0
                            out_ub[col] = value0
                            value1 = (scale * matrix_ub[col + 1 * vec_size]) * col_scale_ub[col + 1 * vec_size]
                            acc1 = value1 * value1 + acc1
                            out_ub[col + 1 * vec_size] = value1
                            value2 = (scale * matrix_ub[col + 2 * vec_size]) * col_scale_ub[col + 2 * vec_size]
                            acc2 = value2 * value2 + acc2
                            out_ub[col + 2 * vec_size] = value2
                            value3 = (scale * matrix_ub[col + 3 * vec_size]) * col_scale_ub[col + 3 * vec_size]
                            acc3 = value3 * value3 + acc3
                            out_ub[col + 3 * vec_size] = value3
                        T.reducer_update(sumsq[0], (acc0 + acc2) + (acc1 + acc3))
                    T.finalize_reducer(sumsq, sumsq_scalar)

                    for lane in T.Parallel(vec_size):
                        norm = T.sqrt(sumsq_scalar[0])
                        output_scale = T.fdiv(T.float32(alpha), norm + T.float32(eps), ulp=0, ftz=True)
                        for chunk in T.serial(num_chunks):
                            col = chunk * vec_size + lane
                            out_ub[col] = out_ub[col] * output_scale

                T.copy(out_ub, out[row, :])

    return engram_sinkhorn_finalize_kernel_pto
