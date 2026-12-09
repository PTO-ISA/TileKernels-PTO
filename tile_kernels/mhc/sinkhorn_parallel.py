import tilelang
from tilelang.ascend import language as T


@tilelang.jit(target='pto')
def mhc_sinkhorn_fwd_parallel(
    comb_res_mix,
    comb_res_mix_out,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """T.Parallel forward: register-resident token-parallel 4x4 Sinkhorn.

    Each SIMD lane processes one independent token's 4x4 matrix held in 16
    per-lane private vector registers (`T.alloc_var`).  All `repeat` rounds
    of row/column normalization execute entirely in vector registers with zero
    UB round-trips, zero explicit transposes, and no intermediate UB scratch
    buffers.  Using reciprocals (`1 / sum`) turns 4 dependent divisions per
    row/col into 1 division + 4 multiplications.
    """
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    comb_res_mix: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    comb_res_mix_out: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    num_stages = 4
    tb = token_block_size
    mhc2 = 16

    with T.Kernel(num_vec_cores) as core_id:
        comb_in_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        comb_out_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        T.annotate_buffer_versions(
            {comb_in_ub: num_stages, comb_out_ub: num_stages}
        )
        in_flat = T.Tensor((tb * mhc2,), T.float32, data=comb_in_ub.data, scope='shared.dyn')
        out_flat = T.Tensor((tb * mhc2,), T.float32, data=comb_out_ub.data, scope='shared.dyn')

        for pid_x in T.Persistent(
            [T.ceildiv(num_tokens, token_block_size)],
            num_vec_cores,
            core_id,
            num_stages=num_stages,
        ):
            token_offset = pid_x * token_block_size
            T.copy(comb_res_mix[token_offset, 0, 0], comb_in_ub)

            with T.SimdVF(lanes=64):
                for t in T.Parallel(tb):
                    eps_f = T.float32(eps)
                    one_f = T.float32(1.0)

                    # Load 4x4 matrix for token `t` into 16 per-lane vector registers.
                    x00 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 0])
                    x01 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 1])
                    x02 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 2])
                    x03 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 3])
                    x10 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 4])
                    x11 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 5])
                    x12 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 6])
                    x13 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 7])
                    x20 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 8])
                    x21 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 9])
                    x22 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 10])
                    x23 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 11])
                    x30 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 12])
                    x31 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 13])
                    x32 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 14])
                    x33 = T.alloc_var(T.float32, init=in_flat[t * mhc2 + 15])

                    # Step 1: Row softmax + eps
                    m0 = T.max(T.max(x00, x01), T.max(x02, x03))
                    m1 = T.max(T.max(x10, x11), T.max(x12, x13))
                    m2 = T.max(T.max(x20, x21), T.max(x22, x23))
                    m3 = T.max(T.max(x30, x31), T.max(x32, x33))

                    x00 = T.exp(x00 - m0)
                    x01 = T.exp(x01 - m0)
                    x02 = T.exp(x02 - m0)
                    x03 = T.exp(x03 - m0)
                    x10 = T.exp(x10 - m1)
                    x11 = T.exp(x11 - m1)
                    x12 = T.exp(x12 - m1)
                    x13 = T.exp(x13 - m1)
                    x20 = T.exp(x20 - m2)
                    x21 = T.exp(x21 - m2)
                    x22 = T.exp(x22 - m2)
                    x23 = T.exp(x23 - m2)
                    x30 = T.exp(x30 - m3)
                    x31 = T.exp(x31 - m3)
                    x32 = T.exp(x32 - m3)
                    x33 = T.exp(x33 - m3)

                    is0 = one_f / ((x00 + x01) + (x02 + x03))
                    is1 = one_f / ((x10 + x11) + (x12 + x13))
                    is2 = one_f / ((x20 + x21) + (x22 + x23))
                    is3 = one_f / ((x30 + x31) + (x32 + x33))

                    x00 = x00 * is0 + eps_f
                    x01 = x01 * is0 + eps_f
                    x02 = x02 * is0 + eps_f
                    x03 = x03 * is0 + eps_f
                    x10 = x10 * is1 + eps_f
                    x11 = x11 * is1 + eps_f
                    x12 = x12 * is1 + eps_f
                    x13 = x13 * is1 + eps_f
                    x20 = x20 * is2 + eps_f
                    x21 = x21 * is2 + eps_f
                    x22 = x22 * is2 + eps_f
                    x23 = x23 * is2 + eps_f
                    x30 = x30 * is3 + eps_f
                    x31 = x31 * is3 + eps_f
                    x32 = x32 * is3 + eps_f
                    x33 = x33 * is3 + eps_f

                    # Step 2: First column normalize
                    ic0 = one_f / ((x00 + x10) + (x20 + x30) + eps_f)
                    ic1 = one_f / ((x01 + x11) + (x21 + x31) + eps_f)
                    ic2 = one_f / ((x02 + x12) + (x22 + x32) + eps_f)
                    ic3 = one_f / ((x03 + x13) + (x23 + x33) + eps_f)

                    x00 = x00 * ic0
                    x10 = x10 * ic0
                    x20 = x20 * ic0
                    x30 = x30 * ic0
                    x01 = x01 * ic1
                    x11 = x11 * ic1
                    x21 = x21 * ic1
                    x31 = x31 * ic1
                    x02 = x02 * ic2
                    x12 = x12 * ic2
                    x22 = x22 * ic2
                    x32 = x32 * ic2
                    x03 = x03 * ic3
                    x13 = x13 * ic3
                    x23 = x23 * ic3
                    x33 = x33 * ic3

                    # Step 3: repeat - 1 row + col normalize rounds
                    for _step in T.serial(repeat - 1):
                        ir0 = one_f / ((x00 + x01) + (x02 + x03) + eps_f)
                        ir1 = one_f / ((x10 + x11) + (x12 + x13) + eps_f)
                        ir2 = one_f / ((x20 + x21) + (x22 + x23) + eps_f)
                        ir3 = one_f / ((x30 + x31) + (x32 + x33) + eps_f)

                        x00 = x00 * ir0
                        x01 = x01 * ir0
                        x02 = x02 * ir0
                        x03 = x03 * ir0
                        x10 = x10 * ir1
                        x11 = x11 * ir1
                        x12 = x12 * ir1
                        x13 = x13 * ir1
                        x20 = x20 * ir2
                        x21 = x21 * ir2
                        x22 = x22 * ir2
                        x23 = x23 * ir2
                        x30 = x30 * ir3
                        x31 = x31 * ir3
                        x32 = x32 * ir3
                        x33 = x33 * ir3

                        ic0 = one_f / ((x00 + x10) + (x20 + x30) + eps_f)
                        ic1 = one_f / ((x01 + x11) + (x21 + x31) + eps_f)
                        ic2 = one_f / ((x02 + x12) + (x22 + x32) + eps_f)
                        ic3 = one_f / ((x03 + x13) + (x23 + x33) + eps_f)

                        x00 = x00 * ic0
                        x10 = x10 * ic0
                        x20 = x20 * ic0
                        x30 = x30 * ic0
                        x01 = x01 * ic1
                        x11 = x11 * ic1
                        x21 = x21 * ic1
                        x31 = x31 * ic1
                        x02 = x02 * ic2
                        x12 = x12 * ic2
                        x22 = x22 * ic2
                        x32 = x32 * ic2
                        x03 = x03 * ic3
                        x13 = x13 * ic3
                        x23 = x23 * ic3
                        x33 = x33 * ic3

                    # Write final 4x4 matrix back to UB.
                    out_flat[t * mhc2 + 0] = x00
                    out_flat[t * mhc2 + 1] = x01
                    out_flat[t * mhc2 + 2] = x02
                    out_flat[t * mhc2 + 3] = x03
                    out_flat[t * mhc2 + 4] = x10
                    out_flat[t * mhc2 + 5] = x11
                    out_flat[t * mhc2 + 6] = x12
                    out_flat[t * mhc2 + 7] = x13
                    out_flat[t * mhc2 + 8] = x20
                    out_flat[t * mhc2 + 9] = x21
                    out_flat[t * mhc2 + 10] = x22
                    out_flat[t * mhc2 + 11] = x23
                    out_flat[t * mhc2 + 12] = x30
                    out_flat[t * mhc2 + 13] = x31
                    out_flat[t * mhc2 + 14] = x32
                    out_flat[t * mhc2 + 15] = x33

            T.copy(comb_out_ub, comb_res_mix_out[token_offset, 0, 0])


@tilelang.jit(target='pto')
def mhc_sinkhorn_bwd_parallel(
    grad_output,
    x,
    grad_input,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """T.Parallel backward: register-resident token-parallel 4x4 Sinkhorn bwd.

    Each SIMD lane processes one token's 4x4 matrix in 16 private vector
    registers (`x00..x33`, reused for `g00..g33` in Phase 2).  Intermediate
    states `xs_ub` and reciprocal sums `inv_sums_ub` are stored in SoA layout
    `(2*repeat, 16/4, tb_aligned)` padded to a multiple of 8 fp32 (32 bytes)
    so every intermediate load/store is a contiguous, 32-byte aligned
    `vload`/`vstore` with zero transposes.
    """
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    grad_output: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    x: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    grad_input: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    num_stages = 3
    tb = token_block_size
    tb_aligned = ((tb + 7) // 8) * 8  # 32-byte alignment for fp32 masked vstore
    mhc2 = 16

    with T.Kernel(num_vec_cores) as core_id:
        grad_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        x_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        out_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        xs_ub = T.alloc_shared((repeat * 2, 16, tb_aligned), T.float32)
        inv_sums_ub = T.alloc_shared((repeat * 2, 4, tb_aligned), T.float32)
        T.annotate_buffer_versions(
            {
                grad_ub: num_stages,
                x_ub: num_stages,
                out_ub: num_stages,
                xs_ub: 1,
                inv_sums_ub: 1,
            }
        )
        x_flat = T.Tensor((tb * mhc2,), T.float32, data=x_ub.data, scope='shared.dyn')
        g_flat = T.Tensor((tb * mhc2,), T.float32, data=grad_ub.data, scope='shared.dyn')
        out_flat = T.Tensor((tb * mhc2,), T.float32, data=out_ub.data, scope='shared.dyn')

        for pid_x in T.Persistent(
            [T.ceildiv(num_tokens, token_block_size)],
            num_vec_cores,
            core_id,
            num_stages=num_stages,
        ):
            token_offset = pid_x * token_block_size
            T.copy(grad_output[token_offset, 0, 0], grad_ub)
            T.copy(x[token_offset, 0, 0], x_ub)

            with T.SimdVF(lanes=64):
                for t in T.Parallel(tb):
                    eps_f = T.float32(eps)
                    one_f = T.float32(1.0)

                    # ================= Phase 1: forward recompute =================
                    x00 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 0])
                    x01 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 1])
                    x02 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 2])
                    x03 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 3])
                    x10 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 4])
                    x11 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 5])
                    x12 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 6])
                    x13 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 7])
                    x20 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 8])
                    x21 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 9])
                    x22 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 10])
                    x23 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 11])
                    x30 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 12])
                    x31 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 13])
                    x32 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 14])
                    x33 = T.alloc_var(T.float32, init=x_flat[t * mhc2 + 15])

                    # Row softmax
                    m0 = T.max(T.max(x00, x01), T.max(x02, x03))
                    m1 = T.max(T.max(x10, x11), T.max(x12, x13))
                    m2 = T.max(T.max(x20, x21), T.max(x22, x23))
                    m3 = T.max(T.max(x30, x31), T.max(x32, x33))

                    x00 = T.exp(x00 - m0)
                    x01 = T.exp(x01 - m0)
                    x02 = T.exp(x02 - m0)
                    x03 = T.exp(x03 - m0)
                    x10 = T.exp(x10 - m1)
                    x11 = T.exp(x11 - m1)
                    x12 = T.exp(x12 - m1)
                    x13 = T.exp(x13 - m1)
                    x20 = T.exp(x20 - m2)
                    x21 = T.exp(x21 - m2)
                    x22 = T.exp(x22 - m2)
                    x23 = T.exp(x23 - m2)
                    x30 = T.exp(x30 - m3)
                    x31 = T.exp(x31 - m3)
                    x32 = T.exp(x32 - m3)
                    x33 = T.exp(x33 - m3)

                    is0 = one_f / ((x00 + x01) + (x02 + x03))
                    is1 = one_f / ((x10 + x11) + (x12 + x13))
                    is2 = one_f / ((x20 + x21) + (x22 + x23))
                    is3 = one_f / ((x30 + x31) + (x32 + x33))

                    x00 = x00 * is0
                    x01 = x01 * is0
                    x02 = x02 * is0
                    x03 = x03 * is0
                    x10 = x10 * is1
                    x11 = x11 * is1
                    x12 = x12 * is1
                    x13 = x13 * is1
                    x20 = x20 * is2
                    x21 = x21 * is2
                    x22 = x22 * is2
                    x23 = x23 * is2
                    x30 = x30 * is3
                    x31 = x31 * is3
                    x32 = x32 * is3
                    x33 = x33 * is3

                    # Save xs[0] = softmax(x) (without eps)
                    xs_ub[0, 0, t] = x00
                    xs_ub[0, 1, t] = x01
                    xs_ub[0, 2, t] = x02
                    xs_ub[0, 3, t] = x03
                    xs_ub[0, 4, t] = x10
                    xs_ub[0, 5, t] = x11
                    xs_ub[0, 6, t] = x12
                    xs_ub[0, 7, t] = x13
                    xs_ub[0, 8, t] = x20
                    xs_ub[0, 9, t] = x21
                    xs_ub[0, 10, t] = x22
                    xs_ub[0, 11, t] = x23
                    xs_ub[0, 12, t] = x30
                    xs_ub[0, 13, t] = x31
                    xs_ub[0, 14, t] = x32
                    xs_ub[0, 15, t] = x33

                    x00 = x00 + eps_f
                    x01 = x01 + eps_f
                    x02 = x02 + eps_f
                    x03 = x03 + eps_f
                    x10 = x10 + eps_f
                    x11 = x11 + eps_f
                    x12 = x12 + eps_f
                    x13 = x13 + eps_f
                    x20 = x20 + eps_f
                    x21 = x21 + eps_f
                    x22 = x22 + eps_f
                    x23 = x23 + eps_f
                    x30 = x30 + eps_f
                    x31 = x31 + eps_f
                    x32 = x32 + eps_f
                    x33 = x33 + eps_f

                    # Save xs[1] = softmax(x) + eps
                    xs_ub[1, 0, t] = x00
                    xs_ub[1, 1, t] = x01
                    xs_ub[1, 2, t] = x02
                    xs_ub[1, 3, t] = x03
                    xs_ub[1, 4, t] = x10
                    xs_ub[1, 5, t] = x11
                    xs_ub[1, 6, t] = x12
                    xs_ub[1, 7, t] = x13
                    xs_ub[1, 8, t] = x20
                    xs_ub[1, 9, t] = x21
                    xs_ub[1, 10, t] = x22
                    xs_ub[1, 11, t] = x23
                    xs_ub[1, 12, t] = x30
                    xs_ub[1, 13, t] = x31
                    xs_ub[1, 14, t] = x32
                    xs_ub[1, 15, t] = x33

                    # First column normalize
                    ic0 = one_f / ((x00 + x10) + (x20 + x30) + eps_f)
                    ic1 = one_f / ((x01 + x11) + (x21 + x31) + eps_f)
                    ic2 = one_f / ((x02 + x12) + (x22 + x32) + eps_f)
                    ic3 = one_f / ((x03 + x13) + (x23 + x33) + eps_f)
                    inv_sums_ub[1, 0, t] = ic0
                    inv_sums_ub[1, 1, t] = ic1
                    inv_sums_ub[1, 2, t] = ic2
                    inv_sums_ub[1, 3, t] = ic3

                    x00 = x00 * ic0
                    x10 = x10 * ic0
                    x20 = x20 * ic0
                    x30 = x30 * ic0
                    x01 = x01 * ic1
                    x11 = x11 * ic1
                    x21 = x21 * ic1
                    x31 = x31 * ic1
                    x02 = x02 * ic2
                    x12 = x12 * ic2
                    x22 = x22 * ic2
                    x32 = x32 * ic2
                    x03 = x03 * ic3
                    x13 = x13 * ic3
                    x23 = x23 * ic3
                    x33 = x33 * ic3

                    # repeat - 1 rounds
                    for step in T.serial(repeat - 1):
                        s_row = (step + 1) * 2
                        s_col = (step + 1) * 2 + 1

                        xs_ub[s_row, 0, t] = x00
                        xs_ub[s_row, 1, t] = x01
                        xs_ub[s_row, 2, t] = x02
                        xs_ub[s_row, 3, t] = x03
                        xs_ub[s_row, 4, t] = x10
                        xs_ub[s_row, 5, t] = x11
                        xs_ub[s_row, 6, t] = x12
                        xs_ub[s_row, 7, t] = x13
                        xs_ub[s_row, 8, t] = x20
                        xs_ub[s_row, 9, t] = x21
                        xs_ub[s_row, 10, t] = x22
                        xs_ub[s_row, 11, t] = x23
                        xs_ub[s_row, 12, t] = x30
                        xs_ub[s_row, 13, t] = x31
                        xs_ub[s_row, 14, t] = x32
                        xs_ub[s_row, 15, t] = x33

                        ir0 = one_f / ((x00 + x01) + (x02 + x03) + eps_f)
                        ir1 = one_f / ((x10 + x11) + (x12 + x13) + eps_f)
                        ir2 = one_f / ((x20 + x21) + (x22 + x23) + eps_f)
                        ir3 = one_f / ((x30 + x31) + (x32 + x33) + eps_f)
                        inv_sums_ub[s_row, 0, t] = ir0
                        inv_sums_ub[s_row, 1, t] = ir1
                        inv_sums_ub[s_row, 2, t] = ir2
                        inv_sums_ub[s_row, 3, t] = ir3

                        x00 = x00 * ir0
                        x01 = x01 * ir0
                        x02 = x02 * ir0
                        x03 = x03 * ir0
                        x10 = x10 * ir1
                        x11 = x11 * ir1
                        x12 = x12 * ir1
                        x13 = x13 * ir1
                        x20 = x20 * ir2
                        x21 = x21 * ir2
                        x22 = x22 * ir2
                        x23 = x23 * ir2
                        x30 = x30 * ir3
                        x31 = x31 * ir3
                        x32 = x32 * ir3
                        x33 = x33 * ir3

                        xs_ub[s_col, 0, t] = x00
                        xs_ub[s_col, 1, t] = x01
                        xs_ub[s_col, 2, t] = x02
                        xs_ub[s_col, 3, t] = x03
                        xs_ub[s_col, 4, t] = x10
                        xs_ub[s_col, 5, t] = x11
                        xs_ub[s_col, 6, t] = x12
                        xs_ub[s_col, 7, t] = x13
                        xs_ub[s_col, 8, t] = x20
                        xs_ub[s_col, 9, t] = x21
                        xs_ub[s_col, 10, t] = x22
                        xs_ub[s_col, 11, t] = x23
                        xs_ub[s_col, 12, t] = x30
                        xs_ub[s_col, 13, t] = x31
                        xs_ub[s_col, 14, t] = x32
                        xs_ub[s_col, 15, t] = x33

                        ic0 = one_f / ((x00 + x10) + (x20 + x30) + eps_f)
                        ic1 = one_f / ((x01 + x11) + (x21 + x31) + eps_f)
                        ic2 = one_f / ((x02 + x12) + (x22 + x32) + eps_f)
                        ic3 = one_f / ((x03 + x13) + (x23 + x33) + eps_f)
                        inv_sums_ub[s_col, 0, t] = ic0
                        inv_sums_ub[s_col, 1, t] = ic1
                        inv_sums_ub[s_col, 2, t] = ic2
                        inv_sums_ub[s_col, 3, t] = ic3

                        x00 = x00 * ic0
                        x10 = x10 * ic0
                        x20 = x20 * ic0
                        x30 = x30 * ic0
                        x01 = x01 * ic1
                        x11 = x11 * ic1
                        x21 = x21 * ic1
                        x31 = x31 * ic1
                        x02 = x02 * ic2
                        x12 = x12 * ic2
                        x22 = x22 * ic2
                        x32 = x32 * ic2
                        x03 = x03 * ic3
                        x13 = x13 * ic3
                        x23 = x23 * ic3
                        x33 = x33 * ic3

                    # ================= Phase 2: reverse sweep =================
                    # Reuse x00..x33 to hold the running gradient g00..g33.
                    x00 = g_flat[t * mhc2 + 0]
                    x01 = g_flat[t * mhc2 + 1]
                    x02 = g_flat[t * mhc2 + 2]
                    x03 = g_flat[t * mhc2 + 3]
                    x10 = g_flat[t * mhc2 + 4]
                    x11 = g_flat[t * mhc2 + 5]
                    x12 = g_flat[t * mhc2 + 6]
                    x13 = g_flat[t * mhc2 + 7]
                    x20 = g_flat[t * mhc2 + 8]
                    x21 = g_flat[t * mhc2 + 9]
                    x22 = g_flat[t * mhc2 + 10]
                    x23 = g_flat[t * mhc2 + 11]
                    x30 = g_flat[t * mhc2 + 12]
                    x31 = g_flat[t * mhc2 + 13]
                    x32 = g_flat[t * mhc2 + 14]
                    x33 = g_flat[t * mhc2 + 15]

                    for pair in T.serial(repeat - 1):
                        # Column-normalize backward
                        s_c = 2 * repeat - 1 - 2 * pair
                        id0 = inv_sums_ub[s_c, 0, t]
                        id1 = inv_sums_ub[s_c, 1, t]
                        id2 = inv_sums_ub[s_c, 2, t]
                        id3 = inv_sums_ub[s_c, 3, t]
                        rc0 = ((x00 * xs_ub[s_c, 0, t] + x10 * xs_ub[s_c, 4, t]) + (x20 * xs_ub[s_c, 8, t] + x30 * xs_ub[s_c, 12, t])) * id0
                        rc1 = ((x01 * xs_ub[s_c, 1, t] + x11 * xs_ub[s_c, 5, t]) + (x21 * xs_ub[s_c, 9, t] + x31 * xs_ub[s_c, 13, t])) * id1
                        rc2 = ((x02 * xs_ub[s_c, 2, t] + x12 * xs_ub[s_c, 6, t]) + (x22 * xs_ub[s_c, 10, t] + x32 * xs_ub[s_c, 14, t])) * id2
                        rc3 = ((x03 * xs_ub[s_c, 3, t] + x13 * xs_ub[s_c, 7, t]) + (x23 * xs_ub[s_c, 11, t] + x33 * xs_ub[s_c, 15, t])) * id3
                        x00 = (x00 - rc0) * id0
                        x10 = (x10 - rc0) * id0
                        x20 = (x20 - rc0) * id0
                        x30 = (x30 - rc0) * id0
                        x01 = (x01 - rc1) * id1
                        x11 = (x11 - rc1) * id1
                        x21 = (x21 - rc1) * id1
                        x31 = (x31 - rc1) * id1
                        x02 = (x02 - rc2) * id2
                        x12 = (x12 - rc2) * id2
                        x22 = (x22 - rc2) * id2
                        x32 = (x32 - rc2) * id2
                        x03 = (x03 - rc3) * id3
                        x13 = (x13 - rc3) * id3
                        x23 = (x23 - rc3) * id3
                        x33 = (x33 - rc3) * id3

                        # Row-normalize backward
                        s_r = 2 * repeat - 2 - 2 * pair
                        id0 = inv_sums_ub[s_r, 0, t]
                        id1 = inv_sums_ub[s_r, 1, t]
                        id2 = inv_sums_ub[s_r, 2, t]
                        id3 = inv_sums_ub[s_r, 3, t]
                        rr0 = ((x00 * xs_ub[s_r, 0, t] + x01 * xs_ub[s_r, 1, t]) + (x02 * xs_ub[s_r, 2, t] + x03 * xs_ub[s_r, 3, t])) * id0
                        rr1 = ((x10 * xs_ub[s_r, 4, t] + x11 * xs_ub[s_r, 5, t]) + (x12 * xs_ub[s_r, 6, t] + x13 * xs_ub[s_r, 7, t])) * id1
                        rr2 = ((x20 * xs_ub[s_r, 8, t] + x21 * xs_ub[s_r, 9, t]) + (x22 * xs_ub[s_r, 10, t] + x23 * xs_ub[s_r, 11, t])) * id2
                        rr3 = ((x30 * xs_ub[s_r, 12, t] + x31 * xs_ub[s_r, 13, t]) + (x32 * xs_ub[s_r, 14, t] + x33 * xs_ub[s_r, 15, t])) * id3
                        x00 = (x00 - rr0) * id0
                        x01 = (x01 - rr0) * id0
                        x02 = (x02 - rr0) * id0
                        x03 = (x03 - rr0) * id0
                        x10 = (x10 - rr1) * id1
                        x11 = (x11 - rr1) * id1
                        x12 = (x12 - rr1) * id1
                        x13 = (x13 - rr1) * id1
                        x20 = (x20 - rr2) * id2
                        x21 = (x21 - rr2) * id2
                        x22 = (x22 - rr2) * id2
                        x23 = (x23 - rr2) * id2
                        x30 = (x30 - rr3) * id3
                        x31 = (x31 - rr3) * id3
                        x32 = (x32 - rr3) * id3
                        x33 = (x33 - rr3) * id3

                    # Final column-normalize backward (s_c = 1)
                    id0 = inv_sums_ub[1, 0, t]
                    id1 = inv_sums_ub[1, 1, t]
                    id2 = inv_sums_ub[1, 2, t]
                    id3 = inv_sums_ub[1, 3, t]
                    rc0 = ((x00 * xs_ub[1, 0, t] + x10 * xs_ub[1, 4, t]) + (x20 * xs_ub[1, 8, t] + x30 * xs_ub[1, 12, t])) * id0
                    rc1 = ((x01 * xs_ub[1, 1, t] + x11 * xs_ub[1, 5, t]) + (x21 * xs_ub[1, 9, t] + x31 * xs_ub[1, 13, t])) * id1
                    rc2 = ((x02 * xs_ub[1, 2, t] + x12 * xs_ub[1, 6, t]) + (x22 * xs_ub[1, 10, t] + x32 * xs_ub[1, 14, t])) * id2
                    rc3 = ((x03 * xs_ub[1, 3, t] + x13 * xs_ub[1, 7, t]) + (x23 * xs_ub[1, 11, t] + x33 * xs_ub[1, 15, t])) * id3
                    x00 = (x00 - rc0) * id0
                    x10 = (x10 - rc0) * id0
                    x20 = (x20 - rc0) * id0
                    x30 = (x30 - rc0) * id0
                    x01 = (x01 - rc1) * id1
                    x11 = (x11 - rc1) * id1
                    x21 = (x21 - rc1) * id1
                    x31 = (x31 - rc1) * id1
                    x02 = (x02 - rc2) * id2
                    x12 = (x12 - rc2) * id2
                    x22 = (x22 - rc2) * id2
                    x32 = (x32 - rc2) * id2
                    x03 = (x03 - rc3) * id3
                    x13 = (x13 - rc3) * id3
                    x23 = (x23 - rc3) * id3
                    x33 = (x33 - rc3) * id3

                    # Softmax backward: g = (g - rowsum(g * xs[0])) * xs[0]
                    s00 = xs_ub[0, 0, t]
                    s01 = xs_ub[0, 1, t]
                    s02 = xs_ub[0, 2, t]
                    s03 = xs_ub[0, 3, t]
                    rr0 = (x00 * s00 + x01 * s01) + (x02 * s02 + x03 * s03)
                    out_flat[t * mhc2 + 0] = (x00 - rr0) * s00
                    out_flat[t * mhc2 + 1] = (x01 - rr0) * s01
                    out_flat[t * mhc2 + 2] = (x02 - rr0) * s02
                    out_flat[t * mhc2 + 3] = (x03 - rr0) * s03

                    s10 = xs_ub[0, 4, t]
                    s11 = xs_ub[0, 5, t]
                    s12 = xs_ub[0, 6, t]
                    s13 = xs_ub[0, 7, t]
                    rr1 = (x10 * s10 + x11 * s11) + (x12 * s12 + x13 * s13)
                    out_flat[t * mhc2 + 4] = (x10 - rr1) * s10
                    out_flat[t * mhc2 + 5] = (x11 - rr1) * s11
                    out_flat[t * mhc2 + 6] = (x12 - rr1) * s12
                    out_flat[t * mhc2 + 7] = (x13 - rr1) * s13

                    s20 = xs_ub[0, 8, t]
                    s21 = xs_ub[0, 9, t]
                    s22 = xs_ub[0, 10, t]
                    s23 = xs_ub[0, 11, t]
                    rr2 = (x20 * s20 + x21 * s21) + (x22 * s22 + x23 * s23)
                    out_flat[t * mhc2 + 8] = (x20 - rr2) * s20
                    out_flat[t * mhc2 + 9] = (x21 - rr2) * s21
                    out_flat[t * mhc2 + 10] = (x22 - rr2) * s22
                    out_flat[t * mhc2 + 11] = (x23 - rr2) * s23

                    s30 = xs_ub[0, 12, t]
                    s31 = xs_ub[0, 13, t]
                    s32 = xs_ub[0, 14, t]
                    s33 = xs_ub[0, 15, t]
                    rr3 = (x30 * s30 + x31 * s31) + (x32 * s32 + x33 * s33)
                    out_flat[t * mhc2 + 12] = (x30 - rr3) * s30
                    out_flat[t * mhc2 + 13] = (x31 - rr3) * s31
                    out_flat[t * mhc2 + 14] = (x32 - rr3) * s32
                    out_flat[t * mhc2 + 15] = (x33 - rr3) * s33

            T.copy(out_ub, grad_input[token_offset, 0, 0])
