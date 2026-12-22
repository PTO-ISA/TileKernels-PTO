import tilelang
from tilelang.ascend import language as T


_VEC = 64


def _rounded(x):
    # Preserve the ASC product rounding before the bias add for finite inputs.
    return T.max(x, -T.infinity('float32'))


def _inv_rms(sq, inv_size, eps):
    return T.fdiv(T.float32(1), T.sqrt(_rounded(sq * inv_size) + T.float32(eps)))


def _sigmoid(x):
    return T.fdiv(T.float32(1), T.exp(T.float32(0) - x) + T.float32(1))


def _sum4(x, stride):
    pair = x + T.shfl_xor(x, stride, width=16)
    return pair + T.shfl_xor(pair, stride * 2, width=16)


def _softmax(x, eps):
    pair = T.max(x, T.shfl_xor(x, 1, width=16))
    largest = T.max(pair, T.shfl_xor(pair, 2, width=16))
    y = T.exp(x - largest)
    return T.fdiv(y, _sum4(y, 1)) + eps


def _normalize(x, stride, eps):
    return T.fdiv(x, _sum4(x, stride) + eps)


@tilelang.jit(target='pto')
def mhc_pre_big_fuse_fwd_pto(
    gemm_out_mul,
    gemm_out_sqrsum,
    mhc_scale,
    mhc_base,
    residual,
    post_mix,
    comb_mix,
    layer_input,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    h_blk: int,
    n_splits: int,
    token_block: int,
    num_stages: int,
    num_vec_cores: int,
):
    """Process 16 tokens in one block, with four 4x4 matrices per vector."""
    num_tokens = T.dynamic('num_tokens')
    hidden = T.const('hidden')
    mhc = 4
    mhc2 = mhc * mhc
    mhc3 = mhc * 2 + mhc2
    assert mhc3 == 24
    assert n_splits == 1, 'Ascend pre_big_fuse expects the GEMM to reduce split-K internally (n_splits=1)'
    assert h_blk % _VEC == 0 and hidden % h_blk == 0

    gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc3), T.float32]
    gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[(mhc3,), T.float32]
    residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16]
    post_mix: T.Tensor[(num_tokens, mhc), T.float32]
    comb_mix: T.Tensor[(num_tokens, mhc2), T.float32]
    layer_input: T.Tensor[(num_tokens, hidden), T.bfloat16]

    # Double-buffer the small mix tensors independently of the residual pipeline.
    mix_stages = 2
    tb = token_block
    assert tb == 16 and sinkhorn_repeat >= 1
    num_hidden_tiles = hidden // h_blk
    # Same compile-time fp32 constant as the reference reduce kernel.
    inv_rms_group_size = T.float32(1.0 / (mhc * hidden))

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((3, 8), T.float32)
        base_ub = T.alloc_shared((mhc3, 8), T.float32)
        mul_flat_ub = T.alloc_shared((tb * mhc3,), T.float32)
        sq_ub = T.alloc_shared((tb,), T.float32)
        rms_ub = T.alloc_shared((tb * mhc,), T.float32)
        pre_ub = T.alloc_shared((tb, mhc), T.float32)
        post_ub = T.alloc_shared((tb, mhc), T.float32)
        comb_out_ub = T.alloc_shared((tb, mhc2), T.float32)
        x_ub = T.alloc_shared((tb, mhc, h_blk), T.bfloat16)
        layer_input_ub = T.alloc_shared((tb, h_blk), T.bfloat16)
        T.annotate_buffer_versions(
            {
                mul_flat_ub: (mix_stages, 'iteration'),
                sq_ub: (mix_stages, 'iteration'),
                rms_ub: (mix_stages, 'iteration'),
                pre_ub: (mix_stages, 'iteration'),
                post_ub: (mix_stages, 'iteration'),
                comb_out_ub: (mix_stages, 'iteration'),
                x_ub: num_stages,
                layer_input_ub: num_stages,
            }
        )

        pre_flat = T.Tensor((64,), T.float32, data=pre_ub.data, scope='shared.dyn')
        post_flat = T.Tensor((64,), T.float32, data=post_ub.data, scope='shared.dyn')
        comb_flat = T.Tensor((256,), T.float32, data=comb_out_ub.data, scope='shared.dyn')
        with T.SimtVF(threads=32):
            for i in T.Parallel(3):
                scale_ub[i, 0] = mhc_scale[i]
            for i in T.Parallel(mhc3):
                base_ub[i, 0] = mhc_base[i]

        for pid in T.Persistent(
            [T.ceildiv(num_tokens, tb)],
            num_vec_cores,
            core_id,
            group_size=1,
            num_stages=mix_stages,
        ):
            token_base = pid * tb
            T.copy(gemm_out_mul[0:1, token_base : token_base + tb, 0:mhc3], T.view(mul_flat_ub, (tb, mhc3)))
            T.copy(gemm_out_sqrsum[0:1, token_base : token_base + tb], sq_ub)

            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    # Pre and post use four lanes per token.
                    token = i >> 2
                    col = i & 3
                    rms = _inv_rms(sq_ub[token], inv_rms_group_size, rms_eps)
                    rms_ub[i] = rms
                    pre = _rounded((mul_flat_ub[token * 24 + col] * rms) * scale_ub[0, 0]) + base_ub[col, 0]
                    post = _rounded((mul_flat_ub[token * 24 + col + 4] * rms) * scale_ub[1, 0]) + base_ub[col + 4, 0]
                    pre_flat[i] = _sigmoid(pre) + T.float32(mhc_pre_eps)
                    post_flat[i] = _sigmoid(post) * T.float32(mhc_post_mult_value)

                # Reuse each token's RMS from the first of its four pre/post lanes.
                for i in T.Parallel(64):
                    # Each row-major 4x4 matrix occupies 16 lanes. XOR 1/2
                    # exchanges columns within a row, XOR 4/8 exchanges rows.
                    group = i >> 4
                    elem = i & 15
                    offset = group * 24 + elem + 8
                    bias = base_ub[elem + 8, 0]
                    eps = T.float32(mhc_sinkhorn_eps)
                    x0 = T.alloc_var(T.float32)
                    x1 = T.alloc_var(T.float32)
                    x2 = T.alloc_var(T.float32)
                    x3 = T.alloc_var(T.float32)
                    # Each xk holds tokens 4*k through 4*k+3, with 16 lanes per token.
                    r0 = rms_ub[(group + 0) * 4]
                    x0 = _rounded((mul_flat_ub[offset + 0] * r0) * scale_ub[2, 0]) + bias
                    r1 = rms_ub[(group + 4) * 4]
                    x1 = _rounded((mul_flat_ub[offset + 96] * r1) * scale_ub[2, 0]) + bias
                    r2 = rms_ub[(group + 8) * 4]
                    x2 = _rounded((mul_flat_ub[offset + 192] * r2) * scale_ub[2, 0]) + bias
                    r3 = rms_ub[(group + 12) * 4]
                    x3 = _rounded((mul_flat_ub[offset + 288] * r3) * scale_ub[2, 0]) + bias

                    # Only the first row pass adds eps after the division.
                    x0 = _softmax(x0, eps)
                    x1 = _softmax(x1, eps)
                    x2 = _softmax(x2, eps)
                    x3 = _softmax(x3, eps)
                    x0 = _normalize(x0, 4, eps)
                    x1 = _normalize(x1, 4, eps)
                    x2 = _normalize(x2, 4, eps)
                    x3 = _normalize(x3, 4, eps)

                    # Keep all four states live across the entire serial loop.
                    for step in T.serial(sinkhorn_repeat - 1):
                        x0 = _normalize(x0, 1, eps)
                        x1 = _normalize(x1, 1, eps)
                        x2 = _normalize(x2, 1, eps)
                        x3 = _normalize(x3, 1, eps)
                        x0 = _normalize(x0, 4, eps)
                        x1 = _normalize(x1, 4, eps)
                        x2 = _normalize(x2, 4, eps)
                        x3 = _normalize(x3, 4, eps)
                    comb_flat[i + 0] = x0
                    comb_flat[i + 64] = x1
                    comb_flat[i + 128] = x2
                    comb_flat[i + 192] = x3

            T.copy(post_ub[:, 0:mhc], post_mix[token_base : token_base + tb, 0:mhc])
            T.copy(comb_out_ub, comb_mix[token_base : token_base + tb, 0:mhc2])

            # Apply the four pre-mix weights to one hidden tile at a time.
            for i0_h in T.Pipelined(num_hidden_tiles, num_stages=2):
                T.copy(
                    residual[
                        token_base : token_base + tb,
                        0:mhc,
                        i0_h * h_blk : (i0_h + 1) * h_blk,
                    ],
                    x_ub,
                )
                with T.SimdVF(lanes=64):
                    # PTOAS contracts the left product of the first add.
                    # Seed with term 1 so term 0 rounds first, then accumulate terms 1, 2, 3.
                    for t, h in T.Parallel(tb, h_blk):
                        layer_input_ub[t, h] = T.Cast(
                            'bfloat16',
                            sum(
                                (
                                    pre_ub[t, m] * T.Cast('float32', x_ub[t, m, h])
                                    for m in (0, 2, 3)
                                ),
                                pre_ub[t, 1] * T.Cast('float32', x_ub[t, 1, h]),
                            ),
                        )

                T.copy(
                    layer_input_ub,
                    layer_input[
                        token_base : token_base + tb,
                        i0_h * h_blk : (i0_h + 1) * h_blk,
                    ],
                )
