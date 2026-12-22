import tilelang
from tilelang.ascend import language as T


def _row_max(x):
    pair = T.bind(T.max(x, T.shfl_xor(x, 1, width=4)))
    return T.max(pair, T.shfl_xor(pair, 2, width=4))


def _row_sum(x):
    # Each lane gets (a + b) + (c + d) for its own four-lane row.
    pair = T.bind(x + T.shfl_xor(x, 1, width=4))
    return pair + T.shfl_xor(pair, 2, width=4)


@tilelang.jit(target='pto')
def mhc_sinkhorn_fwd_pto(
    comb_res_mix,
    comb_res_mix_out,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """Four independent 4x4 matrices per vector, with all rounds in registers."""
    num_tokens = T.dynamic('num_tokens')
    comb_res_mix: T.Tensor[(num_tokens, 4, 4), T.float32]
    comb_res_mix_out: T.Tensor[(num_tokens, 4, 4), T.float32]
    assert token_block_size == 4, 'Sinkhorn forward packs four tokens per vector'
    assert repeat >= 1, 'repeat includes the initial softmax and column normalization'

    num_stages = 4
    with T.Kernel(num_vec_cores) as core_id:
        comb_in_ub = T.alloc_shared((token_block_size, 4, 4), T.float32)
        comb_out_ub = T.alloc_shared((token_block_size, 4, 4), T.float32)
        T.annotate_buffer_versions({comb_in_ub: num_stages, comb_out_ub: num_stages})

        for pid_x in T.Persistent(
            [T.ceildiv(num_tokens, token_block_size)],
            num_vec_cores,
            core_id,
            num_stages=num_stages,
        ):
            token_offset = pid_x * token_block_size
            T.copy(comb_res_mix[token_offset, 0, 0], comb_in_ub)

            with T.SimdVF(lanes=64):
                for g, j in T.Parallel(16, 4):
                    # lane = 16 * token + 4 * row + col. Shuffle within one token.
                    transposed = T.bind(4 * j + g % 4)
                    x = T.alloc_var(T.float32, init=comb_in_ub[g // 4, g % 4, j])
                    x = T.exp(x - _row_max(x))
                    x = T.fdiv(x, _row_sum(x)) + eps
                    y = T.alloc_var(T.float32, init=T.shfl_sync(x, transposed, width=16))
                    y = T.fdiv(y, _row_sum(y) + eps)
                    x = T.shfl_sync(y, transposed, width=16)

                    if repeat > 1:
                        for _ in T.serial(repeat - 1):
                            x = T.fdiv(x, _row_sum(x) + eps)
                            y = T.shfl_sync(x, transposed, width=16)
                            y = T.fdiv(y, _row_sum(y) + eps)
                            x = T.shfl_sync(y, transposed, width=16)

                    comb_out_ub[g // 4, g % 4, j] = x

            T.copy(comb_out_ub, comb_res_mix_out[token_offset, 0, 0])
