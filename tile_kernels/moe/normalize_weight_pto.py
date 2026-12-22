import tilelang
from tilelang.ascend import language as T


@tilelang.jit(target='pto')
def get_normalize_weight_kernel_pto(num_topk: int, num_vec_cores: int):
    """Normalize top-k routing weights through SimdVF Parallel lowering."""
    num_tokens = T.dynamic('num_tokens')

    tile = 128
    num_stages = 4
    lanes = 128

    @T.prim_func
    def normalize_weight_kernel_pto(
        topk_weights: T.Tensor[(num_tokens, num_topk), T.float32],
        denominator: T.Tensor[(num_tokens,), T.float32],
        normalized_weights: T.Tensor[(num_tokens, num_topk), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            for tile_id in T.Persistent([T.ceildiv(num_tokens, tile)], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                row = tile_id * tile
                valid_rows = T.min(tile, num_tokens - row)
                weights_ub = T.alloc_shared((tile, num_topk), T.float32)
                norm_ub = T.alloc_shared((tile, num_topk), T.float32)
                denom_ub = T.alloc_shared((tile,), T.float32)

                T.copy(topk_weights[row : row + valid_rows, :], weights_ub[:valid_rows, :])

                with T.SimdVF(lanes=lanes):
                    for i in T.Parallel(tile):
                        acc = T.alloc_var(T.float32)
                        acc = T.float32(0.0)
                        for j in T.serial(num_topk):
                            acc = acc + weights_ub[i, j]
                        d = acc + T.float32(1e-20)
                        denom_ub[i] = d
                        inv = T.alloc_var(T.float32)
                        inv = T.float32(1.0) / d
                        for j in T.serial(num_topk):
                            norm_ub[i, j] = weights_ub[i, j] * inv

                T.copy(denom_ub[:valid_rows], denominator[row : row + valid_rows])
                T.copy(norm_ub[:valid_rows, :], normalized_weights[row : row + valid_rows, :])

    return normalize_weight_kernel_pto
