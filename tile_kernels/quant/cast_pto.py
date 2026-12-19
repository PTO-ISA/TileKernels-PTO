import tilelang
from tilelang.ascend import language as T
from tile_kernels.config import get_max_ub_per_vector_core


@tilelang.jit(target='pto', pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_cast_kernel_pto(
    in_dtype: T.dtype,
    out_dtype: T.dtype,
    stochastic_rounding: bool,
    n_hint: int,
    num_vec_cores: int,
):
    n = T.dynamic('n', T.int64)
    max_bytes = max(in_dtype.bytes, out_dtype.bytes)
    # 256B for one vec; 4 vecs needed because 4 numbers to hash.
    vec_len = 1024 // max_bytes
    block_alignment = 8
    reps = get_max_ub_per_vector_core(use_simt=False) // (2 * 1024) // block_alignment * block_alignment

    block_size = vec_len * reps
    half_size = block_size // 2
    half_reps = reps // 2

    # Each hash consumes the four consecutive FP32 bit patterns at 4*g.
    # VMI's interleave assigns h1.lo16/h1.hi16/h2.lo16/h2.hi16 to them.
    @T.macro
    def convert_half(x_ub, y_ub, dest, base_id):
        inputs = T.view(x_ub, (half_size,), T.uint32)
        outputs = T.view(y_ub, (half_size,), T.uint32)
        with T.SimdVF(lanes=64):
            for chunk in T.serial(half_reps):
                offset = chunk * vec_len
                group_base = T.uint32((base_id + offset) // 4)
                # One 64-lane unit reads all four words per group before any aliased store.
                for g in T.Parallel(64):
                    start = offset + g * 4
                    x0 = inputs[start]
                    x1 = inputs[start + 1]
                    x2 = inputs[start + 2]
                    x3 = inputs[start + 3]
                    a = x0 * T.uint32(0x5671D42B)
                    b = x1 * T.uint32(0x9995E499)
                    c = x2 * T.uint32(0xACE1B8A5)
                    d = x3 * T.uint32(0xE153538D)
                    h = ((a + group_base + T.uint32(g)) + b) + (c + d)
                    h = (h >> 23) ^ h
                    h = h * T.uint32(0x7FEB352D)
                    h = (h >> 16) ^ h
                    h1 = h * T.uint32(0x846CA68B)
                    h2 = h * T.uint32(0xD35A2D97)
                    h1 = (h1 >> 11) ^ h1
                    h2 = (h2 >> 11) ^ h2
                    bias1 = ~h1
                    bias2 = ~h2
                    low0 = (x0 + (bias1 & T.uint32(65535))) >> 16
                    high0 = (x1 + (bias1 >> 16)) & T.uint32(0xffff0000)
                    low1 = (x2 + (bias2 & T.uint32(65535))) >> 16
                    high1 = (x3 + (bias2 >> 16)) & T.uint32(0xffff0000)
                    outputs[dest // 2 + offset // 2 + g * 2] = low0 | high0
                    outputs[dest // 2 + offset // 2 + g * 2 + 1] = low1 | high1

    # process a block: copyin x -> front_ub + back_ub; casted bf16 -> front_ub; (read next loop using back_ub); copyout front_ub -> y
    @T.macro
    def process_block(x, y, front_ub, back_ub, base_id, valid_len):
        # bf16 is only half the size of fp32, so it fits in the first half input (front_ub).
        output = T.view(front_ub, (block_size,), out_dtype)
        front_len = T.min(half_size, valid_len)
        back_len = valid_len - half_size

        T.copy(x[base_id], front_ub[:front_len])

        if back_len > 0:
            T.copy(x[base_id + half_size], back_ub[:back_len])
        convert_half(front_ub, output, 0, base_id)
        if back_len > 0:
            convert_half(back_ub, output, half_size, base_id + half_size)

        T.copy(output[:valid_len], y[base_id])

    @T.prim_func
    def cast_kernel_pto(
        x: T.Tensor[(n,), in_dtype],
        y: T.Tensor[(n,), out_dtype],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            T.assume(n % n_hint == 0)
            # Two independent pairs of half-buffers, 240 KB in total.
            front0_ub = T.alloc_shared((half_size,), in_dtype)
            back0_ub = T.alloc_shared((half_size,), in_dtype)
            front1_ub = T.alloc_shared((half_size,), in_dtype)
            back1_ub = T.alloc_shared((half_size,), in_dtype)

            full_groups = n // (block_size * 4)
            for pid in T.Persistent([full_groups], num_vec_cores, core_id, group_size=1, num_stages=1):
                base_id = T.int64(pid) * block_size * 4
                # Stage(0) here is to preserve order of operations in a pipeline
                with T.Stage(0):
                    process_block(x, y, front0_ub, back0_ub, base_id, block_size)
                    process_block(x, y, front1_ub, back1_ub, base_id + block_size, block_size)
                    # Swap roles: the released back buffers receive the front half of the next block.
                    process_block(x, y, back0_ub, front0_ub, base_id + block_size * 2, block_size)
                    process_block(x, y, back1_ub, front1_ub, base_id + block_size * 3, block_size)

            # move tail blocks handling outside the main loop to reduce ifs in the main loop.
            tail_blocks = T.ceildiv(n, block_size) - full_groups * 4
            for tail_id in T.serial(core_id, tail_blocks, num_vec_cores):
                base_id = (full_groups * 4 + T.int64(tail_id)) * block_size
                process_block(x, y, front0_ub, back0_ub, base_id, T.min(block_size, n - base_id))

    return cast_kernel_pto
