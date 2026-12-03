import tilelang
from tilelang.ascend import language as T


@tilelang.jit(target='pto')
def get_engram_gate_bwd_kernel_parallel(
    hidden_size: int,
    scalar: float,
    clamp_value: float,
    hc_mult: int,
    has_image_token_mask: bool,
    num_vec_cores: int,
):
    vec_size = 64
    bf16_vec_size = 128
    num_accs = 2
    num_partials = num_vec_cores // hc_mult
    v_slice_size = hidden_size // hc_mult

    assert hc_mult == 4
    assert num_vec_cores % hc_mult == 0
    assert hidden_size % (hc_mult * bf16_vec_size) == 0

    num_chunks = hidden_size // vec_size
    num_chunk_groups = num_chunks // num_accs
    v_slice_chunks = v_slice_size // vec_size
    num_bf16_chunks = hidden_size // bf16_vec_size
    v_slice_bf16_chunks = v_slice_size // bf16_vec_size
    num_tokens = T.dynamic('num_tokens')

    @T.prim_func
    def engram_gate_bwd_kernel_parallel(
        grad_out: T.Tensor[(num_tokens, hc_mult, hidden_size), T.bfloat16],
        hidden_states: T.Tensor[(num_tokens, hc_mult, hidden_size), T.bfloat16],
        kv: T.Tensor[(num_tokens, hc_mult + 1, hidden_size), T.bfloat16],
        weight_fused: T.Tensor[(hc_mult, hidden_size), T.float32],
        dot: T.Tensor[(num_tokens, hc_mult), T.float32],
        gate: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_x: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_k: T.Tensor[(num_tokens, hc_mult), T.float32],
        image_token_mask: T.Tensor[(num_tokens,), T.bool],
        grad_x: T.Tensor[(num_tokens, hc_mult, hidden_size), T.bfloat16],
        grad_kv: T.Tensor[(num_tokens, hc_mult + 1, hidden_size), T.bfloat16],
        grad_w_partial: T.Tensor[(num_partials, hc_mult, hidden_size), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            core_head = core_id % hc_mult
            go = T.alloc_shared((hidden_size,), T.bfloat16)
            other_go = T.alloc_shared((hc_mult - 1, v_slice_size), T.bfloat16)
            v = T.alloc_shared((hidden_size,), T.bfloat16)
            x = T.alloc_shared((hidden_size,), T.bfloat16)
            k = T.alloc_shared((hidden_size,), T.bfloat16)
            stats = T.alloc_shared((32,), T.float32)
            weight = T.alloc_shared((hidden_size,), T.float32)
            grad_w = T.alloc_shared((hidden_size,), T.float32)

            T.annotate_buffer_versions(
                {
                    go: 2,
                    other_go: 3,
                    v: 3,
                    x: 3,
                    k: 3,
                    stats: 3,
                }
            )
            T.copy(weight_fused[core_head, :], weight)
            with T.SimdVF(lanes=vec_size):
                T.clear(grad_w)

            for token, task_head in T.Persistent(
                [num_tokens, hc_mult],
                num_vec_cores,
                core_id,
                group_size=hc_mult,
                num_stages=6,
            ):
                v_slice_begin = task_head * v_slice_size

                T.copy(grad_out[token, task_head, :], go)
                if has_image_token_mask and image_token_mask[token]:
                    with T.SimdVF(lanes=bf16_vec_size):
                        for chunk in range(num_bf16_chunks):
                            for i in T.Parallel(bf16_vec_size):
                                x[chunk * bf16_vec_size + i] = T.bfloat16(0.0)
                        for chunk in range(v_slice_bf16_chunks):
                            for i in T.Parallel(bf16_vec_size):
                                v[v_slice_begin + chunk * bf16_vec_size + i] = T.bfloat16(0.0)
                else:
                    with T.Task():
                        for head_delta in T.unroll(1, hc_mult, explicit=True):
                            other_head = (task_head + head_delta) % hc_mult
                            T.copy(
                                grad_out[
                                    token,
                                    other_head,
                                    v_slice_begin : v_slice_begin + v_slice_size,
                                ],
                                other_go[head_delta - 1, :],
                            )
                        T.copy(hidden_states[token, task_head, :], x)
                        T.copy(kv[token, task_head, :], k)
                        T.copy(kv[token, hc_mult, :], v)
                        T.copy(dot[token, :], stats[0:hc_mult])
                        T.copy(gate[token, :], stats[8 : 8 + hc_mult])
                        T.copy(rstd_x[token, :], stats[16 : 16 + hc_mult])
                        T.copy(rstd_k[token, :], stats[24 : 24 + hc_mult])

                    with T.SimdVF(lanes=vec_size):
                        dgate_sum = T.alloc_reducer((1,), T.float32, op='sum')
                        dgate = T.alloc_local((1,), T.float32)
                        T.reducer_init(dgate_sum)
                        for i in T.Parallel(vec_size):
                            # Keep the two independent FP32 accumulation chains.
                            even = T.alloc_var(T.float32, init=0.0)
                            odd = T.alloc_var(T.float32, init=0.0)
                            for chunk_group in range(num_chunk_groups):
                                offset = chunk_group * num_accs * vec_size + i
                                even = T.call_intrin('float32', 'tirx.fma', T.cast(go[offset], T.float32), T.cast(v[offset], T.float32), even)
                                odd_offset = offset + vec_size
                                odd = T.call_intrin('float32', 'tirx.fma', T.cast(go[odd_offset], T.float32), T.cast(v[odd_offset], T.float32), odd)
                            T.reducer_update(dgate_sum[0], even + odd)
                        T.finalize_reducer(dgate_sum, dgate)

                        for i in T.Parallel(vec_size):
                            gate_value = stats[8 + task_head]
                            raw_dot = stats[task_head]
                            inv_rms_x = stats[16 + task_head]
                            inv_rms_k = stats[24 + task_head]
                            dot_scale = (inv_rms_x * inv_rms_k) * T.float32(scalar)
                            abs_raw_dot = T.abs(raw_dot)
                            active_gate = abs_raw_dot * dot_scale >= T.float32(clamp_value)
                            sqrt_grad = T.sqrt(dot_scale / T.Select(active_gate, abs_raw_dot, T.float32(1.0))) * T.float32(0.5)
                            gate_grad = gate_value - gate_value * gate_value
                            beta = T.Select(active_gate, (dgate[0] * gate_grad) * sqrt_grad, T.float32(0.0))
                            neg_beta_raw_dot_over_h = (beta * raw_dot) * T.float32(-1.0 / hidden_size)
                            neg_dot_x = (neg_beta_raw_dot_over_h * inv_rms_x) * inv_rms_x
                            neg_dot_k = (neg_beta_raw_dot_over_h * inv_rms_k) * inv_rms_k
                            other_gate1 = stats[8 + (task_head + 1) % hc_mult]
                            other_gate2 = stats[8 + (task_head + 2) % hc_mult]
                            other_gate3 = stats[8 + (task_head + 3) % hc_mult]
                            for chunk in range(v_slice_chunks):
                                local_offset = chunk * vec_size + i
                                v_offset = v_slice_begin + local_offset
                                grad_v = T.cast(go[v_offset], T.float32) * gate_value
                                grad_v = T.call_intrin('float32', 'tirx.fma', T.cast(other_go[0, local_offset], T.float32), other_gate1, grad_v)
                                grad_v = T.call_intrin('float32', 'tirx.fma', T.cast(other_go[1, local_offset], T.float32), other_gate2, grad_v)
                                grad_v = T.call_intrin('float32', 'tirx.fma', T.cast(other_go[2, local_offset], T.float32), other_gate3, grad_v)
                                v[v_offset] = T.cast(grad_v, T.bfloat16, round='rn')

                            for chunk in range(num_chunks):
                                offset = chunk * vec_size + i
                                go_f32 = T.cast(go[offset], T.float32)
                                x_f32 = T.cast(x[offset], T.float32)
                                k_f32 = T.cast(k[offset], T.float32)
                                weight_f32 = weight[offset]
                                beta_x = beta * x_f32
                                beta_k = beta * k_f32

                                grad_x_f32 = T.call_intrin('float32', 'tirx.fma', neg_dot_x, x_f32, T.call_intrin('float32', 'tirx.fma', weight_f32, beta_k, go_f32))
                                grad_k_f32 = T.call_intrin('float32', 'tirx.fma', neg_dot_k, k_f32, weight_f32 * beta_x)
                                grad_w[offset] = T.call_intrin('float32', 'tirx.fma', beta_x, k_f32, grad_w[offset])
                                go[offset] = T.cast(grad_x_f32, T.bfloat16, round='rn')
                                x[offset] = T.cast(grad_k_f32, T.bfloat16, round='rn')

                with T.Task():
                    T.copy(go, grad_x[token, task_head, :])
                    T.copy(x, grad_kv[token, task_head, :])
                    T.copy(
                        v[v_slice_begin : v_slice_begin + v_slice_size],
                        grad_kv[
                            token,
                            hc_mult,
                            v_slice_begin : v_slice_begin + v_slice_size,
                        ],
                    )

            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(grad_w, grad_w_partial[core_id // hc_mult, core_head, :])

    return engram_gate_bwd_kernel_parallel
