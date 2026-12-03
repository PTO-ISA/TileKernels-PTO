import tilelang
from tilelang.ascend import language as T


@tilelang.jit(target='pto')
def get_engram_gate_fwd_kernel_pto(
    hidden_size: int,
    eps: float,
    scalar: float,
    clamp_value: float,
    hc_mult: int,
    save_for_backward: bool,
    has_image_token_mask: bool,
    inplace: bool,
    num_vec_cores: int,
):
    vec_size = 64
    num_accs = 2
    heads_per_task = 2
    num_stages = 2

    assert hc_mult == 4
    assert hidden_size % (vec_size * num_accs) == 0
    assert not (inplace and save_for_backward), 'inplace destroys hidden_states, which backward reads'

    num_tokens = T.dynamic('num_tokens')
    num_head_groups = hc_mult // heads_per_task
    assert num_vec_cores % num_head_groups == 0
    num_chunks = hidden_size // vec_size

    @T.prim_func
    def engram_gate_fwd_kernel_pto(
        hidden_states: T.Tensor[(num_tokens, hc_mult, hidden_size), T.bfloat16],
        kv: T.Tensor[(num_tokens, hc_mult + 1, hidden_size), T.bfloat16],
        weight_fused: T.Tensor[(hc_mult, hidden_size), T.float32],
        image_token_mask: T.Tensor[(num_tokens,), T.bool],
        output: T.Tensor[(num_tokens, hc_mult, hidden_size), T.bfloat16],
        dot_out: T.Tensor[(num_tokens, hc_mult), T.float32],
        gate_score: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_x: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_k: T.Tensor[(num_tokens, hc_mult), T.float32],
    ):
        output_target = hidden_states if inplace else output
        with T.Kernel(num_vec_cores) as core_id:
            head_group = core_id % num_head_groups
            head_base = head_group * heads_per_task

            weight_ub = T.alloc_shared((heads_per_task, hidden_size), T.float32)
            x_ub = T.alloc_shared((heads_per_task, hidden_size), T.bfloat16)
            k_output_ub = T.alloc_shared((heads_per_task, hidden_size), T.bfloat16)
            v_ub = T.alloc_shared((hidden_size,), T.bfloat16)

            dot_ub = T.alloc_shared((8,), T.float32)
            gate_ub = T.alloc_shared((8,), T.float32)
            rstd_x_ub = T.alloc_shared((8,), T.float32)
            rstd_k_ub = T.alloc_shared((8,), T.float32)
            buffer_versions = {
                x_ub: num_stages,
                k_output_ub: num_stages,
                v_ub: num_stages,
                gate_ub: num_stages,
            }
            if save_for_backward:
                buffer_versions.update(
                    {
                        dot_ub: num_stages,
                        rstd_x_ub: num_stages,
                        rstd_k_ub: num_stages,
                    }
                )
            T.annotate_buffer_versions(buffer_versions)

            T.copy(weight_fused[head_base : head_base + heads_per_task, :], weight_ub)

            for token_id, task_head_group in T.Persistent(
                [num_tokens, num_head_groups],
                num_vec_cores,
                core_id,
                group_size=num_head_groups,
                num_stages=num_stages,
            ):
                task_head_base = task_head_group * heads_per_task
                if has_image_token_mask and image_token_mask[token_id]:
                    if not inplace:
                        T.copy(
                            hidden_states[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                                :,
                            ],
                            x_ub,
                            l2_cache_ctrl='NOTALLOC_KEEP',
                        )
                        T.copy(
                            x_ub,
                            output_target[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                                :,
                            ],
                        )
                else:
                    T.copy(
                        hidden_states[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                            :,
                        ],
                        x_ub,
                        l2_cache_ctrl='NOTALLOC_KEEP',
                    )
                    T.copy(
                        kv[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                            :,
                        ],
                        k_output_ub,
                        l2_cache_ctrl='NOTALLOC_KEEP',
                    )
                    with T.SimdVF(lanes=vec_size):
                        for head_id in T.unroll(heads_per_task, explicit=True):
                            sum_x2 = T.alloc_reducer((1,), T.float32, op='sum')
                            sum_k2 = T.alloc_reducer((1,), T.float32, op='sum')
                            sum_dot = T.alloc_reducer((1,), T.float32, op='sum')
                            x2 = T.alloc_local((1,), T.float32)
                            k2 = T.alloc_local((1,), T.float32)
                            dot = T.alloc_local((1,), T.float32)
                            T.reducer_init(sum_x2)
                            T.reducer_init(sum_k2)
                            T.reducer_init(sum_dot)
                            for i in T.Parallel(vec_size):
                                # Merge the two FP32 accumulation chains only after all chunks.
                                x2_even = T.alloc_var(T.float32, init=0.0)
                                x2_odd = T.alloc_var(T.float32, init=0.0)
                                k2_even = T.alloc_var(T.float32, init=0.0)
                                k2_odd = T.alloc_var(T.float32, init=0.0)
                                dot_even = T.alloc_var(T.float32, init=0.0)
                                dot_odd = T.alloc_var(T.float32, init=0.0)
                                for chunk_group in T.serial(num_chunks // num_accs):
                                    even = chunk_group * num_accs * vec_size + i
                                    odd = even + vec_size
                                    x_even = T.cast(x_ub[head_id, even], T.float32)
                                    k_even = T.cast(k_output_ub[head_id, even], T.float32)
                                    weighted_even = x_even * weight_ub[head_id, even]
                                    x2_even = T.call_intrin('float32', 'tirx.fma', x_even, x_even, x2_even)
                                    k2_even = T.call_intrin('float32', 'tirx.fma', k_even, k_even, k2_even)
                                    dot_even = T.call_intrin('float32', 'tirx.fma', weighted_even, k_even, dot_even)

                                    x_odd = T.cast(x_ub[head_id, odd], T.float32)
                                    k_odd = T.cast(k_output_ub[head_id, odd], T.float32)
                                    weighted_odd = x_odd * weight_ub[head_id, odd]
                                    x2_odd = T.call_intrin('float32', 'tirx.fma', x_odd, x_odd, x2_odd)
                                    k2_odd = T.call_intrin('float32', 'tirx.fma', k_odd, k_odd, k2_odd)
                                    dot_odd = T.call_intrin('float32', 'tirx.fma', weighted_odd, k_odd, dot_odd)
                                T.reducer_update(sum_x2[0], x2_even + x2_odd)
                                T.reducer_update(sum_k2[0], k2_even + k2_odd)
                                T.reducer_update(sum_dot[0], dot_even + dot_odd)
                            T.finalize_reducer(sum_x2, x2)
                            T.finalize_reducer(sum_k2, k2)
                            T.finalize_reducer(sum_dot, dot)

                            for i in T.Parallel(1):
                                one = T.float32(1.0)
                                zero = T.float32(0.0)
                                inv_hidden = T.float32(1.0 / hidden_size)
                                rms_x = T.sqrt(x2[0] * inv_hidden + T.float32(eps))
                                rms_k = T.sqrt(k2[0] * inv_hidden + T.float32(eps))
                                inv_rms_x = one / rms_x
                                inv_rms_k = one / rms_k
                                raw_dot = dot[0]
                                normalized_dot = ((raw_dot * inv_rms_x) * inv_rms_k) * T.float32(scalar)
                                magnitude = T.abs(normalized_dot)
                                clamp = T.float32(clamp_value)
                                root = T.sqrt(T.Select(magnitude >= clamp, magnitude, clamp))
                                signed_root = T.Select(normalized_dot >= zero, root, zero - root)
                                gate_ub[head_id + i] = one / (T.exp(zero - signed_root) + one)
                                if save_for_backward:
                                    dot_ub[head_id + i] = raw_dot
                                    rstd_x_ub[head_id + i] = inv_rms_x
                                    rstd_k_ub[head_id + i] = inv_rms_k

                    T.copy(
                        kv[
                            token_id,
                            hc_mult,
                            :,
                        ],
                        v_ub,
                    )

                    with T.SimdVF(lanes=vec_size):
                        for i in T.Parallel(vec_size):
                            gate0 = gate_ub[0]
                            gate1 = gate_ub[1]
                            for chunk_id in T.serial(num_chunks):
                                offset = chunk_id * vec_size + i
                                value = T.cast(v_ub[offset], T.float32)
                                x0 = T.cast(x_ub[0, offset], T.float32)
                                x1 = T.cast(x_ub[1, offset], T.float32)
                                out0 = T.call_intrin('float32', 'tirx.fma', value, gate0, x0)
                                out1 = T.call_intrin('float32', 'tirx.fma', value, gate1, x1)
                                k_output_ub[0, offset] = T.cast(out0, T.bfloat16, round='rn')
                                k_output_ub[1, offset] = T.cast(out1, T.bfloat16, round='rn')

                    T.copy(
                        k_output_ub,
                        output_target[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                            :,
                        ],
                    )
                    if save_for_backward:
                        T.copy(
                            dot_ub[:heads_per_task],
                            dot_out[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                            ],
                        )
                        T.copy(
                            gate_ub[:heads_per_task],
                            gate_score[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                            ],
                        )
                        T.copy(
                            rstd_x_ub[:heads_per_task],
                            rstd_x[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                            ],
                        )
                        T.copy(
                            rstd_k_ub[:heads_per_task],
                            rstd_k[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                            ],
                        )

    return engram_gate_fwd_kernel_pto
