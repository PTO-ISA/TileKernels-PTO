import pytest
import torch

from tile_kernels.config import get_device, get_num_vec_cores


@pytest.mark.skipif(get_device() != 'npu', reason='requires the Ascend PTO backend')
@pytest.mark.parametrize('column_padding,batch_padding', [(0, 0), (3, 11)])
def test_unpacked_column_major_scale_strides(column_padding, batch_padding):
    from tilelang.ascend import language as T

    from tile_kernels.quant.common import get_cast_output_config
    from tile_kernels.quant.norm_forward_pto import get_norm_forward_kernel_pto

    batch, tokens, hidden = 2, 17, 2048
    groups = hidden // 32
    column_stride = tokens + column_padding
    batch_stride = groups * column_stride + batch_padding
    x = torch.arange(batch * tokens * hidden, dtype=torch.float32).reshape(batch, tokens, hidden)
    x = ((x % 251) - 125).contiguous().to('npu')
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    rstd = torch.empty((batch, tokens), dtype=torch.float32, device='npu')
    storage = torch.full((batch * batch_stride,), -1.0, dtype=torch.float32).to('npu')
    scales = storage.as_strided((batch, groups, tokens), (batch_stride, column_stride, 1))
    config = get_cast_output_config('e4m3', (1, 32), True, False, False)
    kernel = get_norm_forward_kernel_pto(tokens, hidden, False, False, 1e-6, 1.0, T.float32, config, get_num_vec_cores())
    kernel(x, out, scales, None, None, None, rstd, None, None)

    expected_storage = torch.full_like(storage.cpu(), -1.0)
    expected = expected_storage.as_strided(scales.shape, scales.stride())
    normalized = x.cpu() * rstd.cpu().unsqueeze(-1)
    maxima = normalized.reshape(batch, tokens, groups, 32).abs().amax(dim=-1)
    expected.copy_((maxima.clamp_min(config.clamp_min_value) / 448.0).transpose(1, 2))
    torch.testing.assert_close(storage.cpu(), expected_storage, atol=0, rtol=1e-6)
