"""PyTorch's operators on a Mac's Lupine device, against its CPU ones.

Opt in with LUPINE_TEST_NATIVE_TORCH=1 and LUPINE_SERVER, on an ARM64 Mac with
the runtime wheels. Run this file on its own: Lupine has to connect before torch
is imported.
"""

import copy
import io
import math
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("LUPINE_TEST_NATIVE_TORCH") != "1",
    reason="requires an ARM64 Mac, native runtime bundle, and a GPU server",
)


@pytest.fixture(scope="module")
def torch():
    import lupine

    session = lupine.connect()
    import torch

    assert torch.version.cuda is None  # native macOS torch, not a converted CUDA wheel
    assert session.device() == torch.device("lupine:0")
    return torch


def test_strided_broadcast_and_inplace(torch):
    host = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    x = host.to("lupine")
    y = torch.tensor([1.0, 2.0, 3.0], device="lupine")
    torch.testing.assert_close((x.T + y).cpu(), host.T + torch.tensor([1.0, 2.0, 3.0]))
    view = x[:, ::2]
    view.mul_(3)
    host[:, ::2].mul_(3)
    torch.testing.assert_close(x.cpu(), host)
    torch.testing.assert_close(view.clone().cpu(), host[:, ::2])


def test_int64_transfer_and_arange(torch):
    host = torch.tensor([2**60, -(2**60), 7], dtype=torch.int64)
    torch.testing.assert_close(host.to("lupine").cpu(), host)
    torch.testing.assert_close(
        torch.arange(9, 1, -2, device="lupine").cpu(), torch.arange(9, 1, -2)
    )


def test_matmul_and_autograd(torch):
    a_cpu = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    b_cpu = torch.arange(8, dtype=torch.float32).reshape(4, 2).requires_grad_()
    a = a_cpu.detach().to("lupine").requires_grad_()
    b = b_cpu.detach().to("lupine").requires_grad_()
    output = a @ b
    loss = (output * output).sum()
    loss.backward()
    expected = a_cpu @ b_cpu
    (expected * expected).sum().backward()
    torch.testing.assert_close(output.cpu(), expected.detach())
    torch.testing.assert_close(loss.cpu(), (expected * expected).sum().detach())
    torch.testing.assert_close(a.grad.cpu(), a_cpu.grad)
    torch.testing.assert_close(b.grad.cpu(), b_cpu.grad)


def test_reductions_over_strided_views(torch):
    cpu = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(0, 2)
    gpu = cpu.to("lupine")
    torch.testing.assert_close(
        gpu.sum(dim=(0, 2), keepdim=True).cpu(), cpu.sum(dim=(0, 2), keepdim=True)
    )
    torch.testing.assert_close(gpu.mean(dim=1).cpu(), cpu.mean(dim=1))
    assert gpu.sum().item() == cpu.sum().item()


def test_empty_and_nonfinite_fill(torch):
    result = torch.full((2,), float("nan"), device="lupine")
    torch.testing.assert_close(
        result.cpu(), torch.full((2,), float("nan")), equal_nan=True
    )
    empty = torch.arange(0, device="lupine", dtype=torch.float32)
    assert empty.numel() == 0 and empty.cpu().numel() == 0
    assert empty.sum().item() == 0
    with pytest.raises(RuntimeError, match="inconsistent"):
        torch.arange(1, 4, -1, device="lupine")


def test_unary_functions_and_activation_gradients(torch):
    cpu = torch.linspace(0.1, 0.9, 12).reshape(3, 4)
    gpu = cpu.to("lupine")
    for op in (torch.exp, torch.log, torch.sqrt, torch.sin, torch.cos, torch.abs):
        torch.testing.assert_close(op(gpu).cpu(), op(cpu), rtol=2e-5, atol=2e-6)
    for op in (torch.relu, torch.sigmoid, torch.tanh):
        reference = (cpu - 0.4).detach().requires_grad_()
        value = reference.detach().to("lupine").requires_grad_()
        op(value).sum().backward()
        op(reference).sum().backward()
        torch.testing.assert_close(
            value.grad.cpu(), reference.grad, rtol=2e-5, atol=2e-6
        )


def test_seeded_random_values_are_generated_on_gpu(torch):
    torch.manual_seed(42)
    first = torch.rand(1024, device="lupine")
    second = torch.rand(1024, device="lupine")
    torch.manual_seed(42)
    repeat = torch.rand(1024, device="lupine")
    torch.testing.assert_close(first.cpu(), repeat.cpu())
    assert not torch.equal(first.cpu(), second.cpu())
    values = first.cpu()
    assert (values >= 0).all() and (values < 1).all()
    assert abs(values.mean().item() - 0.5) < 0.05
    normal = torch.randn(2048, device="lupine").cpu()
    assert abs(normal.mean().item()) < 0.1
    assert abs(normal.std().item() - 1) < 0.1


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_softmax_forward_and_backward(torch, logarithmic, dim):
    cpu = (
        torch.arange(24, dtype=torch.float32)
        .reshape(2, 3, 4)
        .transpose(0, 1)
        .requires_grad_()
    )
    value = cpu.detach().to("lupine").requires_grad_()
    op = torch.log_softmax if logarithmic else torch.softmax
    output = op(value, dim=dim)
    expected = op(cpu, dim=dim)
    (output * output).sum().backward()
    (expected * expected).sum().backward()
    torch.testing.assert_close(output.cpu(), expected.detach(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(value.grad.cpu(), cpu.grad, rtol=2e-5, atol=2e-6)


def test_linear_training_step_and_batched_matmul(torch):
    torch.manual_seed(123)
    host = torch.nn.Linear(4, 2)
    model = torch.nn.Linear(4, 2).to("lupine")
    model.load_state_dict(host.state_dict())
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 12
    expected = host(x)
    actual = model(x.to("lupine"))
    (actual**2).mean().backward()
    (expected**2).mean().backward()
    torch.testing.assert_close(actual.cpu(), expected.detach())
    torch.testing.assert_close(model.weight.grad.cpu(), host.weight.grad)
    torch.testing.assert_close(model.bias.grad.cpu(), host.bias.grad)
    with torch.no_grad():
        model.weight.add_(model.weight.grad, alpha=-0.01)
        host.weight.add_(host.weight.grad, alpha=-0.01)
    torch.testing.assert_close(model.weight.cpu(), host.weight.detach())
    a = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    b = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    torch.testing.assert_close(
        torch.bmm(a.to("lupine"), b.to("lupine")).cpu(), torch.bmm(a, b)
    )
    torch.testing.assert_close(
        torch.cat([a.to("lupine"), a.to("lupine")], 1).cpu(), torch.cat([a, a], 1)
    )


@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 4)])
def test_layer_norm_forward_and_backward(torch, shape):
    cpu = (
        torch.arange(math.prod(shape), dtype=torch.float32)
        .reshape(shape)
        .requires_grad_()
    )
    x = cpu.detach().to("lupine").requires_grad_()
    weight_cpu = torch.linspace(0.5, 1.0, 12).reshape(3, 4).requires_grad_()
    bias_cpu = torch.linspace(-0.2, 0.2, 12).reshape(3, 4).requires_grad_()
    weight = weight_cpu.detach().to("lupine").requires_grad_()
    bias = bias_cpu.detach().to("lupine").requires_grad_()
    expected = torch.nn.functional.layer_norm(cpu, (3, 4), weight_cpu, bias_cpu)
    output = torch.nn.functional.layer_norm(x, (3, 4), weight, bias)
    (output**2).sum().backward()
    (expected**2).sum().backward()
    torch.testing.assert_close(output.cpu(), expected.detach(), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(x.grad.cpu(), cpu.grad, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(weight.grad.cpu(), weight_cpu.grad, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(bias.grad.cpu(), bias_cpu.grad, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize(
    "groups,stride,dilation", [(1, (1, 1), (1, 1)), (2, (2, 1), (1, 2))]
)
def test_convolution_forward_and_backward(torch, groups, stride, dilation):
    x_cpu = (
        torch.arange(2 * 4 * 5 * 6, dtype=torch.float32)
        .reshape(2, 4, 5, 6)
        .transpose(2, 3)
        / 100
    ).requires_grad_()
    w_cpu = (
        torch.arange(6 * (4 // groups) * 2 * 3, dtype=torch.float32).reshape(
            6, 4 // groups, 2, 3
        )
        / 100
    ).requires_grad_()
    b_cpu = torch.linspace(-0.1, 0.1, 6).requires_grad_()
    x = x_cpu.detach().to("lupine").requires_grad_()
    w = w_cpu.detach().to("lupine").requires_grad_()
    b = b_cpu.detach().to("lupine").requires_grad_()
    expected = torch.nn.functional.conv2d(
        x_cpu, w_cpu, b_cpu, stride, (1, 2), dilation, groups
    )
    output = torch.nn.functional.conv2d(x, w, b, stride, (1, 2), dilation, groups)
    (output**2).mean().backward()
    (expected**2).mean().backward()
    for actual, reference in (
        (output, expected),
        (x.grad, x_cpu.grad),
        (w.grad, w_cpu.grad),
        (b.grad, b_cpu.grad),
    ):
        torch.testing.assert_close(
            actual.cpu(), reference.detach(), rtol=2e-4, atol=2e-5
        )


@pytest.mark.parametrize("gradient", ["input", "weight", "bias"])
def test_convolution_selective_gradients(torch, gradient):
    x_cpu = torch.linspace(-1, 1, 32).reshape(1, 2, 4, 4)
    w_cpu = torch.linspace(-0.5, 0.5, 24).reshape(3, 2, 2, 2)
    b_cpu = torch.linspace(-0.1, 0.1, 3) if gradient == "bias" else None
    x, w = x_cpu.to("lupine"), w_cpu.to("lupine")
    b = None if b_cpu is None else b_cpu.to("lupine")
    cpu = {"input": x_cpu, "weight": w_cpu, "bias": b_cpu}[gradient].requires_grad_()
    gpu = {"input": x, "weight": w, "bias": b}[gradient].requires_grad_()
    expected = torch.nn.functional.conv2d(x_cpu, w_cpu, b_cpu)
    actual = torch.nn.functional.conv2d(x, w, b)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(actual.cpu(), expected.detach(), rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(gpu.grad.cpu(), cpu.grad, rtol=2e-4, atol=2e-5)


def test_convolution_empty_batch_gradients(torch):
    x = torch.empty((0, 2, 4, 4), device="lupine", requires_grad=True)
    w = torch.ones((3, 2, 2, 2), device="lupine", requires_grad=True)
    b = torch.ones(3, device="lupine", requires_grad=True)
    out = torch.nn.functional.conv2d(x, w, b)
    assert tuple(out.shape) == (0, 3, 3, 3)
    out.sum().backward()
    assert tuple(x.grad.shape) == tuple(x.shape)
    torch.testing.assert_close(w.grad.cpu(), torch.zeros_like(w.cpu()))
    torch.testing.assert_close(b.grad.cpu(), torch.zeros(3))


def test_matmul_transposed_views_and_empty_inner_dimension(torch):
    a = torch.arange(12, dtype=torch.float32).reshape(4, 3).T
    b = torch.arange(8, dtype=torch.float32).reshape(2, 4).T
    torch.testing.assert_close((a.to("lupine") @ b.to("lupine")).cpu(), a @ b)
    empty = torch.empty((3, 0), device="lupine") @ torch.empty((0, 2), device="lupine")
    torch.testing.assert_close(empty.cpu(), torch.zeros((3, 2)))


def test_math_attention_and_fully_masked_rows(torch):
    q_cpu = (
        torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) / 24
    ).requires_grad_()
    k_cpu = (q_cpu.detach().flip(-1) / 2).requires_grad_()
    v_cpu = (q_cpu.detach() + 0.5).requires_grad_()
    q, k, v = (t.detach().to("lupine").requires_grad_() for t in (q_cpu, k_cpu, v_cpu))
    mask = torch.tensor([[0.0, -float("inf"), 0.0], [-float("inf")] * 3, [0.0] * 3])
    expected = torch.nn.functional.scaled_dot_product_attention(
        q_cpu, k_cpu, v_cpu, mask
    )
    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, mask.to("lupine")
    )
    (output**2).sum().backward()
    (expected**2).sum().backward()
    for actual, reference in (
        (output, expected),
        (q.grad, q_cpu.grad),
        (k.grad, k_cpu.grad),
        (v.grad, v_cpu.grad),
    ):
        torch.testing.assert_close(
            actual.cpu(), reference.detach(), rtol=2e-4, atol=2e-5
        )


def test_cpu_scalar_left_operand(torch):
    cpu = torch.arange(4, dtype=torch.float32)
    x = cpu.to("lupine")
    torch.testing.assert_close((1 - x).cpu(), 1 - cpu)
    torch.testing.assert_close(
        torch.rsub(x, 2, alpha=3).cpu(), torch.rsub(cpu, 2, alpha=3)
    )
    torch.testing.assert_close((torch.tensor(0.5) * x).cpu(), 0.5 * cpu)
    torch.testing.assert_close((torch.tensor(3.0) / (x + 1)).cpu(), 3 / (cpu + 1))


def test_dtype_converting_transfers(torch):
    import numpy

    values = numpy.linspace(-1, 1, 6).reshape(2, 3)
    x = torch.from_numpy(values).to("lupine", torch.float32)
    assert x.dtype == torch.float32
    torch.testing.assert_close(x.cpu(), torch.from_numpy(values).float())
    torch.testing.assert_close(
        x.to("cpu", torch.float64), torch.from_numpy(values).float().double()
    )
    torch.testing.assert_close(
        x.T.to("cpu", torch.float64), torch.from_numpy(values).float().double().T
    )
    ints = torch.arange(5).to("lupine", torch.float32)
    torch.testing.assert_close(ints.cpu(), torch.arange(5, dtype=torch.float32))


OPERATORS = [
    'F.gelu(x)',
    'F.silu(x)',
    'F.leaky_relu(x - 0.5)',
    'F.elu(x - 0.5)',
    'F.softplus(x)',
    'F.hardswish(x)',
    'F.mish(x)',
    'F.glu(x)',
    'F.prelu(x - 0.5, torch.full((16,), 0.2, device=d))',
    'x.softmax(-1)',
    'x.log_softmax(0)',
    'F.mse_loss(x, y)',
    'F.l1_loss(x, y)',
    'F.cross_entropy(x, i)',
    'F.cross_entropy(x, i, label_smoothing=0.1)',
    'F.binary_cross_entropy_with_logits(x, y)',
    'F.smooth_l1_loss(x, y)',
    'F.huber_loss(x, y)',
    'F.kl_div(x.log(), y)',
    'F.ctc_loss(R(10, 2, 5).log_softmax(-1), torch.tensor([[1, 2], [3, 4]]).to(d), torch.tensor([10, 10]), torch.tensor([2, 2]))',
    'F.layer_norm(x, (16,))',
    'F.batch_norm(im, torch.zeros(3, device=d), torch.ones(3, device=d), training=True)',
    'F.group_norm(im, 3)',
    'F.instance_norm(im)',
    'F.rms_norm(x, (16,))',
    'F.conv1d(s3, R(4, 3, 3))',
    'F.conv2d(im, R(4, 3, 3, 3), stride=2, padding=1)',
    'F.conv3d(v, R(3, 2, 3, 3, 3))',
    'F.conv_transpose2d(im, R(3, 4, 3, 3), stride=2)',
    'F.conv2d(im, R(6, 1, 3, 3), groups=3)',
    'F.max_pool2d(im, 2)',
    'F.max_pool2d(im, 2, return_indices=True)',
    'F.avg_pool2d(im, 2)',
    'F.adaptive_avg_pool2d(im, 3)',
    'F.adaptive_max_pool2d(im, 3)',
    'F.interpolate(im, scale_factor=2)',
    "F.interpolate(im, size=(9, 9), mode='bilinear')",
    "F.interpolate(im, size=(9, 9), mode='bicubic')",
    "F.pad(im, (1, 1, 1, 1), mode='reflect')",
    'F.grid_sample(im, R(2, 4, 4, 2) * 2 - 1)',
    'F.unfold(im, 3)',
    'F.pixel_shuffle(R(1, 4, 4, 4), 2)',
    'F.embedding(i, y.T)',
    'F.embedding_bag(I(16, 3, 4), R(16, 5))',
    'F.scaled_dot_product_attention(q, q, q)',
    'F.scaled_dot_product_attention(q, q, q, is_causal=True)',
    'F.scaled_dot_product_attention(q, q, q, attn_mask=torch.ones(8, 8, device=d).tril().bool())',
    'F.scaled_dot_product_attention(q.half(), q.half(), q.half(), is_causal=True)',
    'F.scaled_dot_product_attention(q[..., :5].half(), q[..., :5].half(), q[..., :5].half(), is_causal=True)',
    'x @ y.T',
    'q @ q.transpose(-1, -2)',
    "torch.einsum('bhqd,bhkd->bhqk', q, q)",
    'x[0].dot(y[0])',
    'torch.baddbmm(R(4, 8, 8), q[0], q[1].transpose(1, 2))',
    'torch.cat([x, y])',
    'torch.stack([x, y])',
    'x.split(3, 1)',
    'x.gather(1, i[:, None])',
    'x.clone().scatter_(1, i[:, None], 0.0)',
    'x.clone().scatter_add_(1, i[:, None], y)',
    "x.scatter_reduce(1, I(16, 8, 16), y, 'amax')",
    'torch.where(x > 0.5, x, 0)',
    'x.tril()',
    'x.cumsum(0)',
    'x.cumprod(1)',
    'x.topk(3)',
    'x.sort()',
    'x.argsort()',
    'x.argmax(-1)',
    'x.max(1)',
    'x.aminmax()',
    'x[i[:2] % 8]',
    'x[x > 0.5]',
    'x[torch.tensor([1, 3])]',
    'x.clone().index_put_((i[:3] % 8,), y[:3], accumulate=True)',
    '(lambda z: (z.__setitem__((slice(None), 2), 7.0), z)[1])(x.clone())',
    '(x > 0.5).nonzero()',
    'i.unique(return_counts=True)',
    'i.bincount()',
    'x.masked_fill(x > 0.5, 0)',
    'x.masked_select(x > 0.5)',
    'x.clamp(0.2, 0.6)',
    'x.std()',
    'x.var(1)',
    'torch.var_mean(x, 0)',
    'x.prod(1)',
    'x.norm()',
    'torch.linalg.vector_norm(x, 1, dim=1)',
    'x.logsumexp(1)',
    'x.median(1)',
    'x.quantile(0.3, 1)',
    '(x > 0).all()',
    '(x > 1).any(1)',
    'x.roll(3, 1)',
    'x.flip(0)',
    'x.repeat(2, 2)',
    'x.repeat_interleave(2, 0)',
    'torch.kron(x[:2, :2], y[:2, :2])',
    'torch.cdist(x, y)',
    'torch.searchsorted(x.sort().values, y)',
    'torch.triu_indices(4, 4, device=d)',
    'F.one_hot(i, 16)',
    'torch.linspace(0, 1, 7, device=d)',
    'torch.arange(1, 9, 2, device=d)',
    'torch.eye(4, device=d)',
    "torch.meshgrid(x[0], y[0], indexing='ij')",
    'x ** 2',
    'x ** y',
    'torch.atan2(x, y)',
    'x % 0.3',
    'x.floor()',
    '(x * 10).round()',
    'x.erf()',
    'x.lgamma()',
    'x.isnan()',
    'x.lerp(y, 0.3)',
    'x.addcmul(x, y, value=2)',
    'x.addcdiv(x, y + 1)',
    'x.half() @ y.half().T',
    'x.bfloat16() @ y.bfloat16().T',
    'x.double() @ y.double().T',
    'i // 3',
    'i & 3 | i << 1',
    '(x * 255).to(torch.uint8)',
    'torch.complex(x, y) * 2j',
    'torch.complex(x, y).abs()',
    'torch.complex(x, y).conj() * 1',
    'i.int() + 1',
    'i * 0.5',
    'x.sum() * 2.0',
    '(x > 0.5) + i[0]',
    'torch.fft.fft(x)',
    'torch.fft.rfft2(im)',
    'torch.fft.irfft(torch.fft.rfft(x))',
    'torch.stft(R(400), 64, window=torch.hann_window(64, device=d), return_complex=True)',
    'torch.linalg.cholesky(spd)',
    'torch.linalg.inv(spd)',
    'torch.linalg.solve(spd, x)',
    'torch.linalg.det(spd)',
    'torch.linalg.eigvalsh(spd)',
    'torch.linalg.svdvals(x)',
    'torch.linalg.qr(x)[1].abs()',
    'torch.linalg.lstsq(spd, x).solution',
    'torch.linalg.matrix_exp(x[:4, :4])',
    'rnn(torch.nn.LSTM)',
    'rnn(torch.nn.GRU)',
    'torch.add(x, y, out=torch.empty(0, device=d))',
    'F.conv2d(im.to(memory_format=torch.channels_last), R(4, 3, 3, 3))',
    'im.to(memory_format=torch.channels_last).contiguous()',
    'x[:1].expand(4, 16) + 1',
    'x[:, ::2] * y[:, 1::2]',
    'x.clone().resize_(4, 4)',
    'torch.full((3,), 7, device=d)',
    'torch.histc(x, 8)',
    'torch.trapezoid(x)',
    'x.diff()',
    'x.cov()',
    'x.nansum()',
    'x.renorm(2, 0, 1.0)',
    'x.take(i)',
    'x.clone().index_copy_(0, torch.tensor([0, 2]).to(d), y[:2])',
    'x.clone().index_add_(0, i % 8, y)',
    'x.diagonal() + 1',
    'torch.tril(torch.ones(4, 4, device=d, dtype=torch.bool))',
]


def inputs(torch, device):
    """What OPERATORS' expressions use: the same values on any device."""

    generator = torch.Generator().manual_seed(0)

    def R(*shape):
        return torch.rand(*shape, generator=generator).to(device)

    def I(high, *shape):
        return torch.randint(0, high, shape, generator=generator).to(device)

    def rnn(kind):
        torch.manual_seed(1)
        return kind(16, 8, 2).to(device)(x[None])[0]

    x, y = R(8, 16) + 0.1, R(8, 16)
    return dict(
        torch=torch, F=torch.nn.functional, d=device, R=R, I=I, rnn=rnn,
        x=x, y=y, i=I(16, 8), im=R(2, 3, 16, 16), q=R(2, 4, 8, 16), s3=R(2, 3, 20),
        v=R(1, 2, 6, 6, 6), spd=x @ x.T + 9 * torch.eye(8, device=device),
    )


def tensors(value):
    return [value] if hasattr(value, "cpu") else [t for item in value for t in tensors(item)]


@pytest.mark.parametrize("operator", OPERATORS)
def test_operator_matches_cpu(torch, operator):
    expected = tensors(eval(operator, inputs(torch, "cpu")))
    actual = tensors(eval(operator, inputs(torch, "lupine")))
    assert all(tensor.device.type == "lupine" for tensor in actual)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-3, atol=1e-4, equal_nan=True)


def gpt(torch):
    nn = torch.nn

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens, self.positions = nn.Embedding(65, 64), nn.Embedding(32, 64)
            layer = nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Linear(64, 65)

        def forward(self, x):
            mask = nn.Transformer.generate_square_subsequent_mask(32, device=x.device)
            x = self.tokens(x) + self.positions(torch.arange(32, device=x.device))
            return self.head(self.blocks(x, mask=mask, is_causal=True))

    return GPT(), torch.randint(0, 65, (8, 32)), torch.randint(0, 65, (8, 32))


def cnn(torch):
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.SiLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3), nn.GroupNorm(4, 32), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 65),
    )
    return model, torch.rand(8, 3, 16, 16), torch.randint(0, 65, (8,))


@pytest.mark.parametrize("make", [gpt, cnn])
@pytest.mark.parametrize("dtype", [None, "bfloat16", "float16"])
@pytest.mark.parametrize(
    "optimizer, options",
    [
        ("AdamW", {}), ("AdamW", {"fused": True}), ("Adam", {"foreach": False}),
        ("SGD", {"momentum": 0.9}), ("RMSprop", {}),
    ],
)
def test_training_matches_cpu(torch, make, dtype, optimizer, options):
    def losses(device, dtype):
        torch.manual_seed(0)
        model, x, y = make(torch)
        model, x, y = model.to(device), x.to(device), y.to(device)
        step = getattr(torch.optim, optimizer)(model.parameters(), lr=1e-3, **options)
        scaler = torch.amp.GradScaler(device, enabled=dtype == "float16")
        result = []
        for _ in range(8):
            step.zero_grad()
            with torch.autocast(device, getattr(torch, dtype or "bfloat16"), enabled=bool(dtype)):
                output = model(x).flatten(0, -2)
                loss = torch.nn.functional.cross_entropy(output, y.flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(step)
            scaler.update()
            result.append(loss.item())
        return result

    expected, actual = losses("cpu", None), losses("lupine", dtype)
    assert expected[-1] < expected[0]
    assert actual == pytest.approx(expected, abs=0.05 if dtype else 0.01)


def test_errors_are_pytorch_exceptions(torch):
    x = torch.zeros(3, 4, device="lupine")
    for error, call in (
        (IndexError, lambda: x.sum(5)),
        (torch.OutOfMemoryError, lambda: torch.empty(1 << 45, device="lupine")),
        (RuntimeError, lambda: x @ x),
        (RuntimeError, lambda: x + torch.zeros(3, 4)),
        (torch.linalg.LinAlgError, lambda: torch.linalg.cholesky(x[:, :3])),
    ):
        with pytest.raises(error) as raised:
            call()
        assert raised.type is error


def test_overlapping_writes(torch):
    x, host = torch.arange(8.0, device="lupine"), torch.arange(8.0)
    x[1:] = x[:-1].clone()
    host[1:] = host[:-1].clone()
    assert torch.equal(x.cpu(), host)
    with pytest.raises(RuntimeError, match="more than one element"):
        x[:1].expand(4).add_(1)


def test_storage_lifetime_tracks_views(torch):
    baseline = torch.lupine.memory_allocated()
    x = torch.ones(1024, device="lupine")
    view = x[::2]
    assert torch.lupine.memory_allocated() == baseline + 4096
    del x
    assert torch.equal(view.cpu(), torch.ones(512))
    del view
    assert torch.lupine.memory_allocated() == baseline


def test_generators(torch):
    for draw in (
        lambda g: torch.randn(9, device="lupine", generator=g),
        lambda g: torch.randperm(9, device="lupine", generator=g),
        lambda g: torch.multinomial(torch.ones(9, device="lupine"), 4, generator=g),
    ):
        first = torch.Generator("lupine").manual_seed(5)
        second = torch.Generator("lupine").manual_seed(5)
        assert torch.equal(draw(first), draw(second))
        state = first.get_state()
        expected = draw(first)
        first.set_state(state)
        assert torch.equal(draw(first), expected)
    with pytest.raises(RuntimeError, match="contiguous"):
        first.set_state(torch.zeros(32, dtype=torch.uint8)[::2])
    torch.manual_seed(5)
    assert torch.lupine.initial_seed() == 5
    with torch.random.fork_rng(device_type="lupine"):
        expected = torch.rand(3, device="lupine")
    assert torch.equal(torch.rand(3, device="lupine"), expected)


def test_operators_follow_the_host_settings(torch):
    x = torch.tensor([1, 2], device="lupine")
    index = torch.zeros(2, dtype=torch.int64, device="lupine")
    try:
        torch.set_default_dtype(torch.float64)
        assert (x / 3).dtype == torch.float64
        torch.use_deterministic_algorithms(True)
        assert torch.empty(2, device="lupine").isnan().all()
        assert torch.zeros(1, device="lupine").resize_(9)[1:].isnan().all()
        with pytest.raises(RuntimeError, match="deterministic"):
            torch.zeros(2, device="lupine").put_(index, x.double(), accumulate=False)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.zeros(2, device="lupine").put_(index, x.double(), accumulate=False)
    finally:
        torch.use_deterministic_algorithms(False)
        torch.set_default_dtype(torch.float32)
    assert (x / 3).dtype == torch.float32
    q = torch.rand(1, 2, 4, 8, device="lupine")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        assert torch._fused_sdp_choice(q, q, q) == torch.nn.attention.SDPBackend.MATH.value


def test_unsigned_scalars(torch):
    x = torch.zeros(2, dtype=torch.uint64, device="lupine").fill_(2**63)
    assert x[0].item() == 2**63


def test_arguments_on_the_wrong_device(torch):
    x = torch.zeros(3, device="lupine")
    with pytest.raises(RuntimeError, match="storage"):
        torch.zeros(3).set_(x)
    with pytest.raises(RuntimeError, match="storage"):
        x.set_(torch.zeros(3))
    with pytest.raises(RuntimeError, match="of type"):
        x.set_(x.int())
    with pytest.raises(RuntimeError, match="invalid device"):
        torch.zeros(3, device="lupine:1")


def test_autocast_rejects_binary_cross_entropy(torch):
    x = torch.rand(3, device="lupine")
    with torch.autocast("lupine"), pytest.raises(RuntimeError, match="unsafe to autocast"):
        torch.nn.functional.binary_cross_entropy(x, x)


def test_checkpointing(torch):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout()).to("lupine")
    x = torch.rand(8, 4, device="lupine", requires_grad=True)
    for reentrant in (False, True):
        torch.utils.checkpoint.checkpoint(model, x, use_reentrant=reentrant).sum().backward()
    file = io.BytesIO()
    torch.save(model.state_dict(), file)
    file.seek(0)
    loaded = torch.load(file, map_location="lupine")
    assert loaded["0.weight"].device.type == "lupine"
    copy.deepcopy(model).load_state_dict(loaded)


def test_resize_to_the_same_shape(torch):
    x = torch.arange(12.0).reshape(3, 4).T
    y = x.contiguous().to("lupine").T.contiguous().T
    y.resize_(y.shape)
    assert torch.equal(y.cpu(), x)


def test_resized_storage(torch):
    x = torch.ones(4, 4, device="lupine")
    x.untyped_storage().resize_(0)
    assert x.untyped_storage().nbytes() == 0
    x.untyped_storage().resize_(64)
    assert x.fill_(2).sum().item() == 32


def test_device_queries(torch):
    device = torch.lupine.get_device_properties()
    assert device.name == torch.lupine.get_device_name() and device.name
    assert (device.major, device.minor) == torch.lupine.get_device_capability()
    free, total = torch.lupine.mem_get_info()
    assert 0 < free <= total == device.total_memory
    torch.lupine.empty_cache()
    torch.lupine.synchronize()


def test_second_derivatives(torch):
    x = torch.arange(3.0, device="lupine")
    hessian = torch.func.hessian(lambda v: (v**3).sum())(x)
    assert torch.equal(hessian.cpu(), torch.diag(6 * torch.arange(3.0)))


def test_inference_with_a_padding_mask(torch):
    layer = torch.nn.TransformerEncoderLayer(8, 2, batch_first=True)
    model = torch.nn.TransformerEncoder(layer, 1).eval()
    x, mask = torch.rand(2, 3, 8), torch.tensor([[False, False, True], [False] * 3])
    expected = model(x, src_key_padding_mask=mask)
    actual = model.to("lupine")(x.to("lupine"), src_key_padding_mask=mask.to("lupine"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-4)


def test_unsupported_tensors_are_explicit(torch):
    x = torch.eye(3, device="lupine")
    for convert in (torch.Tensor.to_sparse, lambda x: torch.quantize_per_tensor(x, 0.1, 0, torch.qint8)):
        with pytest.raises(NotImplementedError, match="lupine: aten::"):
            convert(x)
