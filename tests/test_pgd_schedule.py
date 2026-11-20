import math

import pytest
import torch

from styleat.pgd import pixel_pgd, PIXEL_MIN, PIXEL_MAX
from styleat.schedule import warmup_cosine_then_constant


class TinyFR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=4), torch.nn.Flatten(), torch.nn.LazyLinear(16))

    def forward(self, x):
        return self.net(x)


def test_pgd_stays_in_ball_and_pixel_range():
    model = TinyFR()
    x = torch.rand(4, 3, 32, 32) * (PIXEL_MAX - PIXEL_MIN) + PIXEL_MIN
    x[0] = PIXEL_MAX  # saturated image: clamping must win over the ball
    pos = torch.rand(4, 3, 32, 32)
    eps = 0.0941
    x_adv = pixel_pgd(model, x, pos, eps=eps, steps=2)
    assert x_adv.shape == x.shape and not x_adv.requires_grad
    assert (x_adv - x).abs().max() <= eps + 1e-6
    assert x_adv.min() >= PIXEL_MIN - 1e-6 and x_adv.max() <= PIXEL_MAX + 1e-6


def test_pgd_lowers_similarity_to_positive():
    model = TinyFR()
    torch.manual_seed(1)
    x = torch.rand(8, 3, 32, 32) * 0.5
    pos = x.clone()
    cos = lambda a: torch.nn.functional.cosine_similarity(model(a), model(pos)).mean().item()
    assert cos(pixel_pgd(model, x, pos, eps=0.2, steps=5)) < cos(x)


def test_pixel_range_matches_fr_normalisation():
    assert PIXEL_MIN == pytest.approx(-127.5 / 128) and PIXEL_MAX == pytest.approx(127.5 / 128)


def lrs(sched, opt, n):
    out = []
    for _ in range(n):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


def test_schedule_cosine_then_floor_without_warmup():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1e-3)
    T = 100
    seq = lrs(warmup_cosine_then_constant(opt, 0, T), opt, 250)
    assert seq[0] == pytest.approx(1e-3) and seq[1] == pytest.approx(1e-3)
    # The SequentialLR hand-over at milestone 0 delays the cosine by one step (as in the original
    # schedule): step t uses the cosine value of t - 1.
    for t in (10, 50, 90):
        expected = 1e-4 + (1e-3 - 1e-4) * (1 + math.cos(math.pi * (t - 1) / T)) / 2
        assert seq[t] == pytest.approx(expected, rel=1e-6)
    assert all(v == pytest.approx(1e-4) for v in seq[T + 1:])
    assert all(a >= b - 1e-12 for a, b in zip(seq, seq[1:]))  # non-increasing


def test_schedule_with_warmup_starts_at_a_third():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=3e-3)
    seq = lrs(warmup_cosine_then_constant(opt, 10, 50), opt, 12)
    assert seq[0] == pytest.approx(1e-3)
    assert seq[10] == pytest.approx(3e-3)
