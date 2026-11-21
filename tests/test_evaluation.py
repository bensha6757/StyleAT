import torch

from boundstyle.evaluation import pair_features, resize


class _Recorder(torch.nn.Module):
    """Linear 'FR model' that records the batch sizes it is called with."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3 * 8 * 8, 16)
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return self.lin(x.flatten(1))


def test_pair_features_single_forward_pass():
    torch.manual_seed(0)
    model = _Recorder().eval()
    a, b = torch.randn(5, 3, 8, 8), torch.randn(5, 3, 8, 8)
    fa, fb = pair_features(model, a, b)
    assert model.calls == [10]  # both halves in ONE batch, as in the original evaluation
    ref = torch.nn.functional.normalize(model.lin(torch.cat((a, b)).flatten(1)), dim=1)
    assert torch.allclose(fa, ref[:5]) and torch.allclose(fb, ref[5:])


def test_resize_is_noop_at_target_size():
    x = torch.rand(2, 3, 112, 112)
    assert resize(x, 112) is x
    assert resize(x, 224).shape == (2, 3, 224, 224)
