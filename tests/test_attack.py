"""BoundStyle optimisation logic on toy components (no StyleGAN / face models needed)."""
import pytest
import torch
import torch.nn.functional as F

from boundstyle.attack import BoundStyleAttack, CropFailure
from boundstyle.face_crop import FaceNotDetected
from boundstyle.fr_models import extract_features

W_DIM = 512


class FakeSynthesis(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.proj = torch.nn.Parameter(torch.randn(W_DIM, 3 * 16 * 16, generator=g) * 0.05, requires_grad=False)

    def forward(self, ws, noise_mode='const', force_fp32=True):
        return torch.tanh(ws.mean(1) @ self.proj).view(-1, 3, 16, 16)


class FakeG:
    def __init__(self):
        self.synthesis = FakeSynthesis()


class FakeLandmarks:
    def __init__(self, fail_index=None):
        self.calls, self.fail_index = 0, fail_index

    def __call__(self, image, is_rgb=True):
        i = self.calls
        self.calls += 1
        if self.fail_index is not None and i == self.fail_index:
            raise FaceNotDetected('no face')
        return [0.0] * 212


def fake_cropper(image_chw, landmarks):
    return F.interpolate(image_chw.unsqueeze(0), size=(8, 8), mode='bilinear', align_corners=False)[0]


class TinyFR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.fc = torch.nn.Linear(3 * 8 * 8, 16)

    def forward(self, x):
        return self.fc(x.flatten(1))


def make_attack(steps=3, beta=1.5, alpha=1.5, random_init=True, landmarks=None):
    return BoundStyleAttack(TinyFR(), FakeG(), landmarks or FakeLandmarks(), fake_cropper, beta=beta, alpha=alpha,
                            steps=steps, random_init=random_init, device='cpu')


def inputs(b=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    lat = torch.randn(b, 16, W_DIM, generator=g)
    clean = torch.randn(b, 3, 8, 8, generator=g)
    return lat, clean, [f'img{i}.jpg' for i in range(b)]


def test_delta_shape_and_l2_bound():
    atk = make_attack(steps=5, beta=1.5)
    lat, clean, names = inputs()
    torch.manual_seed(0)
    adv, delta = atk(lat, clean, names)
    assert delta.shape == (3, 1, W_DIM)  # edit lives in W, broadcast to all W+ layers
    assert (delta.flatten(1).norm(dim=1) <= 1.5 + 1e-5).all()
    assert adv.shape == (3, 3, 8, 8)


def test_random_init_is_inside_the_ball_and_zero_init_is_zero():
    lat, clean, names = inputs()
    torch.manual_seed(0)
    _, d = make_attack(steps=0, beta=2.0)(lat, clean, names)
    norms = d.flatten(1).norm(dim=1)
    assert (norms <= 2.0 + 1e-6).all() and (norms > 0).all()
    _, d0 = make_attack(steps=0, random_init=False)(lat, clean, names)
    assert d0.shape == lat.shape  # zero start spans all W+ layers
    assert torch.equal(d0, torch.zeros_like(d0))


def test_single_step_matches_manual_update():
    beta, alpha = 1.0, 0.7
    atk = make_attack(steps=1, beta=beta, alpha=alpha)
    lat, clean, names = inputs()
    torch.manual_seed(5)
    _, delta = atk(lat, clean, names)

    torch.manual_seed(5)
    direction = torch.randn((3, 1, W_DIM))
    direction = direction / torch.norm(direction, p=2, dim=(1, 2), keepdim=True)
    d0 = (beta * torch.rand(3, 1, 1)) * direction
    d0.requires_grad_(True)
    img = (atk.generator.synthesis(lat + d0) * 127.5 + 128.0).clamp(0, 255)
    crops = torch.stack([fake_cropper(i, None) for i in img])
    feats = extract_features(atk.fr_model, (crops - 127.5) / 128.0)
    target = extract_features(atk.fr_model, clean)
    loss = F.cosine_similarity(feats, target).mean()
    g = torch.autograd.grad(loss, d0)[0]
    d1 = d0.detach() - alpha * g / g.abs().max()           # normalised by the max over the whole batch
    over = d1.flatten(1).norm(dim=1) > beta
    d1[over] = beta * F.normalize(d1[over], dim=(1, 2))
    assert torch.allclose(delta, d1, atol=1e-6)


def test_attack_lowers_similarity_to_clean_image():
    lat, clean, names = inputs(seed=1)
    no_attack, _ = make_attack(steps=0, random_init=False)(lat, clean, names)
    atk = make_attack(steps=10, beta=3.0, alpha=3.0)
    torch.manual_seed(0)
    adv, _ = atk(lat, clean, names)
    target = extract_features(atk.fr_model, clean)
    sim = lambda x: F.cosine_similarity(extract_features(atk.fr_model, x), target).mean().item()
    assert sim(adv) < sim(no_attack)


def test_adversarial_images_are_quantised_to_uint8():
    atk = make_attack(steps=2)
    lat, clean, names = inputs()
    torch.manual_seed(0)
    adv, _ = atk(lat, clean, names)
    pixels = adv * 128.0 + 127.5
    assert torch.allclose(pixels, pixels.round(), atol=1e-4)
    assert atk.last_crops_rgb.dtype.name == 'uint8' and atk.last_crops_rgb.shape == (3, 8, 8, 3)


def test_crop_failure_reports_batch_index():
    atk = make_attack(steps=1, landmarks=FakeLandmarks(fail_index=1))
    lat, clean, names = inputs()
    with pytest.raises(CropFailure) as e:
        atk(lat, clean, names)
    assert e.value.index == 1 and e.value.name == 'img1.jpg'


def test_attack_batch_drops_failing_pairs():
    from boundstyle.evaluation import attack_batch

    lat, clean, names = inputs(b=3)
    calls = {'n': 0}

    class Atk:
        device = 'cpu'

        def __call__(self, latents, images, nm):
            calls['n'] += 1
            if 'img1.jpg' in nm:
                raise CropFailure(nm.index('img1.jpg'), 'img1.jpg', 'no face')
            return images.clone(), None

    keep, adv, excluded = attack_batch(Atk(), lambda n: lat[:1], clean, names, ['k0', 'k1', 'k2'])
    assert keep == [0, 2] and excluded == ['k1'] and adv.shape[0] == 2 and calls['n'] == 2
