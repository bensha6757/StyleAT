"""Optimisation-based refinement of an encoder latent (W+), following StyleGAN2-ADA's projector.

Port of PTI's ``w_projector.project`` (https://github.com/danielroich/PTI, MIT), itself based on
NVIDIA's StyleGAN2-ADA projector.  Starting from the ReStyle-e4e code (``initial_ws``), it
minimises the LPIPS-VGG16 distance between ``G(w)`` and the aligned target image, with noise
buffer regularisation and a cosine learning-rate ramp.
"""
import numpy as np
import torch
import torch.nn.functional as F

from boundstyle import paths  # noqa: F401  (dnnlib)
import dnnlib  # noqa: E402

VGG16_URL = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/vgg16.pt'


def load_vgg16(device):
    with dnnlib.util.open_url(VGG16_URL) as f:
        return torch.jit.load(f).eval().to(device)


def _synthesis(G):
    return G.synthesis.module if hasattr(G.synthesis, 'module') else G.synthesis


def project(G, targets, vgg16, *, device, num_steps=505, w_avg_samples=600, initial_ws=None,
            initial_learning_rate=0.01, adam_lr=5e-3, initial_noise_factor=0.05, lr_rampdown_length=0.25,
            lr_rampup_length=0.05, noise_ramp_length=0.75, regularize_noise_weight=1e5):
    """Project targets ([N, 3, 1024, 1024], range [0, 255]) into W+.

    ``adam_lr`` is only the optimiser's nominal learning rate: as in the original projector,
    the actual learning rate is overwritten at every step by the ramp built on
    ``initial_learning_rate``.
    Returns W+ codes of shape [N, num_ws, w_dim].
    """
    assert targets.shape[1:] == (G.img_channels, G.img_resolution, G.img_resolution)

    z_samples = np.random.RandomState(123).randn(w_avg_samples, G.z_dim)
    w_samples = G.mapping(torch.from_numpy(z_samples).to(device), None)
    w_samples = w_samples[:, :1, :].cpu().numpy().astype(np.float32)
    w_avg = np.mean(w_samples, axis=0, keepdims=True)
    w_std = (np.sum((w_samples - w_avg) ** 2) / w_avg_samples) ** 0.5

    start_ws = initial_ws if initial_ws is not None else \
        torch.from_numpy(w_avg).to(device).repeat(targets.size(0), 1, 1)
    noise_bufs = {name: buf for name, buf in _synthesis(G).named_buffers() if 'noise_const' in name}

    target_images = targets.to(device).to(torch.float32)
    if target_images.shape[2] > 256:
        target_images = F.interpolate(target_images, size=(256, 256), mode='area')
    target_features = vgg16(target_images, resize_images=False, return_lpips=True)

    w_opt = torch.tensor(start_ws, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w_opt] + list(noise_bufs.values()), betas=(0.9, 0.999), lr=adam_lr)
    for buf in noise_bufs.values():
        buf[:] = torch.randn_like(buf)
        buf.requires_grad = True

    for step in range(num_steps):
        t = step / num_steps
        w_noise_scale = w_std * initial_noise_factor * max(0.0, 1.0 - t / noise_ramp_length) ** 2
        lr_ramp = min(1.0, (1.0 - t) / lr_rampdown_length)
        lr_ramp = 0.5 - 0.5 * np.cos(lr_ramp * np.pi)
        lr_ramp = lr_ramp * min(1.0, t / lr_rampup_length)
        for group in optimizer.param_groups:
            group['lr'] = initial_learning_rate * lr_ramp

        ws = w_opt + torch.randn_like(w_opt) * w_noise_scale
        if ws.shape[1] != G.mapping.num_ws:
            ws = ws.repeat([1, G.mapping.num_ws, 1])
        synth = G.synthesis(ws, noise_mode='const', force_fp32=True)
        synth = (synth + 1) * (255 / 2)
        if synth.shape[2] > 256:
            synth = F.interpolate(synth, size=(256, 256), mode='area')
        synth_features = vgg16(synth, resize_images=False, return_lpips=True)
        dist = (target_features - synth_features).square().sum()

        reg_loss = 0.0
        for v in noise_bufs.values():
            noise = v[None, None, :, :]
            while True:
                reg_loss += (noise * torch.roll(noise, shifts=1, dims=3)).mean() ** 2
                reg_loss += (noise * torch.roll(noise, shifts=1, dims=2)).mean() ** 2
                if noise.shape[2] <= 8:
                    break
                noise = F.avg_pool2d(noise, kernel_size=2)
        loss = dist + reg_loss * regularize_noise_weight

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for buf in noise_bufs.values():
                buf -= buf.mean()
                buf *= buf.square().mean().rsqrt()

    if w_opt.shape[1] != G.mapping.num_ws:
        w_opt = w_opt.repeat([1, G.mapping.num_ws, 1])
    return w_opt.detach()
