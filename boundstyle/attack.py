"""BoundStyle: an L2-bounded semantic attack in StyleGAN3's W space.

Given an inverted latent ``l`` (W+, shape [B, 16, 512]) of a face image ``x``, BoundStyle
searches for a perturbation ``delta`` with ``||delta||_2 <= beta`` that minimises

    cos( F(C(G(l + delta))), F(x) )

where G is the (PTI-tuned) generator, C the face crop/alignment and F the face-recognition
model.  ``delta`` has shape [B, 1, 512] and is broadcast over all 16 style layers, i.e. the
edit lives in W.  (With ``random_init=False`` the search starts from ``delta = 0`` of the latent's
shape [B, 16, 512], so that variant edits each W+ layer separately.)  Optimisation (Alg. 1 in the paper):

    delta_0 ~ uniform radius in [0, beta] along a random unit direction
    repeat T times:
        g     = grad_delta cos(...)
        delta = delta - alpha * g / max|g|
        delta = beta * delta / ||delta||_2      if ||delta||_2 > beta
"""
import os
import time

import cv2
import torch
import torch.nn as nn
from PIL import Image

from boundstyle.data import to_fr_tensor, FR_MEAN, FR_STD
from boundstyle.face_crop import FaceNotDetected
from boundstyle.fr_models import extract_features
from boundstyle.generator import synthesize


class CropFailure(Exception):
    """Face detection failed on a generated image; ``index`` is its position in the batch."""

    def __init__(self, index, name, cause):
        super().__init__(f'crop failed for batch index {index} ({name}): {cause}')
        self.index = index
        self.name = name


class BoundStyleAttack:
    def __init__(self, fr_model, generator, landmark_detector, cropper, beta=3.0, alpha=3.0, steps=30,
                 random_init=True, w_dim=512, device='cuda', wall_clock_limit_s=None):
        self.fr_model = fr_model
        self.generator = generator
        self.landmarks = landmark_detector
        self.cropper = cropper
        self.beta = beta
        self.alpha = alpha
        self.steps = steps
        self.random_init = random_init
        self.w_dim = w_dim
        self.device = device
        self.wall_clock_limit_s = wall_clock_limit_s
        self.cos = nn.CosineSimilarity()

    # ------------------------------------------------------------------ helpers
    def render_and_crop(self, ws, names):
        """G(ws) -> cropped faces as a float tensor in pixel units [B, 3, S, S]."""
        np_imgs, torch_imgs = synthesize(self.generator, ws)
        crops = []
        for i, (np_img, t_img) in enumerate(zip(np_imgs, torch_imgs)):
            try:
                lms = self.landmarks(np_img, is_rgb=True)
            except FaceNotDetected as e:
                raise CropFailure(i, names[i], e) from e
            crops.append(self.cropper(t_img, lms))
        return torch.stack(crops)

    def features(self, images, already_normalized):
        if not already_normalized:
            images = (images - FR_MEAN) / FR_STD
        return extract_features(self.fr_model, images)

    def init_delta(self, latents):
        batch = latents.shape[0]
        if not self.random_init:
            return torch.zeros_like(latents, device=self.device)
        direction = torch.randn((batch, 1, self.w_dim))
        direction = direction / torch.norm(direction, p=2, dim=(1, 2), keepdim=True)
        magnitude = self.beta * torch.rand(batch, 1, 1)
        return (magnitude * direction).to(self.device)

    def _step(self, delta, latents, target_feats, names, step):
        delta.requires_grad_(True)
        crops = self.render_and_crop(latents + delta, names)
        loss = self.cos(self.features(crops, already_normalized=False), target_feats).mean()
        grad = torch.autograd.grad(loss, delta)[0]
        # L2 variant: scale the step by the largest gradient entry (over the whole batch).
        delta = delta.detach() - self.alpha * grad / torch.max(torch.abs(grad))
        norms = torch.norm(delta, dim=(1, 2), keepdim=True)
        mask = (norms > self.beta).view(-1)
        delta[mask] = self.beta * nn.functional.normalize(delta[mask], dim=(1, 2))
        return delta

    # ------------------------------------------------------------------ attack
    def __call__(self, latents, clean_images, names):
        """Attack a batch.

        Args:
            latents: W+ codes of the images to edit, [B, 16, 512].
            clean_images: the same faces, cropped and FR-normalised, [B, 3, S, S].
            names: identifiers used in error messages.
        Returns:
            (adv_images, delta): adversarial crops as FR-normalised tensors (re-quantised to
            uint8, i.e. exactly what would be saved to disk) and the final latent perturbation.
        Raises:
            CropFailure if no face is detected in a generated image.
        """
        start = time.perf_counter()
        target_feats = self.features(clean_images, already_normalized=True)
        delta = self.init_delta(latents)
        step = 0
        while True:
            if self.wall_clock_limit_s is not None:
                if time.perf_counter() - start >= self.wall_clock_limit_s:
                    break
            elif step >= self.steps:
                break
            delta = self._step(delta, latents, target_feats, names, step)
            step += 1

        with torch.no_grad():
            crops = self.render_and_crop(latents + delta, names)
        crops_u8 = crops.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()  # RGB
        adv = torch.stack([to_fr_tensor(cv2.cvtColor(c, cv2.COLOR_RGB2BGR)) for c in crops_u8]).to(self.device)
        self.last_crops_rgb = crops_u8
        return adv, delta.detach()

    def save_last(self, out_dir, file_names):
        """Save the crops of the last call as PNGs (RGB)."""
        os.makedirs(out_dir, exist_ok=True)
        for crop, fname in zip(self.last_crops_rgb, file_names):
            Image.fromarray(crop, mode='RGB').save(os.path.join(out_dir, fname))
