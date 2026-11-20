"""Reading / writing inverted latents (W+ pivots)."""
import os

import torch

DEFAULT_STEPS = 505


def latent_path(embeddings_dir, image_stem, steps=DEFAULT_STEPS):
    """Optimised W+ pivot of ``image_stem`` (e.g. ``Aaron_Peirsol_0001``)."""
    return os.path.join(embeddings_dir, image_stem, f'{steps}_init_w.pt')


def image_stem(image_name):
    """``Person/Person_0001.jpg`` or ``Person_0001.jpg`` -> ``Person_0001``."""
    return os.path.splitext(os.path.basename(image_name))[0]


def load_latent(embeddings_dir, image_name, steps=DEFAULT_STEPS):
    """Load the [1, 16, 512] W+ pivot for an image; raises FileNotFoundError if missing."""
    stem = image_stem(image_name)
    candidates = [latent_path(embeddings_dir, stem, steps)]
    if steps != DEFAULT_STEPS:
        candidates.append(latent_path(embeddings_dir, stem, DEFAULT_STEPS))
    for path in candidates:
        if os.path.isfile(path):
            return torch.load(path, map_location='cpu')
    raise FileNotFoundError(f'no latent for {stem} under {embeddings_dir}')


def save_latent(w, embeddings_dir, image_stem_, steps=DEFAULT_STEPS):
    path = latent_path(embeddings_dir, image_stem_, steps)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(w.detach().cpu().clone(), path)
    return path
