"""Reading / writing inverted latents (W+ pivots).

Latents live at ``{embeddings_dir}/{key}/{steps}_init_w.pt`` where ``key`` is either the image's
relative path without extension (``m.0107_f/2-FaceId-0_align``; needed when file names repeat
across identities, as in MS-Celeb-1M) or just its file stem (``Aaron_Peirsol_0001``; LFW and
VGG-Face, whose file names are unique).
"""
import os

import torch

DEFAULT_STEPS = 505


def image_stem(image_name):
    """``Person/Person_0001.jpg`` or ``Person_0001.jpg`` -> ``Person_0001``."""
    return os.path.splitext(os.path.basename(image_name))[0]


def latent_key(image_name, keep_subdirs=False):
    rel = os.path.splitext(image_name.replace('\\', '/'))[0]
    return rel if keep_subdirs else os.path.basename(rel)


def latent_path(embeddings_dir, key, steps=DEFAULT_STEPS):
    return os.path.join(embeddings_dir, key, f'{steps}_init_w.pt')


def load_latent(embeddings_dir, image_name, steps=DEFAULT_STEPS, filenames=None, keep_subdirs=False):
    """Load the [1, 16, 512] W+ pivot of an image; FileNotFoundError if missing.

    The latent folder is ``{embeddings_dir}/{key}`` with ``key`` the file stem (default; LFW and
    VGG-Face) or, with ``keep_subdirs=True``, the relative path without extension (MS-Celeb-1M,
    whose file names repeat across identities).  ``filenames`` overrides the file names tried
    inside that folder, in order (default: ``{steps}_init_w.pt``).
    """
    key = latent_key(image_name, keep_subdirs)
    if filenames is None:
        step_options = [steps] if steps == DEFAULT_STEPS else [steps, DEFAULT_STEPS]
        filenames = [f'{s}_init_w.pt' for s in step_options]
    for fname in filenames:
        path = os.path.join(embeddings_dir, key, fname)
        if os.path.isfile(path):
            return torch.load(path, map_location='cpu')
    raise FileNotFoundError(f'no latent for {image_name} under {os.path.join(embeddings_dir, key)}')


def save_latent(w, embeddings_dir, key, steps=DEFAULT_STEPS):
    path = latent_path(embeddings_dir, key, steps)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(w.detach().cpu().clone(), path)
    return path
