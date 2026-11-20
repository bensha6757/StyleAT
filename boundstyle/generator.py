"""StyleGAN3 generators: the pretrained FFHQ model and PTI-tuned copies."""
import pickle

import torch

from boundstyle import paths  # noqa: F401  (torch_utils / dnnlib must be importable for SG3 pickles)


def _torch_load(path, **kw):
    try:
        return torch.load(path, weights_only=False, **kw)
    except TypeError:  # torch < 1.13
        return torch.load(path, **kw)


def _unwrap(G):
    while isinstance(G.synthesis, torch.nn.DataParallel):
        G.synthesis = G.synthesis.module
    return G


def load_sg3_generator(pkl_path, device='cuda'):
    """Load ``G_ema`` from an official StyleGAN3 network pickle (e.g. stylegan3-r-ffhq-1024x1024.pkl)."""
    with open(pkl_path, 'rb') as f:
        G = pickle.load(f)['G_ema']
    return G.to(device).eval().float()


def load_generator(path, sg3_pkl=None, device='cuda', requires_grad=False):
    """Load a PTI-tuned generator.

    Two formats are supported:
      * ``{'G_state_dict': ...}`` (release format, see ``scripts/convert_generator.py``):
        the architecture is rebuilt from ``sg3_pkl`` and the tuned weights are loaded into it.
      * a whole pickled generator module (as written by PTI with ``torch.save(G)``).
    """
    obj = _torch_load(path, map_location='cpu')
    if isinstance(obj, dict) and 'G_state_dict' in obj:
        if sg3_pkl is None:
            raise ValueError('sg3_pkl is required to load a state-dict generator')
        G = load_sg3_generator(sg3_pkl, device='cpu')
        G.load_state_dict(obj['G_state_dict'])
    else:
        G = _unwrap(obj)
    G = G.to(device).eval().float()
    for p in G.parameters():
        p.requires_grad_(requires_grad)
    return G


def maybe_parallel(G):
    """Wrap the synthesis network in DataParallel when several GPUs are visible."""
    if torch.cuda.device_count() > 1 and not isinstance(G.synthesis, torch.nn.DataParallel):
        G.synthesis = torch.nn.DataParallel(G.synthesis)
    return G


def synthesize(G, ws):
    """Render W+ codes.  Returns (uint8 HWC numpy RGB images, float CHW tensor in pixel units).

    Note: the [-1, 1] -> pixel mapping is ``x * 127.5 + 128`` (clamped to [0, 255]); this is
    exactly the mapping used to produce the paper's results, so it is kept as is.
    """
    img = G.synthesis(ws, noise_mode='const', force_fp32=True)
    np_imgs = (img.permute(0, 2, 3, 1) * 127.5 + 128.0).clamp(0, 255).to(torch.uint8).detach().cpu().numpy()
    torch_imgs = (img * 127.5 + 128.0).clamp(0, 255).to(torch.float32)
    return np_imgs, torch_imgs
