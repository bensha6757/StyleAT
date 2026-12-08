"""Pivotal Tuning (PTI) of a single generator for a whole set of images ("multi-id" PTI).

Port of PTI's ``MultiIDCoach`` (https://github.com/danielroich/PTI, MIT) as used for the paper:
the W+ pivots are fixed (pre-computed by ``scripts/optimize_latents.py``) and the generator is
fine-tuned with L2 + LPIPS(AlexNet) reconstruction losses; no locality regulariser.
One generator is tuned per data split (train / validation / test).
"""
import os
import time

import torch
from tqdm import tqdm

L2 = torch.nn.MSELoss(reduction='mean')


def _set_train(G):
    synth = G.synthesis.module if isinstance(G.synthesis, torch.nn.DataParallel) else G.synthesis
    synth.train()
    G.mapping.train()


def save_generator(G, path):
    """Save the tuned generator as a plain state dict (release format)."""
    synth = G.synthesis
    wrapped = isinstance(synth, torch.nn.DataParallel)
    if wrapped:
        G.synthesis = synth.module
    torch.save({'G_state_dict': {k: v.detach().cpu() for k, v in G.state_dict().items()}}, path)
    if wrapped:
        G.synthesis = synth


def run_pti(G, data_loader, load_pivots, out_dir, run_name, *, steps=350, lr=3e-4, l2_lambda=1.0,
            lpips_lambda=1.0, start_step=0, save_every=50, device='cuda'):
    """Fine-tune ``G`` on all images of ``data_loader``.

    Args:
        G: generator to tune (already on ``device``; its synthesis may be DataParallel-wrapped).
        data_loader: yields ``(names, images)`` with images in [-1, 1], [B, 3, 1024, 1024].
        load_pivots: callable ``names -> W+ tensor [B, 16, 512]``.
        steps: PTI steps. Passes over the data run for steps 1 .. steps-1; ``{run_name}_pti_{N}.pt`` (every
            ``save_every``) holds the generator after N passes, and the final ``{run_name}_pti_{steps}.pt`` after
            ``steps - 1`` passes.
    Checkpoints are written to ``{out_dir}/{run_name}_pti_{step}.pt``.
    """
    import lpips  # imported lazily: only needed for PTI

    lpips_loss = lpips.LPIPS(net='alex').to(device).eval()
    for p in G.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(G.parameters(), lr=lr)
    _set_train(G)
    os.makedirs(out_dir, exist_ok=True)

    start = time.time()
    for step in tqdm(range(start_step + 1, steps), desc='PTI steps'):
        for names, images in tqdm(data_loader, desc='batches', leave=False):
            w = load_pivots(names).to(device)
            real = images.to(device)
            fake = G.synthesis(w, noise_mode='const', force_fp32=True)
            loss = 0.0
            if l2_lambda > 0:
                loss = loss + L2(fake, real) * l2_lambda
            if lpips_lambda > 0:
                loss = loss + torch.squeeze(lpips_loss(fake, real)).mean() * lpips_lambda
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if save_every and step % save_every == 0:
            save_generator(G, os.path.join(out_dir, f'{run_name}_pti_{step}.pt'))
    final = os.path.join(out_dir, f'{run_name}_pti_{steps}.pt')
    save_generator(G, final)
    print(f'PTI took {time.time() - start:.0f}s; final generator: {final}')
    return final
