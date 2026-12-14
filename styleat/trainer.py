"""StyleAT training loop (Alg. 1 of the paper).

Per mini-batch of positive pairs (x, x+):
  1. x_sem = BoundStyle(x)            T steps, ||delta||_2 <= beta in W, against the current model
  2. x_pix = PGD(x)                   L-inf, eps, ``pgd_steps`` steps, centred on the clean x
  3. L = l_clean * Triplet(x, x+) + l_sem * Triplet(x_sem, x+) + l_pix * Triplet(x_pix, x+)
     (cosine distance, margin 2.5, batch-hardest negatives)

Implementation notes:
  * The model is in ``eval()`` mode for all forward passes: BatchNorm statistics and dropout are
    frozen and only the weights are fine-tuned.
  * A batch in which a BoundStyle-generated face cannot be detected is skipped.
  * Every half epoch the model is validated: thresholds are re-calibrated on LFW (FPR 0.01) and
    BoundStyle (T=``val_attack_steps``) is run on held-out LFW pairs; ``last_checkpoint.pt`` is
    written before each validation and ``best_checkpoint_lfw.pt`` whenever robust accuracy improves
    (from the second epoch on).  ``Epoch_{e}.pt`` is written at the end of every epoch.
  * ``resume`` restores weights and optimizer state, fast-forwards the LR schedule and reads the best
    validation accuracy from ``best_checkpoint_lfw.pt``.  A checkpoint's ``epoch`` is the last epoch it
    has completed, so training continues with the epoch after it (a ``last_checkpoint.pt`` written in
    the middle of an epoch repeats that epoch from its start).
"""
import csv
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from boundstyle.attack import BoundStyleAttack, CropFailure
from boundstyle.data import PairsDataset
from boundstyle.evaluation import calibrate_thresholds, robust_similarities, accuracy_at, EVAL_LATENT_FILES
from boundstyle.face_crop import LandmarkDetector, TorchFaceCropper
from boundstyle.fr_models import load_fr_model, input_size
from boundstyle.generator import load_generator, maybe_parallel
from boundstyle.latents import load_latent
from styleat.data import TrainPairs
from styleat.losses import HardestNegativeTripletLoss
from styleat.pgd import pixel_pgd
from styleat.schedule import warmup_cosine_then_constant


def make_val_set(crops, pairs_file, batch_size):
    """Validation pairs, padded with random repeats to a multiple of the batch size (the repeats are
    included in the validation accuracy that selects the best checkpoint)."""
    ds = PairsDataset(crops, pairs_file)
    ds.pairs += random.choices(ds.pairs, k=-len(ds.pairs) % batch_size)
    return ds


def cos_accuracy(feats, n, threshold):
    sims = torch.nn.functional.cosine_similarity(feats[:n], feats[n:])
    return int((sims >= threshold).sum().item()), n


class StyleATTrainer:
    def __init__(self, cfg, device='cuda:0'):
        self.cfg = cfg
        self.device = torch.device(device)
        os.makedirs(cfg['out_dir'], exist_ok=True)
        self.model = load_fr_model(cfg['backbone'], cfg['init_weights'], device=self.device)
        size = input_size(cfg['backbone'])
        detector, cropper = LandmarkDetector(), TorchFaceCropper(size)

        self.train_gen = maybe_parallel(load_generator(cfg['train_generator'], sg3_pkl=cfg.get('sg3_pkl'),
                                                       device=self.device))
        a = cfg['attack']
        self.train_attack = BoundStyleAttack(self.model, self.train_gen, detector, cropper, beta=a['beta'],
                                             alpha=a['alpha'], steps=a['steps'], device=self.device)
        self.criterion = HardestNegativeTripletLoss(margin=cfg.get('triplet_margin', 2.5))

        n_gpu = max(1, torch.cuda.device_count())
        self.batch_size = cfg['batch_size_per_gpu'] * n_gpu
        self.train_set = TrainPairs(cfg['train_crops'], cfg['train_list'], batch_size=self.batch_size)
        workers = cfg.get('workers', 8)
        extra = dict(persistent_workers=True, prefetch_factor=4) if workers > 0 else {}
        self.loader = DataLoader(self.train_set, self.batch_size, shuffle=True, num_workers=workers,
                                 pin_memory=True, **extra)
        self.accum = cfg.get('grad_accumulation') or 1

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(params, lr=cfg['lr'], momentum=cfg['momentum'],
                                         weight_decay=cfg['weight_decay'])
        steps_per_epoch = len(self.loader) // self.accum
        anneal_epochs = cfg.get('anneal_epochs') or cfg['epochs']
        self.scheduler = warmup_cosine_then_constant(self.optimizer, cfg.get('warmup_steps', 0),
                                                     steps_per_epoch * anneal_epochs)

        self.val = None
        if cfg.get('validation'):
            v = cfg['validation']
            val_gen = maybe_parallel(load_generator(v['generator'], sg3_pkl=cfg.get('sg3_pkl'), device=self.device))
            val_attack = BoundStyleAttack(self.model, val_gen, detector, cropper, beta=a['beta'], alpha=a['alpha'],
                                          steps=v.get('attack_steps', 30), device=self.device)
            val_loader = DataLoader(make_val_set(v['crops'], v['pairs_file'], self.batch_size), self.batch_size,
                                    shuffle=False, num_workers=4)
            self.val = (val_attack, val_loader)
        self.thresholds = list(cfg.get('initial_thresholds', [0.163, 0.22]))
        self.best = 0.0
        self.log_path = os.path.join(cfg['out_dir'], 'train_log.csv')

    # ---------------------------------------------------------------- pieces
    def latents(self, names):
        files = self.cfg.get('train_latent_files')
        return torch.cat([load_latent(self.cfg['train_latents'], n, filenames=files, keep_subdirs=True)
                          for n in names]).to(self.device)

    def save(self, name, epoch, extra=None):
        state = {'state_dict': self.model.module.state_dict(), 'optimizer': self.optimizer.state_dict(),
                 'epoch': epoch}
        state.update(extra or {})
        torch.save(state, os.path.join(self.cfg['out_dir'], name))

    def validate(self):
        v = self.cfg['validation']
        th = calibrate_thresholds(self.model, v['lfw_pairs'], v['lfw_crops'], device=self.device)
        val_attack, val_loader = self.val
        size = input_size(self.cfg['backbone'])
        sims, excluded = robust_similarities(val_attack, val_loader, v['latents'],
                                             {'model': (self.model, size)}, device=self.device,
                                             latent_files=EVAL_LATENT_FILES)
        acc, n = accuracy_at(sims['model'], th[0]['threshold'])
        print(f'[val] robust accuracy @FPR {th[0]["fpr_threshold"]}: {acc:.2f}% on {n} pairs '
              f'({len(excluded)} excluded); thresholds {th[0]["threshold"]:.4f} / {th[1]["threshold"]:.4f}')
        return acc, th[0]['threshold'], th[1]['threshold']

    def train_step(self, img1, img2, names, labels):
        """One mini-batch.  Returns a dict of scalars, or None if the batch was skipped."""
        cfg, lam = self.cfg, self.cfg['loss_weights']
        try:
            adv, _ = self.train_attack(self.latents(names), img1, names)
        except (CropFailure, FileNotFoundError) as e:  # undetectable generated face, or missing latent
            print(f'skipping batch: {e}')
            return None
        self.model.eval()  # frozen BatchNorm / dropout (see module docstring)
        labels2 = torch.cat((labels, labels), 0).squeeze()
        n = img1.shape[0]

        adv_feats = self.model.forward(torch.cat((adv, img2), dim=0))
        loss_sem = self.criterion(adv_feats, labels2)
        clean_feats = self.model.forward(torch.cat((img1, img2), dim=0))
        loss_clean = self.criterion(clean_feats, labels2)
        x_pix = pixel_pgd(self.model, img1, img2, eps=cfg['pgd']['eps'], steps=cfg['pgd']['steps'])
        loss_pix = self.criterion(self.model.forward(torch.cat((x_pix, img2), dim=0)), labels2)

        loss = lam['clean'] * loss_clean + lam['sem'] * loss_sem + lam['pix'] * loss_pix
        (loss / self.accum).backward()
        with torch.no_grad():
            rob, _ = cos_accuracy(adv_feats, n, self.thresholds[0])
            ben, _ = cos_accuracy(clean_feats, n, self.thresholds[0])
        return {'loss': loss.item(), 'loss_clean': loss_clean.item(), 'loss_sem': loss_sem.item(),
                'loss_pix': loss_pix.item(), 'robust_acc': 100.0 * rob / n, 'benign_acc': 100.0 * ben / n}

    # ---------------------------------------------------------------- loop
    def resume(self, checkpoint_path):
        """Continue from a checkpoint written by this trainer (``Epoch_{e}.pt`` / ``last_checkpoint.pt``):
        weights and optimizer state are restored and training restarts after the last completed epoch, with
        the learning rate schedule fast-forwarded accordingly.  Returns the epoch to start from."""
        ck = torch.load(checkpoint_path, map_location='cpu')
        self.model.module.load_state_dict(ck['state_dict'])
        # the saved optimizer state carries the learning rate of the moment it was written; the (fresh)
        # scheduler computes each step from the current lr, so restore its starting lr before fast-forwarding
        lr0 = [g['lr'] for g in self.optimizer.param_groups]
        self.optimizer.load_state_dict(ck['optimizer'])
        for g, lr in zip(self.optimizer.param_groups, lr0):
            g['lr'] = lr
        start = ck['epoch'] + 1
        for _ in range(start * (len(self.loader) // self.accum)):
            self.scheduler.step()
        best = os.path.join(self.cfg['out_dir'], 'best_checkpoint_lfw.pt')
        if os.path.isfile(best):
            self.best = torch.load(best, map_location='cpu').get('best_val_accuracy', 0.0)
        print(f'resumed from {checkpoint_path}: starting at epoch {start}, best val accuracy {self.best:.2f}')
        if ck.get('iter', 0):
            print(f'note: this checkpoint was written at iteration {ck["iter"]} of epoch {start}, which is repeated '
                  f'from its start; resume from Epoch_{{e}}.pt to continue exactly')
        return start

    def fit(self, start_epoch=0):
        cfg = self.cfg
        eval_every = max(1, len(self.loader) // (2 * self.accum))
        log = open(self.log_path, 'a', newline='')
        writer = None
        for epoch in range(start_epoch, cfg['epochs']):
            self.optimizer.zero_grad()
            t0 = time.time()
            for it, (img1, img2, names, labels) in enumerate(self.loader):
                if self.val is not None and it % eval_every == 0:
                    if not (epoch == 0 and it == 0):
                        self.save('last_checkpoint.pt', epoch - 1, {'iter': it})  # epoch - 1: last completed
                    acc, th1, th2 = self.validate()
                    self.thresholds = [th1, th2]
                    if epoch != 0 and acc > self.best:
                        self.best = acc
                        self.save('best_checkpoint_lfw.pt', epoch, {'best_val_accuracy': acc})
                        print(f'new best LFW robust accuracy {acc:.2f}% (epoch {epoch}, iter {it})')
                img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
                stats = self.train_step(img1, img2, list(names), labels)
                if stats is None:
                    continue
                if (it + 1) % self.accum == 0 or it + 1 == len(self.loader):
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.scheduler.step()
                if it % cfg.get('print_freq', 10) == 0:
                    stats.update(epoch=epoch, iter=it, lr=self.optimizer.param_groups[0]['lr'])
                    if writer is None:
                        writer = csv.DictWriter(log, fieldnames=list(stats))
                        if log.tell() == 0:
                            writer.writeheader()
                    writer.writerow(stats)
                    log.flush()
                    print(f"epoch {epoch} iter {it}/{len(self.loader)} lr {stats['lr']:.2e} "
                          f"loss {stats['loss']:.4f} (clean {stats['loss_clean']:.4f}, sem {stats['loss_sem']:.4f}, "
                          f"pix {stats['loss_pix']:.4f}) robust {stats['robust_acc']:.1f}% "
                          f"benign {stats['benign_acc']:.1f}%")
            self.save(f'Epoch_{epoch}.pt', epoch)
            print(f'epoch {epoch} done in {(time.time() - t0) / 3600:.2f} h')
        log.close()
