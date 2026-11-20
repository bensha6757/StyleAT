"""Learning-rate schedule: (optional) linear warm-up, cosine annealing, then a constant floor."""
from torch.optim.lr_scheduler import SequentialLR, LinearLR, MultiStepLR, CosineAnnealingLR


def warmup_cosine_then_constant(optimizer, warmup_steps, anneal_steps, eta_min_factor=0.1):
    """Warm up linearly from lr/3 over ``warmup_steps`` (none if 0), anneal with a cosine to
    ``eta_min_factor * lr`` over ``anneal_steps`` optimizer steps, then stay at that floor.
    Step it once per optimizer step."""
    linear = LinearLR(optimizer, start_factor=1.0 if warmup_steps == 0 else 1.0 / 3, total_iters=warmup_steps)
    initial_lr = optimizer.param_groups[0]['initial_lr']
    cosine = CosineAnnealingLR(optimizer, T_max=anneal_steps, eta_min=eta_min_factor * initial_lr)
    floor = MultiStepLR(optimizer, milestones=[0], gamma=eta_min_factor)
    return SequentialLR(optimizer, schedulers=[linear, cosine, floor], milestones=[warmup_steps, anneal_steps])
