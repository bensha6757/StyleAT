"""StyleATTrainer.resume: weights/optimizer restored, next epoch, LR schedule continues as if uninterrupted."""
import os
from types import SimpleNamespace

import torch

from styleat.schedule import warmup_cosine_then_constant
from styleat.trainer import StyleATTrainer, make_val_set


def _setup(tmp_path, steps_per_epoch=5, anneal_epochs=3):
    model = torch.nn.DataParallel(torch.nn.Linear(4, 2))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    sched = warmup_cosine_then_constant(opt, 0, steps_per_epoch * anneal_epochs)
    return SimpleNamespace(model=model, optimizer=opt, scheduler=sched, loader=[None] * steps_per_epoch, accum=1,
                           cfg={'out_dir': str(tmp_path)}, best=0.0)


def test_resume_continues_schedule_and_epoch(tmp_path):
    steps, epochs_done = 5, 2
    run = _setup(tmp_path, steps)
    lrs = []
    for _ in range(steps * 4):  # an uninterrupted run
        lrs.append(run.optimizer.param_groups[0]['lr'])
        run.optimizer.step(); run.scheduler.step()

    first = _setup(tmp_path, steps)
    for _ in range(steps * epochs_done):
        first.optimizer.step(); first.scheduler.step()
    torch.save({'state_dict': first.model.module.state_dict(), 'optimizer': first.optimizer.state_dict(),
                'epoch': epochs_done - 1}, os.path.join(tmp_path, 'last_checkpoint.pt'))
    torch.save({'best_val_accuracy': 87.5}, os.path.join(tmp_path, 'best_checkpoint_lfw.pt'))

    resumed = _setup(tmp_path, steps)
    start = StyleATTrainer.resume(resumed, os.path.join(tmp_path, 'last_checkpoint.pt'))
    assert start == epochs_done
    assert resumed.best == 87.5
    assert torch.equal(resumed.model.module.weight, first.model.module.weight)
    assert resumed.optimizer.param_groups[0]['lr'] == lrs[steps * epochs_done]


def test_val_set_padded_to_batch_multiple(tmp_path):
    pairs = tmp_path / 'pairs.txt'
    pairs.write_text('5\n' + ''.join(f'P{i}\t1\t2\n' for i in range(5)))
    ds = make_val_set(str(tmp_path), str(pairs), batch_size=4)
    assert len(ds) == 8 and set(ds.pairs[5:]) <= set(ds.pairs[:5])
