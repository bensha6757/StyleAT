"""Training pairs: one positive pair per identity per epoch."""
import os
import random

from torch.utils.data import Dataset

from boundstyle.data import read_bgr, fr_transform


def read_train_list(path):
    """``relative/path.jpg label`` per line -> {label: [relative paths]} (in file order)."""
    id2paths = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                break
            rel, label = line.split(' ')
            id2paths.setdefault(int(label), []).append(rel)
    return id2paths


class TrainPairs(Dataset):
    """Each item is one identity: two of its images are sampled at random.

    The first image is the anchor (it is attacked and therefore needs a latent); the second is
    the positive and gets the training augmentation.  The identity list is padded with random
    repeats to a multiple of ``batch_size``.
    Returns ``(anchor, positive, anchor_relative_path, label)``.
    """

    def __init__(self, crops_root, train_list, batch_size=None):
        self.crops_root = crops_root
        self.id2paths = read_train_list(train_list)
        # Identity order = iteration order of a set built in file order (as in the original
        # implementation), so that a seeded shuffle yields the same batches.
        label_set = set()
        for label in self.id2paths:
            label_set.add(label)
        self.ids = list(label_set)
        if batch_size:
            extra = -len(self.ids) % batch_size
            self.ids += random.choices(self.ids, k=extra)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        label = self.ids[index]
        name1, name2 = random.sample(self.id2paths[label], 2)
        img1 = fr_transform(read_bgr(os.path.join(self.crops_root, name1)), apply_random_augmentations=False)
        img2 = fr_transform(read_bgr(os.path.join(self.crops_root, name2)), apply_random_augmentations=True)
        return img1, img2, name1, label
