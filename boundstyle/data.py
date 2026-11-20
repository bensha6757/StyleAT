"""Pairs files, image loading and preprocessing for face-recognition models."""
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

FR_MEAN = 127.5
FR_STD = 128.0


def image_name(person, index):
    return f'{person}/{person}_{str(index).zfill(4)}.jpg'


def parse_lfw_pairs(pairs_file):
    """Parse an LFW-format pairs file (the first line is a header and is skipped).

    Lines are ``name<TAB>i<TAB>j`` (positive pair) or ``name1<TAB>i<TAB>name2<TAB>j``
    (negative pair).  Returns a list of ``(image1, image2, label)``.
    """
    pairs = []
    with open(pairs_file) as f:
        lines = f.read().splitlines()[1:]
    for line in lines:
        line = line.strip()
        if not line:
            break
        parts = line.split('\t')
        if len(parts) == 3:
            pairs.append((image_name(parts[0], parts[1]), image_name(parts[0], parts[2]), 1))
        elif len(parts) == 4:
            pairs.append((image_name(parts[0], parts[1]), image_name(parts[2], parts[3]), 0))
        else:
            raise ValueError(f'Bad line in {pairs_file}: {line!r}')
    return pairs


def read_bgr(path):
    """Read an image as BGR uint8 (works with non-ASCII paths)."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def to_fr_tensor(image_bgr, normalize=True):
    """HWC BGR uint8 -> CHW float tensor, normalised as (x - 127.5) / 128 (FaceX-Zoo convention)."""
    image = image_bgr.transpose((2, 0, 1))
    if normalize:
        image = (image - FR_MEAN) / FR_STD
    return torch.from_numpy(image.astype(np.float32))


def augment(image):
    """Training-time augmentation (random crop, flip, grayscale, rotation), as used by StyleAT."""
    img_size = image.shape[0]
    if random.random() > 0.5:
        crop_size = 9
        x1 = np.random.randint(0, crop_size, size=1)[0]
        y1 = np.random.randint(0, crop_size, size=1)[0]
        x2 = np.random.randint(img_size - crop_size, img_size, size=1)[0]
        y2 = np.random.randint(img_size - crop_size, img_size, size=1)[0]
        image = cv2.resize(image[x1:x2, y1:y2], (img_size, img_size))
    if random.random() > 0.5:
        image = cv2.flip(image, 1)
    if random.random() > 0.8:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if random.random() > 0.5:
        theta = random.randint(-10, 10) * np.pi / 180
        m = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0]], dtype=np.float32)
        image = cv2.warpAffine(image, m, (img_size, img_size))
    return image


def fr_transform(image_bgr, apply_random_augmentations=False, normalize=True):
    if apply_random_augmentations:
        image_bgr = augment(image_bgr)
    if image_bgr.ndim == 2:  # grayscale after augmentation: replicate into channel 0 only (as in training)
        img_size = image_bgr.shape[0]
        out = np.zeros([3, img_size, img_size], np.float32)
        out[0] = (image_bgr - FR_MEAN) / FR_STD
        return torch.from_numpy(out)
    return to_fr_tensor(image_bgr, normalize=normalize)


def pair_key(image1, image2, ext='.png'):
    """``A/A_0001.jpg``, ``A/A_0002.jpg`` -> ``A_0001@A_0002.png`` (file name of a saved attacked image)."""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    return f'{stem(image1)}@{stem(image2)}{ext}'


class PairsDataset(Dataset):
    """Positive pairs for attack evaluation.

    Returns ``(image1, image2, key, image1_name)`` where ``image1`` is the image that gets
    attacked (its latent is perturbed) and ``image2`` is the clean reference.
    """

    def __init__(self, crops_root, pairs_file, positives_only=True):
        self.crops_root = crops_root
        pairs = parse_lfw_pairs(pairs_file)
        self.pairs = [p for p in pairs if p[2] == 1] if positives_only else pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        name1, name2, _ = self.pairs[index]
        img1 = fr_transform(read_bgr(os.path.join(self.crops_root, name1)))
        img2 = fr_transform(read_bgr(os.path.join(self.crops_root, name2)))
        return img1, img2, pair_key(name1, name2, ext='.jpg'), name1
