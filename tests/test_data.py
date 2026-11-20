import os
import random

import cv2
import numpy as np
import pytest
import torch

from boundstyle.data import (parse_lfw_pairs, pair_key, image_name, to_fr_tensor, fr_transform, read_bgr,
                             PairsDataset, FR_MEAN, FR_STD)


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_parse_pairs_skips_header_and_handles_both_formats(tmp_path):
    f = write(tmp_path, 'pairs.txt', '10\t300\nA_B\t1\t12\nC\t3\tD_E\t104\n')
    assert parse_lfw_pairs(f) == [
        ('A_B/A_B_0001.jpg', 'A_B/A_B_0012.jpg', 1),
        ('C/C_0003.jpg', 'D_E/D_E_0104.jpg', 0),
    ]


def test_parse_pairs_first_line_is_always_skipped(tmp_path):
    # The LFW parser treats the first line as a header even if it looks like a pair.
    f = write(tmp_path, 'pairs.txt', 'X\t1\t2\nY\t1\t2\n')
    assert parse_lfw_pairs(f) == [('Y/Y_0001.jpg', 'Y/Y_0002.jpg', 1)]


def test_parse_pairs_stops_at_blank_line(tmp_path):
    f = write(tmp_path, 'pairs.txt', 'h\nA\t1\t2\n\nB\t1\t2\n')
    assert len(parse_lfw_pairs(f)) == 1


def test_parse_pairs_rejects_malformed_lines(tmp_path):
    f = write(tmp_path, 'pairs.txt', 'h\nA\t1\n')
    with pytest.raises(ValueError):
        parse_lfw_pairs(f)


def test_image_name_and_pair_key():
    assert image_name('John_Doe', 7) == 'John_Doe/John_Doe_0007.jpg'
    assert pair_key('A/A_0001.jpg', 'A/A_0002.jpg') == 'A_0001@A_0002.png'
    assert pair_key('A/A_0001.jpg', 'A/A_0002.jpg', ext='.jpg') == 'A_0001@A_0002.jpg'


def test_to_fr_tensor_normalisation():
    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0] = 255
    t = to_fr_tensor(img)
    assert t.shape == (3, 4, 4) and t.dtype == torch.float32
    assert torch.allclose(t[0], torch.full((4, 4), (255 - FR_MEAN) / FR_STD))
    assert torch.allclose(t[2], torch.full((4, 4), (0 - FR_MEAN) / FR_STD))


def test_fr_transform_without_augmentation_is_deterministic():
    img = np.random.RandomState(0).randint(0, 256, (112, 112, 3)).astype(np.uint8)
    assert torch.equal(fr_transform(img), to_fr_tensor(img))


def test_fr_transform_grayscale_branch_fills_channel_zero_only():
    random.seed(3)
    np.random.seed(3)
    img = np.random.randint(0, 256, (112, 112, 3)).astype(np.uint8)
    seen_gray = False
    for _ in range(200):
        t = fr_transform(img, apply_random_augmentations=True)
        assert t.shape == (3, 112, 112)
        if torch.all(t[1:] == 0):
            seen_gray = True
    assert seen_gray  # p(gray) = 0.2 per call


def test_read_bgr_roundtrip(tmp_path):
    img = np.random.RandomState(1).randint(0, 256, (8, 8, 3)).astype(np.uint8)
    p = str(tmp_path / 'x.png')
    cv2.imwrite(p, img)
    assert np.array_equal(read_bgr(p), img)


def test_pairs_dataset_items(tmp_path):
    for person, idx in [('A', 1), ('A', 2), ('B', 3)]:
        os.makedirs(tmp_path / 'crops' / person, exist_ok=True)
        cv2.imwrite(str(tmp_path / 'crops' / person / f'{person}_{idx:04d}.jpg'),
                    np.full((112, 112, 3), idx * 40, np.uint8))
    pairs = write(tmp_path, 'p.txt', '2\nA\t1\t2\nA\t1\tB\t3\n')
    ds = PairsDataset(str(tmp_path / 'crops'), pairs)
    assert len(ds) == 1  # negatives dropped
    img1, img2, key, name1 = ds[0]
    assert key == 'A_0001@A_0002.jpg' and name1 == 'A/A_0001.jpg'
    assert img1.shape == img2.shape == (3, 112, 112)
