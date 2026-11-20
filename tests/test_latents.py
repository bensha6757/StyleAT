import os

import pytest
import torch

from boundstyle.latents import latent_key, latent_path, load_latent, save_latent, image_stem


def test_keys():
    assert image_stem('P/P_0001.jpg') == 'P_0001'
    assert latent_key('P/P_0001.jpg') == 'P_0001'
    assert latent_key('m.01/2-FaceId-0_align.jpg', keep_subdirs=True) == 'm.01/2-FaceId-0_align'
    assert latent_key('m.01\\2.jpg', keep_subdirs=True) == 'm.01/2'


def test_save_and_load_stem(tmp_path):
    w = torch.randn(1, 16, 512)
    path = save_latent(w, str(tmp_path), 'P_0001')
    assert path == latent_path(str(tmp_path), 'P_0001') and path.endswith(os.path.join('P_0001', '505_init_w.pt'))
    assert torch.equal(load_latent(str(tmp_path), 'P/P_0001.jpg'), w)


def test_nested_keys_do_not_fall_back_to_stem(tmp_path):
    save_latent(torch.zeros(1, 16, 512), str(tmp_path), '2-FaceId-0_align', steps=150)  # other identity
    with pytest.raises(FileNotFoundError):
        load_latent(str(tmp_path), 'm.01/2-FaceId-0_align.jpg', steps=150, keep_subdirs=True)
    mine = torch.ones(1, 16, 512)
    save_latent(mine, str(tmp_path), 'm.01/2-FaceId-0_align', steps=150)
    assert torch.equal(load_latent(str(tmp_path), 'm.01/2-FaceId-0_align.jpg', steps=150, keep_subdirs=True), mine)


def test_filenames_are_tried_in_order(tmp_path):
    d = tmp_path / 'm.01' / 'x'
    d.mkdir(parents=True)
    a, b = torch.full((1, 16, 512), 1.0), torch.full((1, 16, 512), 2.0)
    torch.save(b, d / '505.pt')
    files = ['150_init_w.pt', '505.pt', '505_init_w.pt', '0.pt']
    assert torch.equal(load_latent(str(tmp_path), 'm.01/x.jpg', filenames=files, keep_subdirs=True), b)
    torch.save(a, d / '150_init_w.pt')
    assert torch.equal(load_latent(str(tmp_path), 'm.01/x.jpg', filenames=files, keep_subdirs=True), a)


def test_non_default_steps_fall_back_to_505(tmp_path):
    w = torch.randn(1, 16, 512)
    save_latent(w, str(tmp_path), 'P_0002')
    assert torch.equal(load_latent(str(tmp_path), 'P_0002.jpg', steps=150), w)


def test_missing_latent_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_latent(str(tmp_path), 'nope.jpg')
