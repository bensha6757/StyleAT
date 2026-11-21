"""The shipped landmark files parse and cover the evaluation images."""
import importlib.util
import json
import os

import pytest

from boundstyle import paths
from boundstyle.data import parse_lfw_pairs

_spec = importlib.util.spec_from_file_location('crop_faces', os.path.join(paths.REPO_ROOT, 'scripts', 'crop_faces.py'))


def _load_landmarks_file(path):
    mod = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(mod)  # imports the FaceX-Zoo detector code (no weights are loaded)
    except ImportError as e:  # pragma: no cover
        pytest.skip(f'crop_faces imports unavailable: {e}')
    return mod.load_landmarks_file(path)


def _images(pairs_file):
    return {p for pair in parse_lfw_pairs(pairs_file) for p in pair[:2]}


@pytest.mark.parametrize('ds,pairs,size,missing_ok', [
    ('lfw', ['test_pairs.txt', 'val_pairs.txt'], 112, 0),
    ('lfw', ['test_pairs.txt', 'val_pairs.txt'], 224, 8),   # 8 paper crops whose landmarks were not kept
    ('vggface', ['test_pairs.txt'], 112, 0),
    ('vggface', ['test_pairs.txt'], 224, 0),
])
def test_landmark_files_cover_evaluation_images(ds, pairs, size, missing_ok):
    lms = _load_landmarks_file(os.path.join(paths.DATA_DIR, ds, f'landmarks_{size}.txt'))
    assert all(len(v) == 212 for v in lms.values())
    need = set().union(*[_images(os.path.join(paths.DATA_DIR, ds, p)) for p in pairs])
    assert len(need - set(lms)) == missing_ok


def test_vggface_subject_points_cover_test_images():
    pts = json.load(open(os.path.join(paths.DATA_DIR, 'vggface', 'subject_points.json')))
    need = _images(os.path.join(paths.DATA_DIR, 'vggface', 'test_pairs.txt'))
    assert need <= set(pts)
