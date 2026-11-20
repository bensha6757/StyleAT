"""Make the vendored third-party code importable.

``third_party/`` holds:
  * ``torch_utils`` / ``dnnlib``  - StyleGAN3 runtime.  They must be importable as
    *top-level* modules because StyleGAN3 network pickles (and PTI-tuned generator
    pickles) reference them by those names.
  * ``facexzoo_sdk``              - FaceX-Zoo face detection / landmark models.
  * ``facexzoo_backbones``        - FaceX-Zoo face-recognition backbones.
  * ``stylegan3_editing``         - ReStyle-e4e encoder + SG3 face alignment.  It uses
    generic top-level package names (``utils``, ``models``, ...), so it is only put
    on ``sys.path`` by the preprocessing scripts that need it (see
    :func:`add_stylegan3_editing`).
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY = os.path.join(REPO_ROOT, 'third_party')
STYLEGAN3_EDITING = os.path.join(THIRD_PARTY, 'stylegan3_editing')
FACEXZOO_SDK_MODELS = os.path.join(THIRD_PARTY, 'facexzoo_sdk', 'models')
FACEXZOO_SDK_CONF = os.path.join(THIRD_PARTY, 'facexzoo_sdk', 'config', 'model_conf.yaml')
BACKBONE_CONF = os.path.join(THIRD_PARTY, 'facexzoo_backbones', 'backbone_conf.yaml')
DATA_DIR = os.path.join(REPO_ROOT, 'data')


def _prepend(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def add_third_party():
    _prepend(THIRD_PARTY)


def add_stylegan3_editing():
    add_third_party()
    _prepend(STYLEGAN3_EDITING)


add_third_party()
