"""Load FaceX-Zoo face_sdk model pickles from the vendored package location.

The face_sdk ``.pkl`` files are whole pickled ``nn.Module`` objects whose class
references point at the original top-level module names (e.g. ``retinaface_def``
or ``models.network_def.retinaface_def``).  Here the network definitions live in
``facexzoo_sdk.models.network_def``, so we remap those references at load time.
"""
import pickle
import warnings

import torch

_NETWORK_DEF_MODULES = ('retinaface_def', 'mobilev3_pfld', 'mobilefacenet_def')
_TARGET_PKG = 'facexzoo_sdk.models.network_def'


def _remap(module):
    last = module.rsplit('.', 1)[-1]
    if last in _NETWORK_DEF_MODULES:
        return f'{_TARGET_PKG}.{last}'
    return module


class _RemapUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(_remap(module), name)


class _RemapPickleModule:
    Unpickler = _RemapUnpickler
    load = pickle.load
    dumps = pickle.dumps
    loads = pickle.loads


def load_pickled_module(path, map_location=None):
    kwargs = dict(pickle_module=_RemapPickleModule, map_location=map_location)
    with warnings.catch_warnings():
        # The pickles were written with an older torch; class-source drift warnings are harmless.
        warnings.simplefilter('ignore', torch.serialization.SourceChangeWarning)
        try:
            return torch.load(path, weights_only=False, **kwargs)
        except TypeError:  # torch < 1.13 has no ``weights_only``
            return torch.load(path, **kwargs)
