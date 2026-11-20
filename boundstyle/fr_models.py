"""Face-recognition backbones (FaceX-Zoo definitions) and feature extraction."""
import torch
import torch.nn.functional as F

from boundstyle import paths

from facexzoo_backbones.backbone_def import BackboneFactory  # noqa: E402  (needs paths)

# Names used in the paper -> FaceX-Zoo backbone type in backbone_conf.yaml.
BACKBONE_TYPES = {
    'ResNet': 'ResNet',
    'RepVGG': 'RepVGG',
    'SwinTransformer': 'SwinTransformer',
    'LightCNN': 'LightCNN',
    'MobileFaceNet': 'MobileFaceNet',
    'MagFace': 'MobileFaceNet',
    'ArcFace': 'MobileFaceNet',
}


def input_size(model_name):
    return 224 if model_name == 'SwinTransformer' else 112


def load_fr_model(backbone_type, weights_path, backbone_conf=paths.BACKBONE_CONF, device='cuda'):
    """Build a FaceX-Zoo backbone and load weights saved as ``{'state_dict': ...}``.

    Keys may be bare, or prefixed with ``backbone.`` (FaceX-Zoo training) or ``module.``.
    Mirrors FaceX-Zoo's ``ModelLoader.load_model``: the model is wrapped in ``DataParallel``.
    """
    model = BackboneFactory(backbone_type, backbone_conf).get_backbone()
    ckpt = torch.load(weights_path, map_location='cpu')
    pretrained = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    state = model.state_dict()
    for k in state:
        for prefix in ('', 'backbone.', 'module.', 'module.backbone.'):
            if prefix + k in pretrained:
                state[k] = pretrained[prefix + k]
                break
        else:
            raise KeyError(f'{weights_path}: missing weights for {k!r}')
    model.load_state_dict(state)
    return torch.nn.DataParallel(model).to(device)


def extract_features(model, images, normalize=True):
    """Embed already-normalised images.  Puts the model in eval mode (BatchNorm uses running stats)."""
    model.eval()
    if images.dim() == 3:
        images = images.unsqueeze(0)
    feats = model(images)
    return F.normalize(feats) if normalize else feats
