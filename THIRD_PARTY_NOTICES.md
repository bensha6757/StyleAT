# Third-party code

License texts are in `third_party/licenses/`.

| Path | Origin | License |
|---|---|---|
| `third_party/torch_utils/`, `third_party/dnnlib/`, `third_party/stylegan3_editing/models/stylegan3/` | [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3) (via stylegan3-editing) | NVIDIA Source Code License for StyleGAN3, **non-commercial**: `NVIDIA_StyleGAN3_LICENSE.txt` |
| `third_party/stylegan3_editing/models/stylegan2/op/` (CUDA ops `fused_bias_act`, `upfirdn2d`) | [NVlabs/stylegan2](https://github.com/NVlabs/stylegan2) (via stylegan3-editing) | Nvidia Source Code License-NC, **non-commercial**: `NVIDIA_StyleGAN2_LICENSE.txt` |
| `third_party/stylegan3_editing/` (other files) | [yuval-alaluf/stylegan3-editing](https://github.com/yuval-alaluf/stylegan3-editing), with small local changes (image-list filtering, per-image latent saving, landmark-guided alignment) | MIT: `stylegan3-editing_LICENSE` |
| `boundstyle/inversion/alignment.py`, `boundstyle/inversion/projector.py`, `boundstyle/inversion/pti.py` | adapted from [danielroich/PTI](https://github.com/danielroich/PTI) (the projector is based on NVIDIA's StyleGAN2-ADA projector) | MIT: `PTI_LICENSE` (projector: NVIDIA Source Code License) |
| `third_party/facexzoo_sdk/`, `third_party/facexzoo_backbones/` | [JDAI-CV/FaceX-Zoo](https://github.com/JDAI-CV/FaceX-Zoo) (face_sdk and backbone definitions), with a differentiable (kornia) crop and imports rewritten to package form | Apache-2.0: `FaceX-Zoo_LICENSE` |

Released model weights:
* PTI-tuned generators are derived from NVIDIA's StyleGAN3 FFHQ model and fall under the NVIDIA Source Code License (non-commercial use only).
* StyleAT checkpoints are fine-tuned from FaceX-Zoo backbones.
