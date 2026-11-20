# BoundStyle & StyleAT

Official code for **"StyleAT: Defending Face Recognition Against Semantic Attacks"**, Ben Shapira, Roi Cohen, Shang-Tse Chen and Mahmood Sharif (BMVC 2026).

* **BoundStyle**: a tunable semantic attack on face recognition (FR). It edits a face by perturbing its
  inverted StyleGAN3 latent within an L2 ball of radius β, using gradients from the FR model.
* **StyleAT**: adversarial training of FR backbones with fast BoundStyle edits, plus pixel-space PGD on top
  of the edited images. *(Training code: see [StyleAT](#styleat-adversarial-training).)*

<p align="center"><i>x → invert (e4e + optimisation) → PTI-tuned G → G(l + δ), ‖δ‖₂ ≤ β → crop → F</i></p>

---

## 1. Installation

```bash
git clone <this repo> && cd boundstyle-styleat
conda create -n boundstyle python=3.9 -y && conda activate boundstyle
pip install -r requirements.txt
```

A CUDA toolkit (`nvcc`) and `ninja` are required: StyleGAN3 compiles its custom CUDA kernels the first time it runs
(they are cached in `~/.cache/torch_extensions`).
All scripts run from the repository root. No installation of the package itself is needed.

**Compiler compatibility.** CUDA ≤ 12.3 cannot compile against gcc 13 or glibc ≥ 2.38 (for example Ubuntu 24.04);
the build fails with `identifier "_Float32" is undefined`. If you hit this, point nvcc at an older gcc, for example one from conda-forge:
```bash
conda create -y -p ./gcc11 -c conda-forge gxx_linux-64=11
export NVCC_PREPEND_FLAGS="-ccbin $PWD/gcc11/bin/x86_64-conda-linux-gnu-g++"
```

## 2. Models and data

### Pretrained models: put them in `pretrained_models/`

| File | Used for | Source |
|---|---|---|
| `stylegan3-r-ffhq-1024x1024.pkl` | StyleGAN3 generator | [NVIDIA StyleGAN3](https://github.com/NVlabs/stylegan3) |
| `sg3-r-ffhq-1024.pt` | generator weights for the encoder | [stylegan3-editing](https://github.com/yuval-alaluf/stylegan3-editing) |
| `restyle_e4e_ffhq.pt` | ReStyle-e4e encoder (W+ initialisation) | [stylegan3-editing](https://github.com/yuval-alaluf/stylegan3-editing) |
| `shape_predictor_68_face_landmarks.dat` | dlib face alignment | [dlib](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) |

Face-recognition backbones come from the [FaceX-Zoo model zoo](https://github.com/JDAI-CV/FaceX-Zoo):
ResNet-152 (IR-SE), RepVGG-B1, Swin Transformer, LightCNN, MobileFaceNet, and MobileFaceNet with ArcFace and MagFace heads.

### Released artefacts (Zenodo: *link coming*)

| Artefact | Description |
|---|---|
| `styleat_resnet.pt`, `styleat_repvgg.pt` | StyleAT adversarially trained ResNet / RepVGG |
| `generators/{lfw_test,lfw_val,vggface_test,msceleb_train}.pt` | PTI-tuned StyleGAN3 generators, one per split |
| `latents/{lfw,vggface}/` | optimised W+ pivots for the evaluation images |

With these you can run the attack right away and skip steps 3.2–3.4 below.

### Datasets
* **LFW**: <http://vis-www.cs.umass.edu/lfw/> (raw images and `pairs.txt`, used to calibrate thresholds).
* **VGG-Face**: images of the identities listed in `data/vggface/test_pairs.txt`.

Evaluation pairs (positive pairs; identities that overlap with MS-Celeb-1M were removed) are in `data/`:
`data/lfw/test_pairs.txt` (216 pairs) and `data/vggface/test_pairs.txt` (156 pairs). The format is LFW's: one header line, then
`name<TAB>i<TAB>j`.

## 3. Pipeline

```
raw image ─┬─ 3.1 crop_faces.py ─────────────────────────────► FR crop (112 / 224 px)
           └─ 3.2 sg3_tool.py align + encode ─► e4e W+ (w_init)
                    3.3 optimize_latents.py ──► refined W+ pivot  ─┐
                    3.4 run_pti.py ───────────► PTI generator  ───┴─► 3.5 attack_eval.py
```

```bash
python scripts/make_image_lists.py data/lfw/test_pairs.txt work/lists/lfw
```

### 3.1 Face crops for the FR models
```bash
python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/lfw/all.txt --out_dir crops/lfw/112 --size 112
python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/lfw/all.txt --out_dir crops/lfw/224 --size 224  # Swin
```

### 3.2 StyleGAN3 alignment and ReStyle-e4e inversion (w_init)
```bash
python scripts/sg3_tool.py align --mode align --root_path datasets/lfw --paths_filepath work/lists/lfw/attacked.txt
python scripts/sg3_tool.py encode --data_path datasets/lfw_aligned_sg3 --output_path work/e4e/lfw \
    --checkpoint_path pretrained_models/restyle_e4e_ffhq.pt --paths_filepath work/lists/lfw/attacked.txt \
    --test_batch_size 16 --n_iters_per_batch 3 --save_images False --save_latents_separately True \
    --use_landmarks_transform False
```

### 3.3 Latent optimisation
Starting from w_init, the projector minimises the LPIPS distance to the dlib-aligned 1024 px image (505 steps):
```bash
python scripts/optimize_latents.py --images_root datasets/lfw --image_list work/lists/lfw/attacked.txt \
    --e4e_dir work/e4e/lfw --aligned_dir work/aligned/lfw --out_dir work/latents
```

### 3.4 Pivotal tuning (one generator per split)
```bash
python scripts/run_pti.py --aligned_dir work/aligned/lfw --latents_dir work/latents \
    --run_name lfw_test --out_dir work/generators --steps 350
```

### 3.5 Attack and evaluation
```bash
python scripts/attack_eval.py --target ResNet --target_weights models/Resnet152-irse.pt \
    --pairs_file data/lfw/test_pairs.txt --crops_root crops/lfw/112 \
    --latents_dir work/latents --generator work/generators/lfw_test_pti_350.pt \
    --beta 3.0 --steps 30 --out_dir results/lfw/ResNet/beta_3_0 --save_images
```
* `--beta` is the L2 budget in W space (the paper uses 1.0, 1.5, 2.0 and 3.0). `--alpha` (step size) defaults to β, and `--steps` is T.
* Robust accuracy is the TPR on positive pairs at the threshold for FPR 0.01 (and 0.001), taken from
  `data/thresholds.yaml` (calibrated on LFW `pairs.txt`; reproduce with `scripts/calibrate_thresholds.py`).
* For a StyleAT model, pass `--target StyleAT-ResNet --target_backbone ResNet --target_weights styleat_resnet.pt`.
* To measure transfer to other models, add `--eval SwinTransformer=models/swin.pt ...`. Use `--clean` for clean accuracy.
* Pairs whose edited image no longer contains a detectable face are excluded and listed in `excluded.txt`.
* To re-score saved adversarial images without re-running the attack, use `scripts/eval_saved_images.py`.

The attack starts from a random point in the β-ball, so separate runs give slightly different numbers. Pass `--seed` to make a run repeatable.

## StyleAT (adversarial training)

*Training code and configs for StyleAT are being added to this repository.*

## Citation
```bibtex
@inproceedings{shapira2026styleat,
  title     = {StyleAT: Defending Face Recognition Against Semantic Attacks},
  author    = {Shapira, Ben and Cohen, Roi and Chen, Shang-Tse and Sharif, Mahmood},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026}
}
```

## Acknowledgements and licenses
Our code is released under the MIT license (`LICENSE`). Third-party code in `third_party/` keeps its own license (see `THIRD_PARTY_NOTICES.md`):
[StyleGAN3](https://github.com/NVlabs/stylegan3) (NVIDIA Source Code License, non-commercial),
[stylegan3-editing](https://github.com/yuval-alaluf/stylegan3-editing) (MIT),
[PTI](https://github.com/danielroich/PTI) (MIT) and
[FaceX-Zoo](https://github.com/JDAI-CV/FaceX-Zoo) (Apache-2.0).
The released generators are fine-tuned from NVIDIA's StyleGAN3 FFHQ model and are therefore for non-commercial use only.
