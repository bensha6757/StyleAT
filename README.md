# BoundStyle & StyleAT

Official code for **"StyleAT: Defending Face Recognition Against Semantic Attacks"**, Ben Shapira, Roi Cohen, Shang-Tse Chen and Mahmood Sharif (BMVC 2026). Paper: [arXiv:2609.23596](https://arxiv.org/abs/2609.23596).

* **BoundStyle**: a tunable semantic attack on face recognition (FR). It edits a face by perturbing its
  inverted StyleGAN3 latent within an L2 ball of radius β, using gradients from the FR model.
* **StyleAT**: adversarial training of FR backbones against fast BoundStyle edits and pixel-space PGD
  (see [§4](#4-styleat-adversarial-training)).

<p align="center"><i>x → invert (e4e + optimisation) → PTI-tuned G → G(l + δ), ‖δ‖₂ ≤ β → crop → F</i></p>

---

## 1. Installation

```bash
git clone https://github.com/bensha6757/StyleAT.git && cd StyleAT
conda create -n boundstyle python=3.9 -y && conda activate boundstyle
pip install -r requirements.txt
```

A CUDA toolkit (`nvcc`) and `ninja` are required: StyleGAN3 compiles its custom CUDA kernels the first time it runs
(PyTorch caches the build in your home directory, under `~/.cache/torch_extensions`; set `TORCH_EXTENSIONS_DIR` to change it).
All scripts run from the repository root. No installation of the package itself is needed.

**Compiler compatibility.** CUDA ≤ 12.3 does not support gcc 13, the default on Ubuntu 24.04; the build stops with
`unsupported GNU version! gcc versions later than 12 are not supported`. If you hit this, point nvcc at an older gcc,
for example one from conda-forge:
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

Face-recognition backbones come from the [FaceX-Zoo model zoo](https://github.com/JDAI-CV/FaceX-Zoo). The commands
below assume this layout (`--target_backbone` / `NAME:TYPE` give the FaceX-Zoo backbone type when the name differs):

| Model (`--target`) | Backbone type | File |
|---|---|---|
| ResNet | ResNet | `models/Resnet152/Resnet152-irse.pt` |
| RepVGG | RepVGG | `models/RepVGG_B1/RepVGG_B1.pt` |
| SwinTransformer | SwinTransformer | `models/SwinTransformer/swin_transformer_ep17.pt` |
| LightCNN | LightCNN | `models/LightCNN/LightCNN.pt` |
| MobileFaceNet | MobileFaceNet | `models/MobileFaceNet/MobileFaceNet.pt` |
| MagFace | MobileFaceNet | `models/MagFace/magface_Epoch_17.pt` |
| ArcFace | MobileFaceNet | `models/ArcFace/ArcFace_Epoch_17.pt` |

Two further weights are downloaded automatically on first use: the VGG16 LPIPS network used by the projector (§3.3,
from NVIDIA's StyleGAN2-ADA release, cached in `~/.cache/dnnlib`) and AlexNet for PTI's LPIPS loss (§3.4, via torchvision).

### Released artefacts ([Zenodo, DOI 10.5281/zenodo.24416325](https://doi.org/10.5281/zenodo.24416325))

Zenodo stores the files without folders. This snippet downloads them into the layout the scripts and configs expect,
checks them, and extracts the latents:
```bash
Z=https://zenodo.org/records/24416325/files
mkdir -p release/checkpoints release/generators
for f in styleat_resnet styleat_repvgg; do wget -nc -O release/checkpoints/$f.pt "$Z/$f.pt?download=1"; done
for f in lfw_test vggface_test lfw_val msceleb_train; do wget -nc -O release/generators/$f.pt "$Z/$f.pt?download=1"; done
for f in latents_lfw.tar.gz latents_vggface.tar.gz SHA256SUMS LICENSE.txt; do wget -nc -O release/$f "$Z/$f?download=1"; done
(cd release && sha256sum -c SHA256SUMS)
tar -xzf release/latents_lfw.tar.gz -C release && tar -xzf release/latents_vggface.tar.gz -C release
```

| File | Size | Description |
|---|---|---|
| `checkpoints/styleat_resnet.pt` | 272 MB | StyleAT ResNet-152 (IR-SE) |
| `checkpoints/styleat_repvgg.pt` | 408 MB | StyleAT RepVGG-B1 |
| `generators/lfw_test.pt`, `generators/vggface_test.pt` | 58 MB each | PTI-tuned StyleGAN3 for the evaluation images |
| `generators/lfw_val.pt`, `generators/msceleb_train.pt` | 58 MB each | PTI-tuned StyleGAN3 for StyleAT's validation and training images |
| `latents_lfw.tar.gz`, `latents_vggface.tar.gz` | 19 MB, 5 MB | optimised W+ latents of the attacked LFW (test + validation) and VGG-Face images |

The generators are stored as weights only; `--sg3_pkl` (NVIDIA's `stylegan3-r-ffhq-1024x1024.pkl`) supplies the architecture.
With these files, only face cropping (§3.1) is needed before attacking (§3.5):
```bash
python scripts/attack_eval.py --dataset lfw --target StyleAT-RepVGG --target_backbone RepVGG \
    --target_weights release/checkpoints/styleat_repvgg.pt --crops_root crops/lfw/112 \
    --beta 1.0 --out_dir results/lfw/StyleAT-RepVGG/beta_1_0
```
`--dataset lfw` (or `vggface`) selects that set's pairs file, released latents and released generator, i.e. the defaults of
`--pairs_file`, `--latents_dir` and `--generator`.

### Datasets
* **LFW**: <http://vis-www.cs.umass.edu/lfw/> (raw images in `datasets/lfw/<Person>/`, and `pairs.txt` in `datasets/lfw/`,
  used to calibrate thresholds).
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
python scripts/make_image_lists.py data/vggface/test_pairs.txt work/lists/vggface
```

### 3.1 Face crops for the FR models
```bash
python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/lfw/all.txt --out_dir crops/lfw/112 --size 112 \
    --landmarks_file data/lfw/landmarks_112.txt
python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/lfw/all.txt --out_dir crops/lfw/224 --size 224 \
    --landmarks_file data/lfw/landmarks_224.txt   # SwinTransformer
python scripts/crop_faces.py --images_root datasets/vggface --image_list work/lists/vggface/all.txt --out_dir crops/vggface/112 \
    --size 112 --landmarks_file data/vggface/landmarks_112.txt --landmarks_json data/vggface/subject_points.json
python scripts/crop_faces.py --images_root datasets/vggface --image_list work/lists/vggface/all.txt --out_dir crops/vggface/224 \
    --size 224 --landmarks_file data/vggface/landmarks_224.txt --landmarks_json data/vggface/subject_points.json
```
`data/{lfw,vggface}/landmarks_{112,224}.txt` hold the 106-point landmarks the paper's crops were made with (LFW test and
validation images, VGG-Face test images); with them the crops are identical to the paper's. Images not listed (8 LFW
images at 224 px) fall back to detection (RetinaFace + PFLD, the face nearest the image centre). For VGG-Face,
`--landmarks_json` makes detection pick the right person in multi-face photos.

Threshold calibration (`scripts/calibrate_thresholds.py`) and StyleAT validation (§4) also need 112 px crops of every image in
LFW's `pairs.txt` and of the validation pairs. They go into the same folder:
```bash
python scripts/make_image_lists.py datasets/lfw/pairs.txt work/lists/lfw_calib
python scripts/make_image_lists.py data/lfw/val_pairs.txt work/lists/lfw_val
for l in lfw_calib lfw_val; do
  python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/$l/all.txt --out_dir crops/lfw/112 --size 112 \
      --landmarks_file data/lfw/landmarks_112.txt
done
```
Most `pairs.txt` images are not in the landmarks file and are cropped by detection; the thresholds calibrated this way agree
with `data/thresholds.yaml` to within 1e-4.

### 3.2 StyleGAN3 alignment and ReStyle-e4e inversion (w_init)
```bash
python scripts/sg3_tool.py align --mode align --root_path datasets/lfw --paths_filepath work/lists/lfw/attacked.txt
python scripts/sg3_tool.py encode --data_path datasets/lfw_aligned_sg3 --output_path work/e4e/lfw \
    --checkpoint_path pretrained_models/restyle_e4e_ffhq.pt --paths_filepath work/lists/lfw/attacked.txt \
    --test_batch_size 16 --n_iters_per_batch 3 --save_images False --save_latents_separately True \
    --use_landmarks_transform False
```
For VGG-Face add `--lms_json_file_path data/vggface/subject_points.json` to `align`.

### 3.3 Latent optimisation
Starting from w_init, the projector minimises the LPIPS distance to the dlib-aligned 1024 px image (505 steps):
```bash
python scripts/optimize_latents.py --images_root datasets/lfw --image_list work/lists/lfw/attacked.txt \
    --e4e_dir work/e4e/lfw --aligned_dir work/aligned/lfw --out_dir work/latents
```
For VGG-Face add `--landmarks_json data/vggface/subject_points.json`.

### 3.4 Pivotal tuning (one generator per split)
```bash
python scripts/run_pti.py --aligned_dir work/aligned/lfw --latents_dir work/latents \
    --run_name lfw_test --out_dir work/generators --steps 350
```
`--latent_steps` (default 505) must match the `--steps` used in §3.3. `--batch_size` is per GPU. The released generators
were tuned on 8 GPUs with `--batch_size 3` (VGG-Face: 6), and the effective batch changes the result. A checkpoint `{run_name}_pti_{N}.pt` saved with `--save_every` holds the generator
after N passes over the data; the final one, `_pti_{steps}.pt`, after `steps - 1` passes.
The released files correspond to: `lfw_test` and `vggface_test` = final checkpoint of `--steps 350`; `lfw_val` = the
intermediate `_pti_300.pt` of a `--steps 350` run; `msceleb_train` = the intermediate `_pti_125.pt` (see §4.1).

`run_pti.py` tunes on every image in `--aligned_dir` that has a latent. The released evaluation generators were tuned on
larger image sets that include the attacked images (`lfw_test`: the 1,534 images of LFW's `pairsDevTest.txt`; `vggface_test`:
688 VGG-Face images), so a generator tuned on the attacked images alone is not identical to the released one.

### 3.5 Attack and evaluation
```bash
python scripts/attack_eval.py --target ResNet --target_weights models/Resnet152/Resnet152-irse.pt \
    --pairs_file data/lfw/test_pairs.txt --crops_root crops/lfw/112 \
    --latents_dir work/latents --generator work/generators/lfw_test_pti_350.pt \
    --beta 3.0 --steps 30 --out_dir results/lfw/ResNet/beta_3_0 --save_images
```
* With the released artefacts, `--dataset lfw` or `--dataset vggface` replaces `--pairs_file`, `--latents_dir` and `--generator`
  (see §2); each of the three can still be given explicitly.
* `--beta` is the L2 budget in W space (the paper uses 1.0, 1.5, 2.0 and 3.0). `--alpha` (step size) defaults to β, and `--steps` is T.
* Robust accuracy is the TPR on positive pairs at the threshold for FPR 0.01 (and 0.001), taken from
  `data/thresholds.yaml` (calibrated on LFW `pairs.txt`; reproduce with `scripts/calibrate_thresholds.py`).
* For a StyleAT model, pass `--target StyleAT-ResNet --target_backbone ResNet --target_weights release/checkpoints/styleat_resnet.pt`.
* To measure transfer to other models, add `--eval SwinTransformer=models/SwinTransformer/swin_transformer_ep17.pt ...`. Use `--clean` for clean accuracy.
  The paper's clean accuracies use the 112 px crops for every model; for SwinTransformer they are upsampled to 224.
* `--batch_size` is per GPU (total = `batch_size` × visible GPUs). Each attack step is normalised by the largest gradient
  entry in the whole batch, so the total batch size affects the result; the paper's attack runs used 7 per GPU on 6 GPUs.
* Pairs whose edited image no longer contains a detectable face are excluded and listed in `excluded.txt`.
* To re-score saved adversarial images without re-running the attack, use `scripts/eval_saved_images.py`.
* `--wall_clock_limit_s S` stops each batch's attack after S seconds instead of after `--steps`; `--measure_time` reports the
  average attack time per image.

The attack starts from a random point in the β-ball, so separate runs give slightly different numbers. Pass `--seed` to make a run repeatable.

## 4. StyleAT (adversarial training)

StyleAT fine-tunes a pre-trained FaceX-Zoo backbone on positive pairs (x, x⁺) from MS-Celeb-1M-v1c with three
triplet losses (cosine distance, margin 2.5, batch-hardest negatives):

| term | anchor | weight (ResNet / RepVGG) |
|---|---|---|
| L_Cln | clean x | 0.35 / 0.1 |
| L_AdvSem | BoundStyle(x): T=3, β=α=3, against the model being trained | 0.45 / 0.8 |
| L_AdvPix | L∞ PGD on x: 2 steps, ε=24/255 on the normalised input (x−127.5)/128, step ε/2 | 0.2 / 0.1 |

### 4.1 Training data
`data/msceleb/train_list.txt` lists the 52,269 identities (two images each) used for training, with paths relative to
FaceX-Zoo's 112 px MS-Celeb-1M-v1c crops. Every anchor image needs a latent, and the training split needs its own PTI generator.
File names repeat across identities in MS-Celeb, so latents are stored per identity (`--keep_subdirs`):
```bash
python scripts/flatten_images.py --images_root datasets/msceleb/raw --image_list data/msceleb/train_list.txt --out_dir work/msceleb_flat
python scripts/sg3_tool.py align --mode align --root_path work/msceleb_flat --paths_filepath work/msceleb_flat/list.txt
python scripts/sg3_tool.py encode --data_path work/msceleb_flat_aligned_sg3 --output_path work/e4e/msceleb \
    --checkpoint_path pretrained_models/restyle_e4e_ffhq.pt --paths_filepath work/msceleb_flat/list.txt \
    --test_batch_size 16 --n_iters_per_batch 3 --save_images False --save_latents_separately True --use_landmarks_transform False
python scripts/optimize_latents.py --images_root datasets/msceleb/raw --image_list data/msceleb/train_list.txt --keep_subdirs \
    --e4e_dir work/e4e/msceleb --aligned_dir work/aligned/msceleb --out_dir work/latents/msceleb --steps 150
python scripts/run_pti.py --aligned_dir work/aligned/msceleb --latents_dir work/latents/msceleb --latent_steps 150 \
    --run_name msceleb_train --out_dir work/generators --steps 150 --save_every 25   # use msceleb_train_pti_125.pt
```
The trainer reads, per image, the first of `150_init_w.pt`, `505.pt`, `505_init_w.pt`, `0.pt` that exists (the latents the
released models were trained with were produced over several runs and use all four names; the commands above write `150_init_w.pt`).
Those latents were also aligned with the help of MS-Celeb-1M's landmark annotations, which the commands above do not use, so
recomputed latents differ slightly from the ones behind the released models.
For the training split this is a one-off cost of roughly 9 GPU-days (inversion and PTI). The released
`generators/msceleb_train.pt` covers PTI, but the per-image latents still have to be computed.

Half-epoch validation attacks held-out LFW pairs (`data/lfw/val_pairs.txt`, identities disjoint from the test pairs) using the
`lfw_val` generator and LFW latents (the same pipeline as §3, applied to the validation images; `release/latents/lfw`
already covers them, and §3.1 shows their crops).

### 4.2 Training
```bash
python scripts/train_styleat.py --config configs/styleat_resnet.yaml
python scripts/train_styleat.py --config configs/styleat_repvgg.yaml
```
Edit the paths in the config or override them, e.g. `--set train_crops=/data/msceleb/112 out_dir=runs/r1`. The paper ran
8 epochs on 8 GPUs with 4 pairs per GPU, about 4 days per backbone. Each run writes `Epoch_{e}.pt`, plus `last_checkpoint.pt`
before every half-epoch validation and `best_checkpoint_lfw.pt` whenever validation robust accuracy improves (from the second epoch on). The released ResNet
model is `Epoch_7.pt` (the end of training) and the released RepVGG model is `best_checkpoint_lfw.pt` (selected after the first epoch). Use `--no_validation` to skip validation
(it attacks 462 pairs with T=30 every half epoch).

Implementation details that matter for reproducing the released models:
* The PGD ball is centred on the clean anchor x.
* A batch is skipped if a BoundStyle-generated face cannot be detected.

To evaluate a newly trained model, first calibrate its thresholds (`scripts/calibrate_thresholds.py`), add them to
`data/thresholds.yaml` under a new name, then run `scripts/attack_eval.py --target <name> --target_backbone <type> ...`.

## Tests
```bash
pip install pytest
python -m pytest tests
```
The unit tests run on CPU and need no data or model weights.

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
The other Zenodo artefacts (checkpoints, latents) are released under CC BY-NC 4.0; see `LICENSE.txt` in the Zenodo record.
