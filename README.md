# xbd_pix2pix_complete

A full Pix2Pix-style reproduction project for the paper idea:
- **ModelA:** pre-disaster RGB -> binary damage mask
- **ModelB:** pre-disaster RGB -> post-disaster RGB

This is **not** the authors' official code. It is a clean reproduction project based on the paper description.

## Project structure

```text
xbd_pix2pix_complete/
├── datasets/
│   └── xbd_dataset.py
├── models/
│   └── pix2pix.py
├── tools/
│   └── build_xbd_masks.py
├── evaluate.py
├── infer.py
├── train.py
├── utils.py
├── requirements.txt
└── README.md
```

## What data each model needs

### ModelA: damage prediction
Training needs:
- pre-disaster RGB image
- xBD building labels converted into a binary mask

Binary mapping used in this project:
- `no-damage`, `minor-damage` -> `0`
- `major-damage`, `destroyed` -> `1`

Inference only needs:
- pre-disaster RGB image

### ModelB: post-disaster image generation
Training needs:
- pre-disaster RGB image
- paired post-disaster RGB image

Inference only needs:
- pre-disaster RGB image

## Recommended folder layout

### For ModelB (RGB generation)

```text
data/
├── train_pre/
├── train_post/
├── val_pre/
└── val_post/
```

Matching filenames are required.

Example:
- `train_pre/sample_001.png`
- `train_post/sample_001.png`

### For ModelA (mask prediction)

```text
data/
├── train_pre/
├── train_mask/
├── val_pre/
└── val_mask/
```

Again, matching filenames are required.

## Installing dependencies

```bash
pip install -r requirements.txt
```

## 1) Build binary damage masks from xBD JSON labels

This step is only needed for ModelA.

```bash
python tools/build_xbd_masks.py \
  --labels_dir /path/to/xbd/labels \
  --output_dir /path/to/output_masks \
  --images_dir /path/to/pre_images \
  --fallback_size 1024
```

Notes:
- The script expects xBD-style JSON files with `features.xy`, a polygon `wkt`, and a damage subtype in feature properties.
- If your exact xBD annotation export differs, adjust `get_wkt_string()` and `get_subtype()` in `tools/build_xbd_masks.py`.

## 2) Train ModelB: pre -> post RGB

```bash
python train.py \
  --task rgb \
  --train_pre_dir data/train_pre \
  --train_target_dir data/train_post \
  --val_pre_dir data/val_pre \
  --val_target_dir data/val_post \
  --output_dir runs/model_rgb \
  --epochs 200 \
  --batch_size 8 \
  --image_size 256 \
  --lambda_l1 100
```

## 3) Train ModelA: pre -> damage mask

```bash
python train.py \
  --task mask \
  --train_pre_dir data/train_pre \
  --train_target_dir data/train_mask \
  --val_pre_dir data/val_pre \
  --val_target_dir data/val_mask \
  --output_dir runs/model_mask \
  --epochs 200 \
  --batch_size 8 \
  --image_size 256 \
  --lambda_l1 100
```

## 4) Inference

### RGB generation

```bash
python infer.py \
  --ckpt runs/model_rgb/checkpoints/epoch_0200.pth \
  --input path/to/pre_image.png \
  --output outputs/generated_post.png \
  --image_size 256 \
  --task rgb
```

### Mask prediction

```bash
python infer.py \
  --ckpt runs/model_mask/checkpoints/epoch_0200.pth \
  --input path/to/pre_image.png \
  --output outputs/pred_mask.png \
  --image_size 256 \
  --task mask
```

## 5) Evaluation

### Evaluate generated RGB images with SSIM / PSNR

```bash
python evaluate.py \
  --task rgb \
  --pred_dir outputs_rgb \
  --gt_dir data/val_post
```

### Evaluate predicted masks with Accuracy / Precision / Recall / F1

```bash
python evaluate.py \
  --task mask \
  --pred_dir outputs_mask \
  --gt_dir data/val_mask
```

## Notes on output format

- The generator uses `Tanh()`, so targets are expected in `[-1, 1]` during training.
- For mask training, the dataset loader converts masks from `{0, 255}` to `{-1, 1}`.
- At inference, masks are thresholded at `0` and saved as binary PNGs.

## Important caveat

This project reproduces the **paper idea and architecture style**, but it is not guaranteed to match the authors' exact preprocessing, train/val split, or implementation details.
