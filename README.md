# SDWTCNN Reproduction for Medical Image Compression

[English](README.md) | [繁體中文](README.zh-TW.md)

Unofficial PyTorch reproduction of the paper:

> Li, S., Lu, J., Hu, Y. et al. Towards scalable medical image compression using hybrid model analysis. J Big Data 12, 45 (2025). https://doi.org/10.1186/s40537-025-01073-1

This repository implements a practical, end-to-end version of the SDWTCNN framework for medical image compression using:

- Wiener filtering for preprocessing
- SVD-based ROI segmentation
- 2-level Haar DWT for ROI compression
- A patch-based CNN autoencoder for non-ROI compression
- IDWT-based reconstruction
- Empirical BPP estimation, profiling, plotting, and BraTS NIfTI loading

The current code is focused on MRI slices from BraTS-style NIfTI volumes and includes a held-out evaluation workflow rather than a demo-only script.

## Status

This project is best described as a strong, code-complete reproduction baseline rather than a claim of exact parity with the original paper.

What is already implemented:

- Real BraTS NIfTI loading with `nibabel`
- Dynamic SVD thresholding instead of a fixed global threshold
- Strict separation of training and inference
- Empirical BPP estimation
- Patch-based non-ROI training and reconstruction
- Tumor-aware held-out evaluation using BraTS segmentation masks
- Profiling and per-stage timing
- Result visualization and CSV export

What is still not fully matched to the paper:

- Exact SSIM level reported by the paper
- Runtime reported by the paper
- Exact train/test protocol used by the authors
- Exact WPSNR weighting details used in the paper

## Current Best Reproduction Result

Latest best configuration in this repository:

- Dataset: BraTS 2023 GLI T2-FLAIR subset
- Volumes used: 20 total, 16 train / 4 held-out test
- Evaluation: 12 tumor-containing axial slices from held-out cases
- CNN bottleneck: `4`
- Patch size / stride: `32 / 16`
- DWT detail threshold scale: `1.1`

Result summary:

| Setting | BPP | RMSE ([0,1]) | PSNR | SSIM | Runtime |
|---|---:|---:|---:|---:|---:|
| Ours, held-out tumor-aware evaluation | 1.4995 | 0.02699 | 31.41 dB | 0.9049 | 1.01 s |

Source: [outputs/ssim_autonomy_best/sdwtcnn_sweep_results.csv](outputs/ssim_autonomy_best/sdwtcnn_sweep_results.csv)

## Comparison with the Paper

The paper reports BraTS performance around `bpp = 1.5` for SDWTCNN in the ablation tables. Our closest run is compared below.

Important note:
The comparison is informative, but not strictly apples-to-apples. Our implementation uses a held-out tumor-aware slice protocol on a BraTS subset, while the paper reports averages over its own evaluation setup. WPSNR is omitted here because the paper does not fully specify its weighting implementation.

| Metric | Paper (BraTS, SDWTCNN, bpp approx. 1.5) | Ours (held-out tumor-aware, bpp approx. 1.5) |
|---|---:|---:|
| BPP | 1.50 | 1.4995 |
| RMSE (8-bit scale) | 8.85 | 6.88 |
| PSNR | 29.81 dB | 31.41 dB |
| SSIM | 0.981 | 0.9049 |
| Runtime | 0.534 s | 1.01 s |

Interpretation:

- Pixel-wise distortion is already competitive in this reproduction.
- Structural similarity is still clearly below the paper's reported SSIM.
- Runtime is still about 2x slower than the paper's reported average.

## Repository Layout

```text
.
|-- sdwtcnn_repro.py
|-- requirements.txt
|-- s40537-025-01073-1.pdf
|-- data/
|   |-- brats2023_gli_t2f/
|   `-- brats2023_gli_seg/
`-- outputs/
```

Main script: [sdwtcnn_repro.py](sdwtcnn_repro.py)

Key areas in the code:

- Configuration: `SDWTConfig`
- ROI segmentation: `SVDROISegmenter`
- Patch dataset: `PatchDataset`
- CNN autoencoder: `CNN_Autoencoder`
- Training: `train_non_roi_autoencoder`
- Inference: `compress_and_reconstruct_image`
- Main experiment entry: `main()`

## Installation

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Required packages:

- `matplotlib`
- `nibabel`
- `numpy`
- `opencv-python`
- `PyWavelets`
- `scikit-image`
- `scipy`
- `torch`

## Data

The code supports BraTS-style `.nii` and `.nii.gz` volumes.

This reproduction was tested with a Hugging Face mirror of BraTS 2023 GLI:

- Dataset mirror: <https://huggingface.co/datasets/Angelou0516/brats2023-gli-dataset>

Expected local layout:

```text
data/
|-- brats2023_gli_t2f/
|   |-- BraTS-GLI-00000-000-t2f.nii.gz
|   |-- ...
`-- brats2023_gli_seg/
    |-- BraTS-GLI-00000-000-seg.nii.gz
    |-- ...
```

The dataset itself is not redistributed here. Please check the original dataset terms before uploading or sharing data.

## Usage

### 1. Quick smoke test with synthetic fallback data

```bash
python sdwtcnn_repro.py --output-dir outputs/demo
```

### 2. Best current BraTS-style reproduction run

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/ssim_autonomy_best ^
  --max-training-volumes 16 ^
  --heldout-test-volumes 4 ^
  --evaluation-slices-per-volume 3 ^
  --evaluation-slice-selection centered ^
  --bottleneck-channels 4 ^
  --detail-threshold-scale 1.1
```

### 3. Full parameter sweep

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/full_sweep ^
  --max-training-volumes 16 ^
  --heldout-test-volumes 4 ^
  --evaluation-slices-per-volume 3 ^
  --evaluation-slice-selection centered ^
  --full-sweep
```

### 4. Optional profiling of the best configuration

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/profiled_run ^
  --full-sweep ^
  --profile-best
```

## Outputs

The script writes figures and CSV files to the selected output directory. Typical outputs include:

- `segmentation_process.png`
- `reconstruction_overview.png`
- `cnn_training_losses.png`
- `non_roi_reconstruction_quality.png`
- `sdwtcnn_true_performance.png`
- `sdwtcnn_reconstruction.png`
- `sdwtcnn_sweep_results.csv`
- `sdwtcnn_evaluation_rows.csv`

Example figures from the latest best run:

![Performance Curve](outputs/ssim_autonomy_best/sdwtcnn_true_performance.png)

![Non-ROI Reconstruction Quality](outputs/ssim_autonomy_best/non_roi_reconstruction_quality.png)

## Main Findings from This Reproduction

- Overlapping non-ROI patches improved structural fidelity more reliably than simply increasing model width.
- A very small latent bottleneck (`4`) performed better than larger bottlenecks in this implementation.
- Directly adding SSIM loss did not help in our experiments; it often made optimization worse.
- The largest remaining gaps to the paper are SSIM and runtime, not PSNR.

## Known Limitations

- The exact paper split and evaluation protocol are not fully specified.
- The implementation currently focuses on BraTS-like 2D slice experiments, not full 3D compression.
- WPSNR is implemented consistently inside this repo, but may not numerically match the paper's exact weighting design.
- The SVD-based ROI step is still the main inference bottleneck.

## Citation

If you use this repository, please cite the original paper:

```bibtex
@article{li2025sdwtcnn,
  title={Towards scalable medical image compression using hybrid model analysis},
  author={Li, et al.},
  journal={Journal of Big Data},
  year={2025}
}
```

## Acknowledgments

- Original SDWTCNN paper authors
- BraTS dataset organizers and contributors
- Hugging Face mirror used for reproducibility-oriented data access
