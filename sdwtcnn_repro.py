from __future__ import annotations

import argparse
import cProfile
import csv
import io
import math
import pstats
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import nibabel as nib
import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import wiener
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class SDWTConfig:
    image_size: Tuple[int, int] = (256, 256)
    roi_window_size: int = 8
    eigen_block_size: int = 2
    svd_top_percentile: float = 15.0
    window_activation_ratio: float = 0.25
    wavelet: str = "haar"
    wavelet_level: int = 2
    detail_threshold_scale: float = 1.1
    detail_threshold_sweep: Tuple[float, ...] = (0.8, 1.0, 1.1, 1.2, 1.4)
    encoder_channels: Tuple[int, int] = (16, 32)
    autoencoder_feature_channels: Tuple[int, int, int] = (16, 32, 0)
    bottleneck_channels: int = 4
    bottleneck_channel_sweep: Tuple[int, ...] = (4, 8, 16, 32)
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 50
    patch_size: int = 32
    patch_stride: int = 16
    max_patches_per_image: int = 128
    min_non_roi_ratio: float = 0.60
    inference_non_roi_ratio: float = 0.05
    training_slices_per_volume: int = 8
    min_slice_foreground_ratio: float = 0.02
    mock_training_slice_count: int = 8
    heldout_test_volumes: int = 4
    evaluation_slices_per_volume: int = 3
    evaluation_slice_selection: str = "centered"
    ssim_loss_weight: float = 0.0
    l1_loss_weight: float = 0.0
    ssim_window_size: int = 11
    ssim_sigma: float = 1.5
    fusion_blur_sigma: float = 0.0
    roi_weight: float = 3.0
    roi_coeff_bits: int = 16
    latent_bits: int = 8
    max_training_volumes: int = 16
    output_dir: str = "outputs"
    seed: int = 42


@dataclass
class SegmentationResult:
    roi_mask: np.ndarray
    block_eigenvalue_map: np.ndarray
    window_score_map: np.ndarray
    dynamic_threshold: float


@dataclass
class ROICompressionResult:
    ll_subband: np.ndarray
    coeffs: List[object]
    reconstruction: np.ndarray
    detail_threshold_scale: float


@dataclass
class TrainingResult:
    model: nn.Module
    losses: List[float]
    bottleneck_channels: int
    device: torch.device


@dataclass
class InferenceResult:
    denoised: np.ndarray
    roi_mask: np.ndarray
    block_eigenvalue_map: np.ndarray
    window_score_map: np.ndarray
    dynamic_svd_threshold: float
    roi_reconstruction: np.ndarray
    non_roi_reconstruction: np.ndarray
    final_reconstruction: np.ndarray
    latent_tensor: torch.Tensor
    empirical_bpp: float
    inference_runtime_seconds: float
    detail_threshold_scale: float
    bottleneck_channels: int


@dataclass
class SweepRecord:
    bottleneck_channels: int
    detail_threshold_scale: float
    svd_dynamic_threshold: float
    roi_ratio: float
    empirical_bpp: float
    inference_runtime_seconds: float
    rmse: float
    psnr: float
    ssim: float
    wpsnr: float
    sample_count: int


def set_seed(seed: int) -> None:
    """Set all deterministic seeds used in this script."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def minmax_normalize(image: np.ndarray) -> np.ndarray:
    """Normalize an image to [0, 1] using min-max scaling."""

    image = image.astype(np.float32)
    minimum = float(np.min(image))
    maximum = float(np.max(image))
    if maximum - minimum <= 1e-8:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - minimum) / (maximum - minimum)).astype(np.float32)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] image to uint8 for saving or plotting."""

    return np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)


def compute_rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute RMSE between original and reconstructed images."""

    mse = np.mean((original.astype(np.float32) - reconstructed.astype(np.float32)) ** 2)
    return float(math.sqrt(max(mse, 1e-12)))


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray, max_value: float = 1.0) -> float:
    """Compute PSNR for unit-range images."""

    mse = np.mean((original.astype(np.float32) - reconstructed.astype(np.float32)) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * math.log10((max_value**2) / mse))


def compute_ssim(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute SSIM for unit-range images."""

    return float(
        structural_similarity(
            original.astype(np.float32),
            reconstructed.astype(np.float32),
            data_range=1.0,
        )
    )


def compute_wpsnr(
    original: np.ndarray,
    reconstructed: np.ndarray,
    roi_mask: np.ndarray,
    roi_weight: float = 3.0,
    max_value: float = 1.0,
) -> float:
    """Compute weighted PSNR with larger weights assigned to the ROI."""

    weights = np.where(roi_mask > 0, roi_weight, 1.0).astype(np.float32)
    error = (original.astype(np.float32) - reconstructed.astype(np.float32)) ** 2
    weighted_mse = float(np.sum(weights * error) / original.size)
    if weighted_mse <= 1e-12:
        return float("inf")
    return float(10.0 * math.log10((max_value**2) / weighted_mse))


def create_gaussian_kernel(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create a normalized 2D Gaussian kernel for differentiable SSIM computation."""

    coordinates = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    kernel_1d = torch.exp(-(coordinates**2) / (2.0 * sigma**2))
    kernel_1d = kernel_1d / torch.clamp(kernel_1d.sum(), min=1e-8)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / torch.clamp(kernel_2d.sum(), min=1e-8)
    return kernel_2d.view(1, 1, window_size, window_size)


def masked_ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute a mask-aware SSIM loss that emphasizes local non-ROI structure."""

    channels = int(prediction.shape[1])
    kernel = create_gaussian_kernel(window_size, sigma, prediction.device, prediction.dtype)
    kernel = kernel.expand(channels, 1, window_size, window_size)
    padding = window_size // 2

    weighted_prediction = prediction * mask
    weighted_target = target * mask

    mu_prediction = F.conv2d(weighted_prediction, kernel, padding=padding, groups=channels)
    mu_target = F.conv2d(weighted_target, kernel, padding=padding, groups=channels)

    sigma_prediction = F.conv2d(weighted_prediction * weighted_prediction, kernel, padding=padding, groups=channels) - mu_prediction**2
    sigma_target = F.conv2d(weighted_target * weighted_target, kernel, padding=padding, groups=channels) - mu_target**2
    sigma_cross = F.conv2d(weighted_prediction * weighted_target, kernel, padding=padding, groups=channels) - mu_prediction * mu_target

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2.0 * mu_prediction * mu_target + c1) * (2.0 * sigma_cross + c2)) / (
        (mu_prediction**2 + mu_target**2 + c1) * (sigma_prediction + sigma_target + c2) + 1e-8
    )

    local_mask = F.conv2d(mask, kernel[:1], padding=padding)
    local_mask = torch.clamp(local_mask, 0.0, 1.0)
    normalizer = torch.clamp(local_mask.sum(), min=1.0)
    return 1.0 - torch.sum(ssim_map * local_mask) / normalizer


def evaluate_metrics(original: np.ndarray, reconstructed: np.ndarray, roi_mask: np.ndarray, roi_weight: float) -> Dict[str, float]:
    """Bundle all image quality metrics into one dictionary."""

    return {
        "RMSE": compute_rmse(original, reconstructed),
        "PSNR": compute_psnr(original, reconstructed),
        "SSIM": compute_ssim(original, reconstructed),
        "WPSNR": compute_wpsnr(original, reconstructed, roi_mask=roi_mask, roi_weight=roi_weight),
    }


def create_mock_brats_slice(image_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Create a synthetic brain-like slice for fallback execution when no NIfTI is provided."""

    height, width = image_size
    yy, xx = np.mgrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]

    brain = np.exp(-(((xx / 0.85) ** 2) + ((yy / 0.98) ** 2)) * 2.2)
    ventricles = 0.25 * np.exp(-((((xx + 0.05) / 0.10) ** 2) + (((yy + 0.02) / 0.08) ** 2)) * 8.0)
    edema = 0.30 * np.exp(-((((xx - 0.25) / 0.28) ** 2) + (((yy + 0.05) / 0.24) ** 2)) * 2.5)
    lesion_core = 0.80 * np.exp(-((((xx - 0.22) / 0.12) ** 2) + (((yy + 0.04) / 0.10) ** 2)) * 8.0)
    tissue_texture = 0.03 * (np.sin(13.0 * xx) + np.cos(11.0 * yy))

    image = 0.55 * brain + edema + lesion_core - ventricles + tissue_texture
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=1.2)
    return minmax_normalize(image)


def create_mock_brats_training_slices(
    image_size: Tuple[int, int] = (256, 256),
    count: int = 8,
    seed: int = 42,
) -> List[np.ndarray]:
    """Create a small synthetic multi-slice fallback training set when BraTS files are unavailable."""

    base = create_mock_brats_slice(image_size)
    rng = np.random.default_rng(seed)
    slices: List[np.ndarray] = []

    for index in range(count):
        angle = float(rng.uniform(-8.0, 8.0))
        scale = float(rng.uniform(0.96, 1.04))
        tx = int(rng.integers(-6, 7))
        ty = int(rng.integers(-6, 7))
        center = (image_size[1] / 2.0, image_size[0] / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        matrix[:, 2] += [tx, ty]
        warped = cv2.warpAffine(
            base,
            matrix,
            image_size[::-1],
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        intensity_scale = float(rng.uniform(0.92, 1.08))
        bias = float(rng.uniform(-0.03, 0.03))
        noise = rng.normal(0.0, 0.01, size=image_size).astype(np.float32)
        synthetic_slice = np.clip(warped * intensity_scale + bias + noise, 0.0, 1.0).astype(np.float32)
        slices.append(synthetic_slice)

    return slices


def normalize_brats_axial_slice(axial_slice: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """Normalize one axial MRI slice to [0, 1] and resize it to the target resolution."""

    axial_slice = np.nan_to_num(axial_slice, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    non_zero = axial_slice[axial_slice > 0]
    if non_zero.size > 0:
        low, high = np.percentile(non_zero, [1.0, 99.0])
        if high - low > 1e-8:
            axial_slice = np.clip(axial_slice, low, high)
            axial_slice = (axial_slice - low) / (high - low)
        else:
            axial_slice = minmax_normalize(axial_slice)
    else:
        axial_slice = minmax_normalize(axial_slice)

    resized = cv2.resize(axial_slice.astype(np.float32), image_size[::-1], interpolation=cv2.INTER_CUBIC)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def load_brats_slice(
    file_path: Optional[str | Path],
    slice_index: Optional[int] = None,
    image_size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """
    Load a BraTS-style NIfTI volume, extract one axial slice, normalize to [0, 1],
    and resize it to the requested spatial resolution.

    A synthetic fallback slice is returned when the path is not provided or invalid.
    """

    if file_path is None:
        return create_mock_brats_slice(image_size)

    path = Path(file_path)
    if not path.exists():
        print(f"[Data] NIfTI file not found: {path}. Falling back to a mock slice.")
        return create_mock_brats_slice(image_size)

    volume = np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, but got shape {volume.shape}.")

    depth = volume.shape[2]
    resolved_slice_index = depth // 2 if slice_index is None else int(np.clip(slice_index, 0, depth - 1))
    axial_slice = volume[:, :, resolved_slice_index]
    return normalize_brats_axial_slice(axial_slice, image_size)


def choose_slice_indices_from_candidates(
    candidate_indices: np.ndarray,
    depth: int,
    num_slices: int,
    selection_strategy: str,
) -> np.ndarray:
    """Choose a fixed number of ordered slice indices from a candidate set."""

    if candidate_indices.size == 0 or num_slices <= 0:
        return np.array([], dtype=int)

    if selection_strategy == "uniform":
        if candidate_indices.size > num_slices:
            positions = np.linspace(0, candidate_indices.size - 1, num_slices)
            chosen_indices = candidate_indices[np.round(positions).astype(int)]
        else:
            chosen_indices = candidate_indices
    elif selection_strategy == "centered":
        central_mask = (candidate_indices >= int(depth * 0.25)) & (candidate_indices <= int(depth * 0.75))
        centered_indices = candidate_indices[central_mask]
        if centered_indices.size == 0:
            centered_indices = candidate_indices

        if centered_indices.size > num_slices:
            center_position = centered_indices.size // 2
            half_span = num_slices // 2
            start = max(0, center_position - half_span)
            end = min(centered_indices.size, start + num_slices)
            start = max(0, end - num_slices)
            chosen_indices = centered_indices[start:end]
        else:
            chosen_indices = centered_indices
    else:
        raise ValueError(f"Unsupported slice selection strategy: {selection_strategy}")

    return np.unique(np.sort(chosen_indices.astype(int)))


def select_axial_slice_indices(
    volume: np.ndarray,
    num_slices: int,
    min_foreground_ratio: float,
    selection_strategy: str = "uniform",
) -> np.ndarray:
    """Select informative axial slice indices using either uniform or centered sampling."""

    depth = volume.shape[2]
    slice_foreground = np.mean(volume > 0, axis=(0, 1))
    valid_indices = np.where(slice_foreground >= min_foreground_ratio)[0]
    if valid_indices.size == 0:
        valid_indices = np.arange(depth)

    return choose_slice_indices_from_candidates(
        candidate_indices=valid_indices,
        depth=depth,
        num_slices=num_slices,
        selection_strategy=selection_strategy,
    )


def resolve_segmentation_path(image_path: Path, segmentation_dir: Optional[str | Path]) -> Optional[Path]:
    """Resolve the paired BraTS segmentation file for an MRI volume when available."""

    if segmentation_dir is None:
        return None

    segmentation_base = Path(segmentation_dir)
    case_id = image_path.name
    for suffix in ("-t2f.nii.gz", "-t2w.nii.gz", "-t1c.nii.gz", "-t1n.nii.gz", ".nii.gz", ".nii"):
        if case_id.endswith(suffix):
            case_id = case_id[: -len(suffix)]
            break

    seg_path = segmentation_base / f"{case_id}-seg.nii.gz"
    return seg_path if seg_path.exists() else None


def load_brats_tumor_slice_items(
    image_path: str | Path,
    segmentation_path: str | Path,
    image_size: Tuple[int, int],
    num_slices: int,
    selection_strategy: str,
) -> List[Tuple[int, np.ndarray]]:
    """Load evaluation slices restricted to slices containing tumor labels."""

    image_volume = np.asarray(nib.load(str(image_path)).get_fdata(), dtype=np.float32)
    segmentation_volume = np.asarray(nib.load(str(segmentation_path)).get_fdata(), dtype=np.float32)

    if image_volume.ndim == 4:
        image_volume = image_volume[..., 0]
    if segmentation_volume.ndim == 4:
        segmentation_volume = segmentation_volume[..., 0]

    if image_volume.ndim != 3 or segmentation_volume.ndim != 3:
        raise ValueError("Tumor-aware slice loading expects 3D image and segmentation volumes.")

    depth = image_volume.shape[2]
    tumor_ratio = np.mean(segmentation_volume > 0, axis=(0, 1))
    tumor_indices = np.where(tumor_ratio > 0)[0]
    if tumor_indices.size == 0:
        return []

    chosen_indices = choose_slice_indices_from_candidates(
        candidate_indices=tumor_indices,
        depth=depth,
        num_slices=num_slices,
        selection_strategy=selection_strategy,
    )

    slice_items: List[Tuple[int, np.ndarray]] = []
    for index in chosen_indices:
        normalized_slice = normalize_brats_axial_slice(image_volume[:, :, int(index)], image_size)
        slice_items.append((int(index), normalized_slice))

    return slice_items


def load_brats_volume_slice_items(
    file_path: str | Path,
    image_size: Tuple[int, int],
    num_slices: int,
    min_foreground_ratio: float,
    selection_strategy: str = "uniform",
) -> List[Tuple[int, np.ndarray]]:
    """Load normalized axial slices together with their original slice indices."""

    path = Path(file_path)
    volume = np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, but got shape {volume.shape}.")

    chosen_indices = select_axial_slice_indices(
        volume=volume,
        num_slices=num_slices,
        min_foreground_ratio=min_foreground_ratio,
        selection_strategy=selection_strategy,
    )

    slices: List[Tuple[int, np.ndarray]] = []
    for index in chosen_indices:
        axial_slice = volume[:, :, int(index)]
        normalized_slice = normalize_brats_axial_slice(axial_slice, image_size)
        if float(np.mean(normalized_slice > 0.05)) > min_foreground_ratio:
            slices.append((int(index), normalized_slice))

    if not slices:
        center_index = volume.shape[2] // 2
        center_slice = normalize_brats_axial_slice(volume[:, :, center_index], image_size)
        slices.append((int(center_index), center_slice))

    return slices


def load_brats_volume_slices(
    file_path: str | Path,
    image_size: Tuple[int, int],
    num_slices: int,
    min_foreground_ratio: float,
    selection_strategy: str = "uniform",
) -> List[np.ndarray]:
    """Load several informative axial slices from a BraTS volume for CNN training."""

    return [
        image
        for _, image in load_brats_volume_slice_items(
            file_path=file_path,
            image_size=image_size,
            num_slices=num_slices,
            min_foreground_ratio=min_foreground_ratio,
            selection_strategy=selection_strategy,
        )
    ]


def resolve_nifti_paths(input_path: Optional[str]) -> List[Path]:
    """Resolve either a single NIfTI file or a directory of NIfTI files."""

    if input_path is None:
        return []

    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        nii_files = sorted(path.rglob("*.nii"))
        nii_gz_files = sorted(path.rglob("*.nii.gz"))
        return nii_files + nii_gz_files
    return []


def load_training_images(
    input_path: Optional[str],
    slice_index: Optional[int],
    image_size: Tuple[int, int],
    max_volumes: int,
    training_slices_per_volume: int,
    min_slice_foreground_ratio: float,
    seed: int,
    mock_training_slice_count: int,
) -> List[np.ndarray]:
    """Load multiple axial slices per volume for training, with a synthetic fallback."""

    paths = resolve_nifti_paths(input_path)
    if not paths:
        return create_mock_brats_training_slices(image_size, count=mock_training_slice_count, seed=seed)

    selected_paths = paths[:max_volumes]
    training_images: List[np.ndarray] = []
    for path in selected_paths:
        if slice_index is not None:
            training_images.append(load_brats_slice(path, slice_index=slice_index, image_size=image_size))
        else:
            training_images.extend(
                load_brats_volume_slices(
                    file_path=path,
                    image_size=image_size,
                    num_slices=training_slices_per_volume,
                    min_foreground_ratio=min_slice_foreground_ratio,
                )
            )

    return training_images


def split_train_test_paths(
    paths: Sequence[Path],
    max_training_volumes: int,
    heldout_test_volumes: int,
) -> Tuple[List[Path], List[Path]]:
    """Split a directory of NIfTI files into deterministic train and held-out test sets."""

    if not paths:
        return [], []

    if len(paths) == 1:
        return [paths[0]], [paths[0]]

    resolved_test_volumes = max(1, min(heldout_test_volumes, len(paths) - 1))
    resolved_train_volumes = min(max_training_volumes, len(paths) - resolved_test_volumes)
    if resolved_train_volumes <= 0:
        resolved_train_volumes = max(1, len(paths) - resolved_test_volumes)

    train_paths = list(paths[:resolved_train_volumes])
    test_start = resolved_train_volumes
    test_end = min(len(paths), test_start + resolved_test_volumes)
    test_paths = list(paths[test_start:test_end])

    if not test_paths:
        test_paths = [paths[-1]]
        if paths[-1] in train_paths and len(train_paths) > 1:
            train_paths = train_paths[:-1]

    return train_paths, test_paths


def load_evaluation_items(
    paths: Sequence[Path],
    image_size: Tuple[int, int],
    evaluation_slices_per_volume: int,
    min_slice_foreground_ratio: float,
    selection_strategy: str,
    segmentation_dir: Optional[str | Path] = None,
    prefer_tumor_slices: bool = False,
) -> List[Tuple[str, np.ndarray]]:
    """Load held-out evaluation slices with stable labels for reporting."""

    evaluation_items: List[Tuple[str, np.ndarray]] = []
    for path in paths:
        slice_items: List[Tuple[int, np.ndarray]] = []
        if prefer_tumor_slices:
            segmentation_path = resolve_segmentation_path(path, segmentation_dir)
            if segmentation_path is not None:
                slice_items = load_brats_tumor_slice_items(
                    image_path=path,
                    segmentation_path=segmentation_path,
                    image_size=image_size,
                    num_slices=evaluation_slices_per_volume,
                    selection_strategy=selection_strategy,
                )

        if not slice_items:
            slice_items = load_brats_volume_slice_items(
                file_path=path,
                image_size=image_size,
                num_slices=evaluation_slices_per_volume,
                min_foreground_ratio=min_slice_foreground_ratio,
                selection_strategy=selection_strategy,
            )
        for slice_index, image in slice_items:
            label = f"{path.name}::slice_{slice_index:03d}"
            evaluation_items.append((label, image))

    return evaluation_items


class WienerPreprocessor:
    """Apply Wiener filtering to suppress noise before SVD and DWT stages."""

    def denoise(self, image: np.ndarray) -> np.ndarray:
        denoised = wiener(image.astype(np.float32), (5, 5))
        return np.clip(denoised, 0.0, 1.0).astype(np.float32)


class SVDROISegmenter:
    """
    ROI segmentation using 2x2 gradient autocorrelation eigenvalues and a dynamic threshold.

    The threshold is not fixed. Instead, it is computed as the top X percentile of the
    dominant eigenvalues across all 2x2 blocks in the image.
    """

    def __init__(self, config: SDWTConfig) -> None:
        self.config = config

    @staticmethod
    def _dominant_eigenvalue(gx_block: np.ndarray, gy_block: np.ndarray) -> float:
        c11 = float(np.sum(gx_block * gx_block))
        c12 = float(np.sum(gx_block * gy_block))
        c22 = float(np.sum(gy_block * gy_block))
        covariance = np.array([[c11, c12], [c12, c22]], dtype=np.float32)
        eigenvalues = np.linalg.eigvalsh(covariance)
        return float(np.max(eigenvalues))

    def segment(self, image: np.ndarray) -> SegmentationResult:
        gx = cv2.Sobel(image.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

        height, width = image.shape
        block = self.config.eigen_block_size
        window = self.config.roi_window_size

        block_y_positions = list(range(0, height - block + 1, block))
        block_x_positions = list(range(0, width - block + 1, block))
        block_map = np.zeros((len(block_y_positions), len(block_x_positions)), dtype=np.float32)

        for row_index, y in enumerate(block_y_positions):
            for column_index, x in enumerate(block_x_positions):
                gx_block = gx[y : y + block, x : x + block]
                gy_block = gy[y : y + block, x : x + block]
                block_map[row_index, column_index] = self._dominant_eigenvalue(gx_block, gy_block)

        percentile = max(0.0, min(100.0, 100.0 - self.config.svd_top_percentile))
        dynamic_threshold = float(np.percentile(block_map, percentile))
        activated_blocks = block_map >= dynamic_threshold

        blocks_per_window = max(1, window // block)
        roi_mask = np.zeros((height, width), dtype=np.float32)
        window_score_map = np.zeros((math.ceil(height / window), math.ceil(width / window)), dtype=np.float32)

        for wy, y in enumerate(range(0, height, window)):
            for wx, x in enumerate(range(0, width, window)):
                by0 = y // block
                bx0 = x // block
                by1 = min(by0 + blocks_per_window, block_map.shape[0])
                bx1 = min(bx0 + blocks_per_window, block_map.shape[1])

                block_region = activated_blocks[by0:by1, bx0:bx1]
                score_region = block_map[by0:by1, bx0:bx1]

                if score_region.size == 0:
                    continue

                activation_ratio = float(np.mean(block_region))
                window_score_map[wy, wx] = float(np.max(score_region))

                if activation_ratio >= self.config.window_activation_ratio:
                    roi_mask[y : y + window, x : x + window] = 1.0

        if float(np.mean(roi_mask)) == 0.0:
            max_index = int(np.argmax(window_score_map))
            wy, wx = np.unravel_index(max_index, window_score_map.shape)
            y = wy * window
            x = wx * window
            roi_mask[y : y + window, x : x + window] = 1.0

        kernel = np.ones((3, 3), dtype=np.uint8)
        roi_mask = cv2.morphologyEx(roi_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(np.float32)

        return SegmentationResult(
            roi_mask=roi_mask,
            block_eigenvalue_map=block_map,
            window_score_map=window_score_map,
            dynamic_threshold=dynamic_threshold,
        )


class WaveletROICompressor:
    """2D DWT/IDWT compression of the ROI using Haar wavelets."""

    def __init__(self, config: SDWTConfig) -> None:
        self.config = config

    def compress(
        self,
        image: np.ndarray,
        roi_mask: np.ndarray,
        detail_threshold_scale: float,
    ) -> ROICompressionResult:
        roi_only = image * roi_mask
        coeffs = pywt.wavedec2(
            roi_only.astype(np.float32),
            wavelet=self.config.wavelet,
            level=self.config.wavelet_level,
        )

        compressed_coeffs: List[object] = [coeffs[0].astype(np.float32)]
        for detail_bands in coeffs[1:]:
            thresholded_bands = []
            for band in detail_bands:
                band_std = float(np.std(band))
                threshold = detail_threshold_scale * band_std
                thresholded_band = pywt.threshold(band, threshold, mode="hard").astype(np.float32)
                thresholded_bands.append(thresholded_band)
            compressed_coeffs.append(tuple(thresholded_bands))

        reconstruction = pywt.waverec2(compressed_coeffs, wavelet=self.config.wavelet)
        reconstruction = reconstruction[: image.shape[0], : image.shape[1]]
        reconstruction = np.clip(reconstruction, 0.0, 1.0).astype(np.float32)
        reconstruction *= roi_mask

        return ROICompressionResult(
            ll_subband=coeffs[0].astype(np.float32),
            coeffs=compressed_coeffs,
            reconstruction=reconstruction,
            detail_threshold_scale=detail_threshold_scale,
        )


def sliding_positions(length: int, patch_size: int, stride: int) -> List[int]:
    """Generate deterministic sliding-window start locations."""

    if patch_size >= length:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    last_position = length - patch_size
    if positions[-1] != last_position:
        positions.append(last_position)
    return positions


def extract_non_roi_patches(
    image: np.ndarray,
    non_roi_mask: np.ndarray,
    patch_size: int,
    stride: int,
    min_mask_ratio: float,
    mask_patches: bool = False,
    max_patches: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    Extract masked non-ROI patches and their top-left coordinates.

    Patches are multiplied by the non-ROI mask so the CNN learns to reconstruct only
    the background/non-diagnostic content.
    """

    patches: List[np.ndarray] = []
    positions: List[Tuple[int, int]] = []

    y_positions = sliding_positions(image.shape[0], patch_size, stride)
    x_positions = sliding_positions(image.shape[1], patch_size, stride)

    for y in y_positions:
        for x in x_positions:
            patch = image[y : y + patch_size, x : x + patch_size]
            mask_patch = non_roi_mask[y : y + patch_size, x : x + patch_size]
            if float(np.mean(mask_patch)) >= min_mask_ratio:
                patch_to_store = patch * mask_patch if mask_patches else patch
                patches.append(patch_to_store.astype(np.float32))
                positions.append((y, x))

    if max_patches is not None and len(patches) > max_patches:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(patches))
        rng.shuffle(indices)
        indices = indices[:max_patches]
        patches = [patches[index] for index in indices]
        positions = [positions[index] for index in indices]

    return patches, positions


def stitch_patches(
    reconstructed_patches: Sequence[np.ndarray],
    patch_positions: Sequence[Tuple[int, int]],
    image_shape: Tuple[int, int],
    patch_size: int,
) -> np.ndarray:
    """Reassemble a full-size image by averaging overlapping reconstructed patches."""

    if not reconstructed_patches:
        return np.zeros(image_shape, dtype=np.float32)

    accumulation = np.zeros(image_shape, dtype=np.float32)
    counts = np.zeros(image_shape, dtype=np.float32)

    for patch, (y, x) in zip(reconstructed_patches, patch_positions):
        accumulation[y : y + patch_size, x : x + patch_size] += patch
        counts[y : y + patch_size, x : x + patch_size] += 1.0

    counts[counts == 0] = 1.0
    return (accumulation / counts).astype(np.float32)


class PatchDataset(Dataset):
    """Patch-based dataset built from non-ROI regions, as described in the paper."""

    def __init__(
        self,
        patches: Sequence[np.ndarray],
        positions: Optional[Sequence[Tuple[int, int]]] = None,
        mask_patches: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        self.patches = [np.clip(patch.astype(np.float32), 0.0, 1.0) for patch in patches]
        self.positions = list(positions) if positions is not None else []
        self.mask_patches = (
            [np.clip(mask.astype(np.float32), 0.0, 1.0) for mask in mask_patches]
            if mask_patches is not None
            else None
        )

    @classmethod
    def from_images(
        cls,
        images: Sequence[np.ndarray],
        config: SDWTConfig,
        preprocessor: WienerPreprocessor,
        segmenter: SVDROISegmenter,
    ) -> "PatchDataset":
        all_patches: List[np.ndarray] = []
        all_positions: List[Tuple[int, int]] = []
        all_mask_patches: List[np.ndarray] = []

        for image in images:
            denoised = preprocessor.denoise(image)
            segmentation = segmenter.segment(denoised)
            non_roi_mask = 1.0 - segmentation.roi_mask
            patches, positions = extract_non_roi_patches(
                image=denoised,
                non_roi_mask=non_roi_mask,
                patch_size=config.patch_size,
                stride=config.patch_stride,
                min_mask_ratio=config.min_non_roi_ratio,
                mask_patches=False,
                max_patches=None,
                seed=config.seed,
            )

            if not patches:
                fallback_patch = np.zeros((config.patch_size, config.patch_size), dtype=np.float32)
                patches = [fallback_patch]
                positions = [(0, 0)]

            mask_patches = [
                non_roi_mask[y : y + config.patch_size, x : x + config.patch_size].astype(np.float32)
                for y, x in positions
            ]
            all_patches.extend(patches)
            all_positions.extend(positions)
            all_mask_patches.extend(mask_patches)

        return cls(all_patches, all_positions, all_mask_patches)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[index][None, ...]
        patch_tensor = torch.from_numpy(patch).float()
        if self.mask_patches is None:
            return patch_tensor

        mask = self.mask_patches[index][None, ...]
        mask_tensor = torch.from_numpy(mask).float()
        return patch_tensor, mask_tensor


class CNN_Autoencoder(nn.Module):
    """
    Exact 3-layer convolutional autoencoder for patch-wise non-ROI compression.

    Encoder: 3x (Conv -> MaxPool -> ReLU), then flatten to a low-dimensional latent space.
    Decoder: FC expansion, then 3x (Upsample -> ConvTranspose -> ReLU) to recover patch size.
    """

    def __init__(
        self,
        patch_size: int = 32,
        latent_dim: int = 128,
        encoder_channels: Tuple[int, int, int] = (16, 32, 64),
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.encoder_channels = encoder_channels

        if patch_size % 8 != 0:
            raise ValueError("patch_size must be divisible by 8 for 3 pooling operations.")

        self.reduced_spatial = patch_size // 8
        c1, c2, c3 = encoder_channels

        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2)
        self.relu3 = nn.ReLU(inplace=True)

        flattened_dim = c3 * self.reduced_spatial * self.reduced_spatial
        self.fc_encoder = nn.Linear(flattened_dim, latent_dim)
        self.fc_decoder = nn.Linear(latent_dim, flattened_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.deconv1 = nn.ConvTranspose2d(c3, c2, kernel_size=3, padding=1)
        self.de_relu1 = nn.ReLU(inplace=True)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.deconv2 = nn.ConvTranspose2d(c2, c1, kernel_size=3, padding=1)
        self.de_relu2 = nn.ReLU(inplace=True)

        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.deconv3 = nn.ConvTranspose2d(c1, 1, kernel_size=3, padding=1)
        self.output_activation = nn.Sigmoid()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a patch batch into a low-dimensional latent representation."""

        x = self.relu1(self.pool1(self.conv1(x)))
        x = self.relu2(self.pool2(self.conv2(x)))
        x = self.relu3(self.pool3(self.conv3(x)))
        x = torch.flatten(x, start_dim=1)
        return self.fc_encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors back to patch space using 3 upsampling/deconvolution stages."""

        c3 = self.encoder_channels[2]
        x = self.fc_decoder(latent)
        x = x.view(latent.size(0), c3, self.reduced_spatial, self.reduced_spatial)
        x = self.de_relu1(self.deconv1(self.up1(x)))
        x = self.de_relu2(self.deconv2(self.up2(x)))
        x = self.output_activation(self.deconv3(self.up3(x)))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def forward_with_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return reconstructed patches and the compressed latent vectors."""

        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


NonROIPatchDataset = PatchDataset
NonROIAutoencoder = CNN_Autoencoder


def get_device() -> torch.device:
    """Select GPU when available, otherwise CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_autoencoder_channels(config: SDWTConfig, bottleneck_channels: int) -> Tuple[int, int, int]:
    """Resolve encoder channel widths while allowing the last stage to follow the bottleneck."""

    c1, c2, c3 = config.autoencoder_feature_channels
    if c3 <= 0:
        c3 = bottleneck_channels
    return int(c1), int(c2), int(c3)


def train_non_roi_autoencoder(
    training_images: Sequence[np.ndarray],
    config: SDWTConfig,
    bottleneck_channels: int,
) -> TrainingResult:
    """
    Train the non-ROI autoencoder.

    This function performs only the training phase. Its runtime must not be mixed with
    image compression inference timing.
    """

    paper_learning_rate = 0.001
    paper_batch_size = 32
    paper_epochs = 50

    set_seed(config.seed)
    preprocessor = WienerPreprocessor()
    segmenter = SVDROISegmenter(config)
    dataset = PatchDataset.from_images(training_images, config, preprocessor, segmenter)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=paper_batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_generator,
    )

    device = get_device()
    latent_dim = bottleneck_channels
    model = CNN_Autoencoder(
        patch_size=config.patch_size,
        latent_dim=latent_dim,
        encoder_channels=resolve_autoencoder_channels(config, bottleneck_channels),
    ).to(device)
    model.sweep_bottleneck_channels = bottleneck_channels
    optimizer = torch.optim.Adam(model.parameters(), lr=paper_learning_rate)
    losses: List[float] = []

    model.train()
    for epoch in range(paper_epochs):
        epoch_loss = 0.0
        sample_count = 0

        for batch, mask_batch in loader:
            batch = batch.to(device)
            mask_batch = mask_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            squared_error = (reconstruction - batch) ** 2
            weighted_error = squared_error * mask_batch
            valid_pixels = torch.clamp(mask_batch.sum(), min=1.0)
            mse_loss = weighted_error.sum() / valid_pixels
            l1_loss = torch.sum(torch.abs(reconstruction - batch) * mask_batch) / valid_pixels
            ssim_loss = masked_ssim_loss(
                prediction=reconstruction,
                target=batch,
                mask=mask_batch,
                window_size=config.ssim_window_size,
                sigma=config.ssim_sigma,
            )
            loss = mse_loss + config.l1_loss_weight * l1_loss + config.ssim_loss_weight * ssim_loss
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * batch.size(0)
            sample_count += batch.size(0)

        average_loss = epoch_loss / max(sample_count, 1)
        losses.append(average_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"[Train] bottleneck={bottleneck_channels:02d} "
                f"epoch={epoch + 1:02d}/{paper_epochs} loss={average_loss:.6f}"
            )

    model.eval()
    return TrainingResult(
        model=model,
        losses=losses,
        bottleneck_channels=bottleneck_channels,
        device=device,
    )


def iterate_wavelet_arrays(coeffs: Sequence[object]) -> List[np.ndarray]:
    """Flatten a wavedec2 coefficient structure into a list of arrays."""

    arrays: List[np.ndarray] = []
    for entry in coeffs:
        if isinstance(entry, tuple):
            arrays.extend([np.asarray(array) for array in entry])
        else:
            arrays.append(np.asarray(entry))
    return arrays


def calculate_empirical_bpp(
    roi_dwt_coeffs: Sequence[object],
    non_roi_latent_tensor: torch.Tensor | np.ndarray,
    original_shape: Tuple[int, int],
    roi_coeff_bits: int = 16,
    latent_bits: int = 8,
) -> float:
    """
    Estimate the empirical bits-per-pixel value of the hybrid representation.

    ROI bits are estimated from the number of non-zero wavelet coefficients after
    thresholding. Non-ROI bits are estimated from the latent tensor size assuming an
    8-bit quantized bottleneck.
    """

    roi_non_zero_coefficients = 0
    for array in iterate_wavelet_arrays(roi_dwt_coeffs):
        roi_non_zero_coefficients += int(np.count_nonzero(np.abs(array) > 1e-12))

    latent_shape = tuple(int(dim) for dim in non_roi_latent_tensor.shape)
    non_roi_elements = int(np.prod(latent_shape))

    total_bits = roi_non_zero_coefficients * roi_coeff_bits + non_roi_elements * latent_bits
    height, width = original_shape
    return float(total_bits / (height * width))


def compress_and_reconstruct_image(
    model: nn.Module,
    image: np.ndarray,
    config: Optional[SDWTConfig] = None,
    detail_threshold_scale: Optional[float] = None,
) -> InferenceResult:
    """
    Run the inference pipeline only.

    The measured runtime includes Wiener filtering, dynamic SVD ROI segmentation,
    DWT/IDWT processing, and one full-image CNN forward pass. It excludes training,
    metric evaluation, plotting, and file writing.
    """

    config = SDWTConfig() if config is None else config
    chosen_detail_scale = config.detail_threshold_scale if detail_threshold_scale is None else detail_threshold_scale
    preprocessor = WienerPreprocessor()
    segmenter = SVDROISegmenter(config)
    runtime_start = time.perf_counter()

    denoised = preprocessor.denoise(image)

    phase_start = time.perf_counter()
    segmentation = segmenter.segment(denoised)
    svd_roi_time = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    roi_only = denoised * segmentation.roi_mask
    coeffs = pywt.wavedec2(
        roi_only.astype(np.float32),
        wavelet=config.wavelet,
        level=config.wavelet_level,
    )
    compressed_coeffs: List[object] = [coeffs[0].astype(np.float32)]
    for detail_bands in coeffs[1:]:
        thresholded_bands = []
        for band in detail_bands:
            band_std = float(np.std(band))
            threshold = chosen_detail_scale * band_std
            thresholded_band = pywt.threshold(band, threshold, mode="hard").astype(np.float32)
            thresholded_bands.append(thresholded_band)
        compressed_coeffs.append(tuple(thresholded_bands))
    dwt_compression_time = time.perf_counter() - phase_start

    non_roi_mask = 1.0 - segmentation.roi_mask
    device = next(model.parameters()).device

    phase_start = time.perf_counter()
    inference_patches, patch_positions = extract_non_roi_patches(
        image=denoised,
        non_roi_mask=non_roi_mask,
        patch_size=config.patch_size,
        stride=config.patch_stride,
        min_mask_ratio=config.inference_non_roi_ratio,
        mask_patches=False,
        max_patches=None,
        seed=config.seed,
    )

    reconstructed_patches: List[np.ndarray] = []
    latent_batches: List[torch.Tensor] = []
    if inference_patches:
        inference_dataset = PatchDataset(inference_patches, patch_positions)
        inference_loader = DataLoader(inference_dataset, batch_size=32, shuffle=False, drop_last=False)

        model.eval()
        with torch.inference_mode():
            for patch_batch in inference_loader:
                # Potential bottleneck: `.to(device)` copies every patch batch to the accelerator.
                patch_batch = patch_batch.to(device)
                reconstructed_batch, latent_batch = model.forward_with_latent(patch_batch)
                # Potential bottleneck: `.cpu().numpy()` copies reconstructed patches back to host memory.
                reconstructed_patches.extend(
                    reconstructed_batch.squeeze(1).detach().cpu().numpy().astype(np.float32)
                )
                latent_batches.append(latent_batch.detach().cpu())

        latent_cpu = torch.cat(latent_batches, dim=0)
    else:
        latent_cpu = torch.zeros((0, getattr(model, "latent_dim", 0)), dtype=torch.float32)
    cnn_forward_time = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    non_roi_reconstruction = stitch_patches(
        reconstructed_patches=reconstructed_patches,
        patch_positions=patch_positions,
        image_shape=image.shape,
        patch_size=config.patch_size,
    )
    non_roi_reconstruction = np.clip(non_roi_reconstruction, 0.0, 1.0).astype(np.float32)

    roi_reconstruction = pywt.waverec2(compressed_coeffs, wavelet=config.wavelet)
    roi_reconstruction = roi_reconstruction[: image.shape[0], : image.shape[1]]
    roi_reconstruction = np.clip(roi_reconstruction, 0.0, 1.0).astype(np.float32)

    if config.fusion_blur_sigma > 0:
        soft_roi_mask = cv2.GaussianBlur(
            segmentation.roi_mask.astype(np.float32),
            (0, 0),
            sigmaX=config.fusion_blur_sigma,
            sigmaY=config.fusion_blur_sigma,
        )
        soft_roi_mask = np.clip(soft_roi_mask, 0.0, 1.0).astype(np.float32)
    else:
        soft_roi_mask = segmentation.roi_mask.astype(np.float32)

    soft_non_roi_mask = np.clip(1.0 - soft_roi_mask, 0.0, 1.0).astype(np.float32)

    final_reconstruction = roi_reconstruction * soft_roi_mask + non_roi_reconstruction * soft_non_roi_mask
    final_reconstruction = np.clip(final_reconstruction, 0.0, 1.0).astype(np.float32)
    non_roi_reconstruction = np.clip(non_roi_reconstruction * non_roi_mask, 0.0, 1.0).astype(np.float32)
    roi_reconstruction = np.clip(roi_reconstruction * segmentation.roi_mask, 0.0, 1.0).astype(np.float32)
    fusion_idwt_time = time.perf_counter() - phase_start

    inference_runtime_seconds = time.perf_counter() - runtime_start

    print(f"[Inference Timing] SVD & ROI Mask Generation: {svd_roi_time:.6f}s")
    print(f"[Inference Timing] DWT Compression (ROI): {dwt_compression_time:.6f}s")
    print(f"[Inference Timing] CNN Forward Pass (Non-ROI): {cnn_forward_time:.6f}s")
    print(f"[Inference Timing] Image Fusion & IDWT Reconstruction: {fusion_idwt_time:.6f}s")
    print(f"[Inference Timing] Total compress_and_reconstruct_image: {inference_runtime_seconds:.6f}s")
    empirical_bpp = calculate_empirical_bpp(
        roi_dwt_coeffs=compressed_coeffs,
        non_roi_latent_tensor=latent_cpu,
        original_shape=image.shape,
        roi_coeff_bits=config.roi_coeff_bits,
        latent_bits=config.latent_bits,
    )

    bottleneck_channels = int(getattr(model, "sweep_bottleneck_channels", latent_cpu.shape[1] if latent_cpu.ndim >= 2 else 0))

    return InferenceResult(
        denoised=denoised,
        roi_mask=segmentation.roi_mask,
        block_eigenvalue_map=segmentation.block_eigenvalue_map,
        window_score_map=segmentation.window_score_map,
        dynamic_svd_threshold=segmentation.dynamic_threshold,
        roi_reconstruction=roi_reconstruction,
        non_roi_reconstruction=non_roi_reconstruction,
        final_reconstruction=final_reconstruction,
        latent_tensor=latent_cpu,
        empirical_bpp=empirical_bpp,
        inference_runtime_seconds=inference_runtime_seconds,
        detail_threshold_scale=chosen_detail_scale,
        bottleneck_channels=bottleneck_channels,
    )


def profile_inference(
    model: nn.Module,
    image: np.ndarray,
    config: Optional[SDWTConfig] = None,
    detail_threshold_scale: Optional[float] = None,
    top_n: int = 20,
) -> InferenceResult:
    """
    Profile a single inference run with cProfile and print the hottest calls.

    Results are shown twice: once sorted by `tottime` and once by `cumtime`.
    """

    profiler = cProfile.Profile()
    profiler.enable()
    result = compress_and_reconstruct_image(
        model=model,
        image=image,
        config=config,
        detail_threshold_scale=detail_threshold_scale,
    )
    profiler.disable()

    for sort_key in ("tottime", "cumtime"):
        stream = io.StringIO()
        stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(sort_key)
        stats.print_stats(top_n)
        print(f"\n=== cProfile Top {top_n} by {sort_key} ===")
        print(stream.getvalue())

    return result


class Visualizer:
    """All matplotlib-based visualization utilities used by this script."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_segmentation(self, original: np.ndarray, roi_mask: np.ndarray) -> Path:
        """Save the side-by-side segmentation figure requested by the paper reproduction."""

        output_path = self.output_dir / "segmentation_process.png"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        axes[0].imshow(original, cmap="gray")
        axes[0].set_title("Original Slice")
        axes[0].axis("off")

        axes[1].imshow(roi_mask, cmap="gray")
        axes[1].set_title("Dynamic SVD ROI Mask")
        axes[1].axis("off")

        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_reconstruction_overview(self, original: np.ndarray, inference_result: InferenceResult) -> Path:
        """Save an overview of the major reconstruction stages."""

        output_path = self.output_dir / "reconstruction_overview.png"
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        panels = [
            (original, "Original"),
            (inference_result.denoised, "Wiener Filtered"),
            (inference_result.roi_mask, "ROI Mask"),
            (inference_result.roi_reconstruction, "ROI via DWT/IDWT"),
            (inference_result.non_roi_reconstruction, "Non-ROI via CNN"),
            (inference_result.final_reconstruction, "Final Reconstruction"),
        ]

        for axis, (image, title) in zip(axes.ravel(), panels):
            axis.imshow(image, cmap="gray")
            axis.set_title(title)
            axis.axis("off")

        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_training_losses(self, training_results: Sequence[TrainingResult]) -> Path:
        """Save one training-loss curve per bottleneck width."""

        output_path = self.output_dir / "cnn_training_losses.png"
        fig, ax = plt.subplots(figsize=(8, 4))
        max_epochs = 1

        for result in training_results:
            epochs = np.arange(1, len(result.losses) + 1)
            max_epochs = max(max_epochs, len(result.losses))
            ax.plot(
                epochs,
                result.losses,
                linewidth=2,
                marker="o",
                markersize=6,
                label=f"Bottleneck={result.bottleneck_channels}",
            )

            if len(result.losses) == 1:
                ax.annotate(
                    f"{result.losses[0]:.4f}",
                    (epochs[0], result.losses[0]),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=9,
                )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Non-ROI Autoencoder Training")
        if max_epochs == 1:
            ax.set_xlim(0.5, 1.5)
            ax.set_xticks([1])
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_non_roi_reconstruction_quality(
        self,
        original: np.ndarray,
        roi_mask: np.ndarray,
        non_roi_reconstruction: np.ndarray,
        training_losses: Sequence[float],
    ) -> Path:
        """Save a 4-panel quality figure focused only on the non-ROI reconstruction."""

        output_path = self.output_dir / "non_roi_reconstruction_quality.png"
        original_non_roi = original * (1.0 - roi_mask)
        reconstructed_non_roi = np.clip(non_roi_reconstruction, 0.0, 1.0)
        error_map = np.abs(original_non_roi - reconstructed_non_roi)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].imshow(original_non_roi, cmap="gray")
        axes[0, 0].set_title("Original Non-ROI")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(reconstructed_non_roi, cmap="gray")
        axes[0, 1].set_title("CNN-Reconstructed Non-ROI")
        axes[0, 1].axis("off")

        error_plot = axes[1, 0].imshow(error_map, cmap="hot")
        axes[1, 0].set_title("Absolute Error Map")
        axes[1, 0].axis("off")
        fig.colorbar(error_plot, ax=axes[1, 0], fraction=0.046, pad=0.04)

        epochs = np.arange(1, len(training_losses) + 1)
        axes[1, 1].plot(epochs, training_losses, color="#D62728", linewidth=2, marker="o", markersize=3)
        axes[1, 1].set_title("50-Epoch Training Loss")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("MSE Loss")
        axes[1, 1].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_true_performance(self, records: Sequence[SweepRecord]) -> Path:
        """Plot actual measured SDWTCNN metrics against empirical BPP."""

        output_path = self.output_dir / "sdwtcnn_true_performance.png"
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        metrics = [
            ("rmse", "RMSE"),
            ("psnr", "PSNR"),
            ("ssim", "SSIM"),
            ("wpsnr", "WPSNR"),
        ]

        unique_channels = sorted({record.bottleneck_channels for record in records})
        colors = plt.cm.viridis(np.linspace(0.15, 0.90, len(unique_channels)))

        for axis, (field_name, title) in zip(axes.ravel(), metrics):
            for color, channels in zip(colors, unique_channels):
                subset = [record for record in records if record.bottleneck_channels == channels]
                subset = sorted(subset, key=lambda item: item.empirical_bpp)
                bpp_values = [record.empirical_bpp for record in subset]
                metric_values = [getattr(record, field_name) for record in subset]
                axis.plot(bpp_values, metric_values, marker="o", linewidth=2, color=color, label=f"C={channels}")
                for record in subset:
                    axis.annotate(
                        f"{record.detail_threshold_scale:.1f}",
                        (record.empirical_bpp, getattr(record, field_name)),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=8,
                    )

            axis.set_title(title)
            axis.set_xlabel("Empirical BPP")
            axis.set_ylabel(title)
            axis.grid(alpha=0.3)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=max(1, len(unique_channels)), bbox_to_anchor=(0.5, 1.02))
        fig.suptitle("SDWTCNN: True Metric vs. Empirical BPP", y=1.05)
        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path


def save_reconstructed_image(image: np.ndarray, output_dir: Path) -> Path:
    """Save the best reconstructed image as a PNG file."""

    output_path = output_dir / "sdwtcnn_reconstruction.png"
    cv2.imwrite(str(output_path), to_uint8(image))
    return output_path


def save_sweep_records_csv(records: Sequence[SweepRecord], output_dir: Path) -> Path:
    """Persist the parameter-sweep table to CSV for later analysis."""

    output_path = output_dir / "sdwtcnn_sweep_results.csv"
    fieldnames = list(asdict(records[0]).keys()) if records else []

    with output_path.open("w", newline="", encoding="utf-8") as file_pointer:
        writer = csv.DictWriter(file_pointer, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    return output_path


def save_evaluation_rows_csv(rows: Sequence[Dict[str, object]], output_dir: Path) -> Path:
    """Persist per-slice held-out evaluation results to CSV."""

    output_path = output_dir / "sdwtcnn_evaluation_rows.csv"
    fieldnames = list(rows[0].keys()) if rows else []

    with output_path.open("w", newline="", encoding="utf-8") as file_pointer:
        writer = csv.DictWriter(file_pointer, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return output_path


def print_sweep_summary(records: Sequence[SweepRecord]) -> None:
    """Print a compact console summary of all sweep configurations."""

    print("\n=== SDWTCNN Sweep Summary ===")
    for record in sorted(records, key=lambda item: (item.bottleneck_channels, item.detail_threshold_scale)):
        print(
            "channels={:>2d}  dwt_scale={:>3.1f}  bpp={:>6.3f}  "
            "PSNR={:>7.3f}  SSIM={:>6.4f}  WPSNR={:>7.3f}  runtime={:>6.4f}s".format(
                record.bottleneck_channels,
                record.detail_threshold_scale,
                record.empirical_bpp,
                record.psnr,
                record.ssim,
                record.wpsnr,
                record.inference_runtime_seconds,
            )
        )


def choose_representative_index(rows: Sequence[Dict[str, object]]) -> int:
    """Choose a median-quality evaluation slice for visualization."""

    if not rows:
        return 0

    ordered = sorted(enumerate(rows), key=lambda item: float(item[1]["PSNR"]))
    return int(ordered[len(ordered) // 2][0])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset paths and experiment overrides."""

    parser = argparse.ArgumentParser(description="Paper-level SDWTCNN reproduction for BraTS-like MRI slices.")
    parser.add_argument("--train-path", type=str, default=None, help="Path to a NIfTI file or a directory of NIfTI files used for training.")
    parser.add_argument("--infer-path", type=str, default=None, help="Path to a NIfTI file or a directory of NIfTI files used for inference.")
    parser.add_argument("--train-slice-index", type=int, default=None, help="Axial slice index for training.")
    parser.add_argument("--infer-slice-index", type=int, default=None, help="Axial slice index for inference.")
    parser.add_argument("--image-size", type=int, default=256, choices=[256, 512], help="Output slice size.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of CNN training epochs.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory used to store all outputs.")
    parser.add_argument("--seg-path", type=str, default=None, help="Optional directory containing paired BraTS segmentation volumes for tumor-aware evaluation.")
    parser.add_argument("--max-training-volumes", type=int, default=16, help="Maximum number of volumes used for training when a directory is provided.")
    parser.add_argument("--heldout-test-volumes", type=int, default=4, help="Number of held-out volumes used for evaluation when infer-path is omitted.")
    parser.add_argument("--evaluation-slices-per-volume", type=int, default=3, help="Number of evaluation slices loaded from each held-out volume.")
    parser.add_argument(
        "--evaluation-slice-selection",
        type=str,
        default="centered",
        choices=["uniform", "centered"],
        help="Slice selection strategy for held-out evaluation volumes.",
    )
    parser.add_argument("--bottleneck-channels", type=int, default=4, help="Single bottleneck width used when --full-sweep is disabled.")
    parser.add_argument("--detail-threshold-scale", type=float, default=1.1, help="Single DWT threshold scale used when --full-sweep is disabled.")
    parser.add_argument("--full-sweep", action="store_true", help="Run the full bottleneck/DWT sweep instead of a single held-out experiment.")
    parser.add_argument("--profile-best", action="store_true", help="Profile the best configuration after the experiment finishes.")
    parser.add_argument("--prefer-tumor-slices", action="store_true", help="When segmentation masks are available, evaluate held-out volumes only on slices containing tumor labels.")
    return parser.parse_args()


def main() -> None:
    """Main experiment entry point."""

    args = parse_args()
    if args.epochs != 50:
        print("[Train] Paper reproduction mode enforces 50 epochs. Ignoring the provided --epochs value.")

    config = SDWTConfig(
        image_size=(args.image_size, args.image_size),
        epochs=50,
        max_training_volumes=args.max_training_volumes,
        heldout_test_volumes=args.heldout_test_volumes,
        evaluation_slices_per_volume=args.evaluation_slices_per_volume,
        evaluation_slice_selection=args.evaluation_slice_selection,
        output_dir=args.output_dir,
    )
    set_seed(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_source_paths = resolve_nifti_paths(args.train_path)
    inference_paths = resolve_nifti_paths(args.infer_path)

    heldout_mode = bool(training_source_paths) and args.infer_path is None and len(training_source_paths) > 1
    if heldout_mode:
        train_volume_paths, test_volume_paths = split_train_test_paths(
            paths=training_source_paths,
            max_training_volumes=config.max_training_volumes,
            heldout_test_volumes=config.heldout_test_volumes,
        )

        training_images: List[np.ndarray] = []
        for path in train_volume_paths:
            training_images.extend(
                load_brats_volume_slices(
                    file_path=path,
                    image_size=config.image_size,
                    num_slices=config.training_slices_per_volume,
                    min_foreground_ratio=config.min_slice_foreground_ratio,
                    selection_strategy="uniform",
                )
            )

        evaluation_items = load_evaluation_items(
            paths=test_volume_paths,
            image_size=config.image_size,
            evaluation_slices_per_volume=config.evaluation_slices_per_volume,
            min_slice_foreground_ratio=config.min_slice_foreground_ratio,
            selection_strategy=config.evaluation_slice_selection,
            segmentation_dir=args.seg_path,
            prefer_tumor_slices=args.prefer_tumor_slices,
        )
        experiment_mode = "heldout_reproduction"
        inference_source = f"heldout::{len(test_volume_paths)} volumes"
        print(f"[Data] train volumes: {len(train_volume_paths)}")
        print(f"[Data] held-out volumes: {len(test_volume_paths)}")
    else:
        training_images = load_training_images(
            input_path=args.train_path,
            slice_index=args.train_slice_index,
            image_size=config.image_size,
            max_volumes=config.max_training_volumes,
            training_slices_per_volume=config.training_slices_per_volume,
            min_slice_foreground_ratio=config.min_slice_foreground_ratio,
            seed=config.seed,
            mock_training_slice_count=config.mock_training_slice_count,
        )

        if inference_paths:
            inference_image = load_brats_slice(
                inference_paths[0],
                slice_index=args.infer_slice_index,
                image_size=config.image_size,
            )
            inference_source = str(inference_paths[0])
        else:
            inference_image = create_mock_brats_slice(config.image_size)
            inference_source = "mock_slice"

        evaluation_items = [(inference_source, inference_image)]
        experiment_mode = "single_image"

    print(f"[Data] training slices: {len(training_images)}")
    print(f"[Data] inference source: {inference_source}")
    print(f"[Data] evaluation slices: {len(evaluation_items)}")
    print(f"[Mode] {experiment_mode}")
    if heldout_mode and args.prefer_tumor_slices:
        print("[Mode] tumor-aware held-out slice selection is enabled.")
    print(f"[Config] dynamic SVD percentile: top {config.svd_top_percentile:.1f}%")

    bottleneck_values = list(config.bottleneck_channel_sweep) if args.full_sweep else [int(args.bottleneck_channels)]
    detail_threshold_values = list(config.detail_threshold_sweep) if args.full_sweep else [float(args.detail_threshold_scale)]

    training_results: List[TrainingResult] = []
    records: List[SweepRecord] = []
    evaluation_rows: List[Dict[str, object]] = []
    best_inference: Optional[InferenceResult] = None
    best_training_result: Optional[TrainingResult] = None
    best_detail_threshold_scale: Optional[float] = None
    best_reference_image: Optional[np.ndarray] = None
    best_reference_label: Optional[str] = None
    best_metric = -float("inf")

    for bottleneck_channels in bottleneck_values:
        training_result = train_non_roi_autoencoder(training_images, config, bottleneck_channels)
        training_results.append(training_result)

        for detail_threshold_scale in detail_threshold_values:
            config_rows: List[Dict[str, object]] = []
            config_visuals: List[Tuple[str, np.ndarray, InferenceResult]] = []

            for label, evaluation_image in evaluation_items:
                inference_result = compress_and_reconstruct_image(
                    model=training_result.model,
                    image=evaluation_image,
                    config=config,
                    detail_threshold_scale=detail_threshold_scale,
                )

                metrics = evaluate_metrics(
                    original=evaluation_image,
                    reconstructed=inference_result.final_reconstruction,
                    roi_mask=inference_result.roi_mask,
                    roi_weight=config.roi_weight,
                )
                row = {
                    "source": label,
                    "bottleneck_channels": bottleneck_channels,
                    "detail_threshold_scale": detail_threshold_scale,
                    "svd_dynamic_threshold": inference_result.dynamic_svd_threshold,
                    "roi_ratio": float(np.mean(inference_result.roi_mask)),
                    "empirical_bpp": inference_result.empirical_bpp,
                    "inference_runtime_seconds": inference_result.inference_runtime_seconds,
                    "RMSE": metrics["RMSE"],
                    "PSNR": metrics["PSNR"],
                    "SSIM": metrics["SSIM"],
                    "WPSNR": metrics["WPSNR"],
                }
                config_rows.append(row)
                config_visuals.append((label, evaluation_image, inference_result))

            evaluation_rows.extend(config_rows)
            record = SweepRecord(
                bottleneck_channels=bottleneck_channels,
                detail_threshold_scale=detail_threshold_scale,
                svd_dynamic_threshold=float(np.mean([float(row["svd_dynamic_threshold"]) for row in config_rows])),
                roi_ratio=float(np.mean([float(row["roi_ratio"]) for row in config_rows])),
                empirical_bpp=float(np.mean([float(row["empirical_bpp"]) for row in config_rows])),
                inference_runtime_seconds=float(np.mean([float(row["inference_runtime_seconds"]) for row in config_rows])),
                rmse=float(np.mean([float(row["RMSE"]) for row in config_rows])),
                psnr=float(np.mean([float(row["PSNR"]) for row in config_rows])),
                ssim=float(np.mean([float(row["SSIM"]) for row in config_rows])),
                wpsnr=float(np.mean([float(row["WPSNR"]) for row in config_rows])),
                sample_count=len(config_rows),
            )
            records.append(record)

            if record.psnr > best_metric:
                best_metric = record.psnr
                best_training_result = training_result
                best_detail_threshold_scale = detail_threshold_scale
                representative_index = choose_representative_index(config_rows)
                best_reference_label, best_reference_image, best_inference = config_visuals[representative_index]

    if (
        best_inference is None
        or best_training_result is None
        or best_detail_threshold_scale is None
        or best_reference_image is None
        or best_reference_label is None
    ):
        raise RuntimeError("No inference results were produced.")

    if args.profile_best:
        print("\n=== Profiling Best Inference Configuration ===")
        best_inference = profile_inference(
            model=best_training_result.model,
            image=best_reference_image,
            config=config,
            detail_threshold_scale=best_detail_threshold_scale,
        )

    visualizer = Visualizer(output_dir=output_dir)
    segmentation_path = visualizer.plot_segmentation(best_reference_image, best_inference.roi_mask)
    overview_path = visualizer.plot_reconstruction_overview(best_reference_image, best_inference)
    training_loss_path = visualizer.plot_training_losses(training_results)
    non_roi_quality_path = visualizer.plot_non_roi_reconstruction_quality(
        original=best_reference_image,
        roi_mask=best_inference.roi_mask,
        non_roi_reconstruction=best_inference.non_roi_reconstruction,
        training_losses=best_training_result.losses,
    )
    true_performance_path = visualizer.plot_true_performance(records)
    reconstruction_path = save_reconstructed_image(best_inference.final_reconstruction, output_dir)
    csv_path = save_sweep_records_csv(records, output_dir)
    evaluation_csv_path = save_evaluation_rows_csv(evaluation_rows, output_dir)

    print_sweep_summary(records)
    print("\n=== Best Configuration ===")
    print(
        f"channels={best_inference.bottleneck_channels}, "
        f"dwt_scale={best_inference.detail_threshold_scale:.2f}, "
        f"bpp={best_inference.empirical_bpp:.4f}, "
        f"runtime={best_inference.inference_runtime_seconds:.4f}s, "
        f"dynamic_svd_threshold={best_inference.dynamic_svd_threshold:.6f}"
    )
    print(f"representative_slice={best_reference_label}")
    print("\n=== Generated Files ===")
    print(segmentation_path)
    print(overview_path)
    print(training_loss_path)
    print(non_roi_quality_path)
    print(true_performance_path)
    print(reconstruction_path)
    print(csv_path)
    print(evaluation_csv_path)


if __name__ == "__main__":
    # Run the full experiment, then profile the best inference configuration.
    main()
