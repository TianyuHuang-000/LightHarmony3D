#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image quality metrics calculation module.

Follows MILo training metrics methodology:
- Images in [0, 1] float32 range
- MSE computed on normalized values
- PSNR: 20 * log10(1.0 / sqrt(MSE))
- SSIM: RGB channel-wise with 11x11 Gaussian window
- LPIPS: VGG-based perceptual metric (package lpipsPyTorch, as in the 3DGS / MILo evaluation code;
  compute_lpips returns None when torch or lpipsPyTorch is unavailable)

Can be used standalone or imported as a module.
"""

import logging
import numpy as np
import cv2
from pathlib import Path
import json
import argparse

logger = logging.getLogger(__name__)

# Global LPIPS model (lazy loaded)
_lpips_model = None
_torch_available = None


def load_image(path):
    """
    Load image as float32 RGB in range [0, 1].
    Matches MILo's image loading convention.

    Args:
        path: Path to image file

    Returns:
        np.ndarray: RGB image (H, W, 3) with values in [0, 1]
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")

    img = img.astype(np.float32) / 255.0

    # Handle different channel counts
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        # Convert RGBA to RGB (blend with white background)
        rgb = img[..., :3]
        alpha = img[..., 3:4]
        img = rgb * alpha + (1 - alpha)

    # Convert BGR to RGB
    if img.shape[2] == 3:
        img = img[..., ::-1]

    return img


def compute_mse(pred, gt):
    """
    Compute Mean Squared Error following MILo methodology.

    MSE = mean((pred - gt)^2) where values are in [0, 1]

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]

    Returns:
        float: MSE value
    """
    return float(np.mean((pred - gt) ** 2))


def compute_psnr(pred, gt):
    """
    Compute Peak Signal-to-Noise Ratio following MILo methodology.

    PSNR = 20 * log10(1.0 / sqrt(MSE))

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]

    Returns:
        float: PSNR value in dB
    """
    mse = compute_mse(pred, gt)
    if mse == 0:
        return float('inf')
    return float(20 * np.log10(1.0 / np.sqrt(mse)))


def compute_ssim(pred, gt, window_size=11):
    """
    Compute Structural Similarity Index following MILo methodology.

    Uses 11x11 Gaussian window, computed on RGB channels.
    Based on MILo's utils/loss_utils.py implementation.

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]
        window_size: Size of Gaussian window (default: 11)

    Returns:
        float: SSIM value
    """
    from scipy.ndimage import gaussian_filter

    C1 = (0.01) ** 2
    C2 = (0.03) ** 2

    # Process each channel
    ssim_channels = []
    for i in range(3):
        img1 = pred[:, :, i]
        img2 = gt[:, :, i]

        # Compute local means
        mu1 = gaussian_filter(img1, sigma=1.5)
        mu2 = gaussian_filter(img2, sigma=1.5)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        # Compute local variances and covariance
        sigma1_sq = gaussian_filter(img1 ** 2, sigma=1.5) - mu1_sq
        sigma2_sq = gaussian_filter(img2 ** 2, sigma=1.5) - mu2_sq
        sigma12 = gaussian_filter(img1 * img2, sigma=1.5) - mu1_mu2

        # SSIM formula
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        ssim_channels.append(ssim_map.mean())

    return float(np.mean(ssim_channels))


def compute_mae(pred, gt):
    """
    Compute Mean Absolute Error.

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]

    Returns:
        float: MAE value
    """
    return float(np.mean(np.abs(pred - gt)))


def compute_nrmse(pred, gt):
    """
    Compute Normalized Root Mean Squared Error.

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]

    Returns:
        float: NRMSE value
    """
    mse = compute_mse(pred, gt)
    rmse = np.sqrt(mse)
    # Normalize by range [0, 1]
    nrmse = rmse / 1.0
    return float(nrmse)


def _check_torch_available():
    """Check if PyTorch is available for LPIPS computation."""
    global _torch_available
    if _torch_available is None:
        try:
            import torch
            _torch_available = True
        except ImportError:
            _torch_available = False
    return _torch_available


def _get_lpips_model():
    """Get or initialize LPIPS model (lazy loading)."""
    global _lpips_model

    if not _check_torch_available():
        return None

    if _lpips_model is None:
        try:
            import torch
            from lpipsPyTorch import lpips

            # Initialize LPIPS model on GPU if available
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            _lpips_model = {'device': device, 'lpips_fn': lpips}

        except Exception as e:
            logger.warning("Failed to initialize LPIPS: %s", e)
            return None

    return _lpips_model


def compute_lpips(pred, gt):
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity) following MILo methodology.

    Uses VGG network as backbone, matching MILo's training metrics.
    Based on MILo's metrics.py implementation.

    Args:
        pred: Predicted image (H, W, 3) in [0, 1]
        gt: Ground truth image (H, W, 3) in [0, 1]

    Returns:
        float: LPIPS value (lower is better), or None if torch not available
    """
    model = _get_lpips_model()
    if model is None:
        return None

    try:
        import torch
        import torchvision.transforms.functional as tf

        device = model['device']
        lpips_fn = model['lpips_fn']

        # Make copies to ensure contiguous arrays (avoid negative stride issues)
        pred = np.ascontiguousarray(pred)
        gt = np.ascontiguousarray(gt)

        # Convert numpy arrays to torch tensors
        # Shape: (H, W, 3) -> (1, 3, H, W)
        pred_tensor = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float().to(device)
        gt_tensor = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).float().to(device)

        # Compute LPIPS using VGG network (matching MILo's default)
        with torch.no_grad():
            lpips_value = lpips_fn(pred_tensor, gt_tensor, net_type='vgg')

        return float(lpips_value.item())

    except Exception as e:
        logger.warning("LPIPS computation failed: %s", e)
        return None


def compute_all_metrics(pred_path, gt_path, include_lpips=True):
    """
    Compute all metrics between predicted and ground truth images.

    Args:
        pred_path: Path to predicted image
        gt_path: Path to ground truth image
        include_lpips: Whether to compute LPIPS (requires PyTorch)

    Returns:
        dict: Dictionary containing all metrics, or None on error
    """
    try:
        pred = load_image(pred_path)
        gt = load_image(gt_path)

        # Check if images have the same shape
        if pred.shape != gt.shape:
            logger.warning("Image shape mismatch. Pred: %s, GT: %s", pred.shape, gt.shape)
            # Resize pred to match gt
            gt_h, gt_w = gt.shape[:2]
            pred_bgr = cv2.cvtColor((pred * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            pred_bgr = cv2.resize(pred_bgr, (gt_w, gt_h))
            pred = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        metrics = {
            'mse': compute_mse(pred, gt),
            'psnr': compute_psnr(pred, gt),
            'ssim': compute_ssim(pred, gt),
            'mae': compute_mae(pred, gt),
            'nrmse': compute_nrmse(pred, gt)
        }

        # Add LPIPS if requested and available
        if include_lpips:
            lpips_value = compute_lpips(pred, gt)
            if lpips_value is not None:
                metrics['lpips'] = lpips_value

        return metrics

    except Exception as e:
        logger.error("Error computing metrics for %s vs %s: %s", pred_path, gt_path, e)
        return None


def save_metrics_json(metrics_dict, output_path):
    """
    Save metrics dictionary to JSON file with nice formatting.

    Args:
        metrics_dict: Dictionary containing metrics
        output_path: Path to output JSON file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    logger.info("Metrics saved to: %s", output_path)


def save_metrics_txt(metrics_dict, output_path):
    """
    Save metrics dictionary to human-readable text file.

    Args:
        metrics_dict: Dictionary containing metrics
        output_path: Path to output text file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("IMAGE QUALITY METRICS (MILo Standard)\n")
        f.write("=" * 80 + "\n\n")

        # Per-camera metrics
        if 'per_camera' in metrics_dict:
            f.write("PER-CAMERA METRICS:\n")
            f.write("-" * 80 + "\n")

            for cam_id, metrics in sorted(metrics_dict['per_camera'].items()):
                f.write(f"\nCamera {cam_id}:\n")
                if metrics is None:
                    f.write("  ERROR: Failed to compute metrics\n")
                else:
                    f.write(f"  MSE:   {metrics['mse']:.6f}\n")
                    f.write(f"  PSNR:  {metrics['psnr']:.4f} dB\n")
                    f.write(f"  SSIM:  {metrics['ssim']:.4f}\n")
                    if 'lpips' in metrics:
                        f.write(f"  LPIPS: {metrics['lpips']:.4f}\n")
                    f.write(f"  MAE:   {metrics['mae']:.6f}\n")
                    f.write(f"  NRMSE: {metrics['nrmse']:.6f}\n")

        # Average metrics
        if 'average' in metrics_dict and metrics_dict['average'] is not None:
            f.write("\n" + "=" * 80 + "\n")
            f.write("AVERAGE METRICS (across all cameras):\n")
            f.write("=" * 80 + "\n")
            avg = metrics_dict['average']
            f.write(f"  MSE:   {avg['mse']:.6f}\n")
            f.write(f"  PSNR:  {avg['psnr']:.4f} dB\n")
            f.write(f"  SSIM:  {avg['ssim']:.4f}\n")
            if 'lpips' in avg:
                f.write(f"  LPIPS: {avg['lpips']:.4f}\n")
            f.write(f"  MAE:   {avg['mae']:.6f}\n")
            f.write(f"  NRMSE: {avg['nrmse']:.6f}\n")

        f.write("\n" + "=" * 80 + "\n")

    logger.info("Metrics report saved to: %s", output_path)


def compute_average_metrics(per_camera_metrics):
    """
    Compute average metrics across all cameras.

    Args:
        per_camera_metrics: Dictionary mapping camera IDs to their metrics

    Returns:
        dict: Average metrics, or None if no valid metrics
    """
    valid_metrics = [m for m in per_camera_metrics.values() if m is not None]

    if not valid_metrics:
        return None

    avg_metrics = {}

    # Standard metrics (always present)
    for key in ['mse', 'psnr', 'ssim', 'mae', 'nrmse']:
        values = [m[key] for m in valid_metrics]
        avg_metrics[key] = float(np.mean(values))

    # LPIPS (optional, only if all valid metrics have it)
    lpips_values = [m.get('lpips') for m in valid_metrics if 'lpips' in m]
    if lpips_values and len(lpips_values) == len(valid_metrics):
        avg_metrics['lpips'] = float(np.mean(lpips_values))

    return avg_metrics


def evaluate_predictions(pred_dir, gt_dir, camera_ids, output_dir,
                        pred_suffix='_composite_refine.png',
                        gt_suffix='.png'):
    """
    Evaluate predictions against ground truth for multiple cameras.

    Args:
        pred_dir: Directory containing predicted images
        gt_dir: Directory containing ground truth images
        camera_ids: List of camera IDs to evaluate
        output_dir: Directory to save metrics reports
        pred_suffix: Suffix for predicted image files
        gt_suffix: Suffix for ground truth image files

    Returns:
        dict: Complete metrics dictionary with per-camera and average metrics
    """
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_camera_metrics = {}

    logger.info("COMPUTING IMAGE QUALITY METRICS (MILo Standard)")

    for cam_id in camera_ids:
        logger.info("Camera %s:", cam_id)

        # Find predicted image
        pred_path = pred_dir / f"render_cam{cam_id}{pred_suffix}"

        # Find ground truth image
        # Try different naming patterns
        gt_patterns = [
            gt_dir / f"{cam_id:04d}{gt_suffix}",  # 0841.png
            gt_dir / f"{cam_id}{gt_suffix}",      # 841.png
            gt_dir / f"cam{cam_id}{gt_suffix}",   # cam841.png
            gt_dir / f"camera_{cam_id}{gt_suffix}", # camera_841.png
        ]

        gt_path = None
        for pattern in gt_patterns:
            if pattern.exists():
                gt_path = pattern
                break

        if not pred_path.exists():
            logger.warning("Predicted image not found: %s", pred_path)
            per_camera_metrics[cam_id] = None
            continue

        if gt_path is None:
            logger.warning("Ground truth image not found for camera %s", cam_id)
            per_camera_metrics[cam_id] = None
            continue

        logger.info("  Pred: %s", pred_path.name)
        logger.info("  GT:   %s", gt_path.name)

        metrics = compute_all_metrics(pred_path, gt_path)
        per_camera_metrics[cam_id] = metrics

        if metrics is not None:
            logger.info("  MSE: %.6f  PSNR: %.4f dB  SSIM: %.4f  MAE: %.6f  NRMSE: %.6f",
                        metrics['mse'], metrics['psnr'], metrics['ssim'],
                        metrics['mae'], metrics['nrmse'])
            if 'lpips' in metrics:
                logger.info("  LPIPS: %.4f", metrics['lpips'])

    # Compute average metrics
    avg_metrics = compute_average_metrics(per_camera_metrics)

    if avg_metrics is not None:
        logger.info("AVERAGE METRICS: MSE=%.6f  PSNR=%.4f dB  SSIM=%.4f  MAE=%.6f  NRMSE=%.6f",
                    avg_metrics['mse'], avg_metrics['psnr'], avg_metrics['ssim'],
                    avg_metrics['mae'], avg_metrics['nrmse'])
        if 'lpips' in avg_metrics:
            logger.info("  LPIPS: %.4f", avg_metrics['lpips'])

    # Prepare results dictionary
    results = {
        'per_camera': per_camera_metrics,
        'average': avg_metrics
    }

    # Save to JSON
    json_path = output_dir / 'metrics.json'
    save_metrics_json(results, json_path)

    # Save to text
    txt_path = output_dir / 'metrics_report.txt'
    save_metrics_txt(results, txt_path)

    return results


def main():
    """Command-line interface for standalone usage."""
    parser = argparse.ArgumentParser(
        description='Compute image quality metrics (MILo Standard)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two images
  python -m lightharmony3d.evaluation.metrics pred.png gt.png

  # Compare two images and save to JSON
  python -m lightharmony3d.evaluation.metrics pred.png gt.png --output metrics.json

  # Batch evaluation
  python -m lightharmony3d.evaluation.metrics --pred-dir renders/refined --gt-dir data/images \\
                    --cameras 841 905 --output-dir metrics/
        """
    )

    parser.add_argument('pred', nargs='?', type=str, help='Path to predicted image')
    parser.add_argument('gt', nargs='?', type=str, help='Path to ground truth image')
    parser.add_argument('--output', '-o', type=str, help='Output JSON file')

    # Batch mode
    parser.add_argument('--pred-dir', type=str, help='Directory containing predicted images')
    parser.add_argument('--gt-dir', type=str, help='Directory containing ground truth images')
    parser.add_argument('--cameras', nargs='+', type=int, help='Camera IDs to evaluate')
    parser.add_argument('--output-dir', type=str, help='Output directory for metrics')
    parser.add_argument('--pred-suffix', type=str, default='_composite_refine.png',
                       help='Suffix for predicted images (default: _composite_refine.png)')
    parser.add_argument('--gt-suffix', type=str, default='.png',
                       help='Suffix for GT images (default: .png)')

    args = parser.parse_args()

    # Batch mode
    if args.pred_dir and args.gt_dir and args.cameras:
        output_dir = args.output_dir or 'metrics'
        evaluate_predictions(
            pred_dir=args.pred_dir,
            gt_dir=args.gt_dir,
            camera_ids=args.cameras,
            output_dir=output_dir,
            pred_suffix=args.pred_suffix,
            gt_suffix=args.gt_suffix
        )
        return 0

    # Single image mode
    if not args.pred or not args.gt:
        parser.print_help()
        return 1

    try:
        metrics = compute_all_metrics(args.pred, args.gt)

        if metrics is None:
            return 1

        # Print results
        logger.info("IMAGE QUALITY METRICS (MILo Standard)")
        logger.info("Predicted: %s", args.pred)
        logger.info("Ground Truth: %s", args.gt)
        logger.info("MSE: %.6f  PSNR: %.4f dB  SSIM: %.4f  MAE: %.6f  NRMSE: %.6f",
                    metrics['mse'], metrics['psnr'], metrics['ssim'],
                    metrics['mae'], metrics['nrmse'])
        if 'lpips' in metrics:
            logger.info("LPIPS: %.4f", metrics['lpips'])

        # Save if requested
        if args.output:
            save_metrics_json({'metrics': metrics}, args.output)

        return 0

    except Exception as e:
        logger.error("Error: %s", e)
        return 1


if __name__ == "__main__":
    exit(main())
