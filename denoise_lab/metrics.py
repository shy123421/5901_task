"""RGB metrics: per-image, data_range=1, no border shaving."""
import math
import numpy as np
from scipy.ndimage import correlate
from skimage.metrics import structural_similarity


METRIC_POLICY = dict(schema=1, space="RGB", data_range=1., border_crop=0,
    primary_output="clip [0,1]", noise_input="unclipped float32 AWGN",
    ssim=dict(win_size=11, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, channel_axis=-1),
    aggregation="noise repeats within image, then images equally; training seeds separately")


def psnr(prediction, clean):
    error = float(np.mean((np.asarray(prediction, dtype=np.float64)-clean)**2))
    # Perfect matches are explicitly represented as null in JSON; no fictitious cap.
    return None if error == 0 else -10*math.log10(error)


def gradients(image):
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)/8.
    return np.stack([correlate(image, kernel[:, :, None], mode="mirror"),
                     correlate(image, kernel.T[:, :, None], mode="mirror")], -1)


def image_metrics(prediction, clean, edge_threshold=.08, flat_threshold=.01):
    prediction = np.asarray(prediction, dtype=np.float32)
    clean = np.asarray(clean, dtype=np.float32)
    if prediction.shape != clean.shape or prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError("Metrics require matching HWC RGB float images")
    if min(clean.shape[:2]) < 11 or not np.isfinite(prediction).all() or not np.isfinite(clean).all():
        raise ValueError("Nonfinite / too-small metric input")
    clipped = prediction.clip(0, 1)
    grad_clean, grad_prediction = gradients(clean), gradients(clipped)
    magnitude = np.sqrt((grad_clean**2).sum(-1)).mean(-1)
    edge, flat = magnitude >= edge_threshold, magnitude <= flat_threshold
    grad_error = np.abs(grad_prediction-grad_clean).mean((2, 3))
    residual = (clipped-clean)[flat]
    return dict(psnr=psnr(clipped, clean), raw_psnr=psnr(prediction, clean),
        ssim=float(structural_similarity(clipped, clean, data_range=1., **METRIC_POLICY["ssim"])),
        edge_mae=float(grad_error[edge].mean()) if edge.any() else None,
        flat_std=float(residual.std()) if len(residual) else None,
        flat_bias=float(residual.mean()) if len(residual) else None,
        edge_pixels=int(edge.sum()), flat_pixels=int(flat.sum()))


def average_metrics(rows):
    result = {}
    for key in ("psnr", "raw_psnr", "ssim", "edge_mae", "flat_std", "flat_bias"):
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
        result[key+"_n"] = len(values)
    return result


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["sigma"], row["image_id"]), []).append(row)
    per_image = [dict(dataset=key[0], sigma=key[1], image_id=key[2], repeats=len(values), **average_metrics(values))
                 for key, values in sorted(groups.items())]
    summaries = {}
    for row in per_image:
        summaries.setdefault((row["dataset"], row["sigma"]), []).append(row)
    means = [dict(dataset=key[0], sigma=key[1], images=len(values), **average_metrics(values))
             for key, values in sorted(summaries.items())]
    return per_image, means


def estimate_sigma(noisy):
    """Orthonormal 2x2 Haar HH MAD; fine textures can bias this estimator."""
    h, w = noisy.shape[:2]
    image = noisy[:h//2*2, :w//2*2]
    hh = (image[::2, ::2]-image[1::2, ::2]-image[::2, 1::2]+image[1::2, 1::2])/2.
    return float(np.median(np.abs(hh))/0.6744897501960817*255.)
