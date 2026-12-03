import torch
import torch.nn.functional as F


def sobel(image):
    kernel = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])/8
    kernels = torch.stack([kernel, kernel.T])[:, None].repeat(3, 1, 1, 1)
    # Explicit one-pixel reflection has deterministic slice/cat gradients on CUDA.
    # F.pad(mode="reflect") backward uses nondeterministic atomics in PyTorch 2.4.
    horizontal = torch.cat([image[..., 1:2], image, image[..., -2:-1]], dim=-1)
    padded = torch.cat([horizontal[:, :, 1:2], horizontal, horizontal[:, :, -2:-1]], dim=-2)
    return F.conv2d(padded, kernels, groups=3)


def reconstruction_loss(prediction, clean, gradient_weight=0.):
    # Loss accumulation/Sobel stay FP32 even when convolution uses AMP.
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction, clean = prediction.float(), clean.float()
        pixel = F.mse_loss(prediction, clean)
        gradient = (sobel(prediction)-sobel(clean)).abs().mean()
        return pixel+gradient_weight*gradient, pixel, gradient
