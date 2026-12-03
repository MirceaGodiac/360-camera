"""Circular-horizontal mask-normalized multi-band Laplacian blender (CUDA GPU + CPU fallback), polar cap fill, & sharpening."""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np
from scipy.ndimage import median_filter

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def get_gpu_status() -> dict[str, object]:
    """Return CUDA device availability and GPU name for diagnostics & Studio UI."""
    if _HAS_TORCH and torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / 1e9, 2)
            return {"cuda": True, "name": name, "vram_gb": vram_gb}
        except Exception:
            pass
    return {"cuda": False, "name": "CPU (NumPy/OpenCV)", "vram_gb": 0.0}


def _pyr_down_circular(arr: np.ndarray) -> np.ndarray:
    """2x Gaussian downsample with periodic horizontal wrap and reflective vertical border."""
    h, w = arr.shape[:2]
    pad = min(16, (w // 2) * 2) if w >= 4 else 0
    if pad == 0:
        return cv2.pyrDown(arr)
    if arr.ndim == 3:
        padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    else:
        padded = np.pad(arr, ((0, 0), (pad, pad)), mode="wrap")
    down = cv2.pyrDown(padded)
    target_w = (w + 1) // 2
    p2 = pad // 2
    return down[:, p2 : p2 + target_w]


def _pyr_up_circular(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """2x Gaussian upsample with periodic horizontal wrap to exact target (H, W)."""
    th, tw = target_hw
    h, w = arr.shape[:2]
    pad = min(16, w)
    if arr.ndim == 3:
        padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    else:
        padded = np.pad(arr, ((0, 0), (pad, pad)), mode="wrap")
    up = cv2.pyrUp(padded)
    p2 = pad * 2
    out = up[:th, p2 : p2 + tw]
    if out.shape[0] != th or out.shape[1] != tw:
        out = cv2.resize(out, (tw, th), interpolation=cv2.INTER_LINEAR)
    return out


def _build_mask_normalized_laplacian(
    img_f32: np.ndarray,
    valid_f32: np.ndarray,
    weight_f32: np.ndarray,
    num_bands: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build mask-normalized Laplacian pyramid and weight Gaussian pyramid for one image (CPU)."""
    g_imgs: list[np.ndarray] = [img_f32]
    g_vals: list[np.ndarray] = [valid_f32]
    g_weights: list[np.ndarray] = [weight_f32]

    cur_p = img_f32 * valid_f32[..., None]
    cur_v = valid_f32
    cur_w = weight_f32

    for _ in range(num_bands - 1):
        if min(cur_v.shape[:2]) < 8:
            break
        next_p = _pyr_down_circular(cur_p)
        next_v = _pyr_down_circular(cur_v)
        next_w = _pyr_down_circular(cur_w)

        valid_next = next_v > 1e-4
        next_g = np.zeros_like(next_p)
        next_g[valid_next] = next_p[valid_next] / next_v[valid_next, None]

        vb = valid_next.astype(np.float32)
        g_imgs.append(next_g)
        g_vals.append(vb)
        g_weights.append(next_w)

        cur_p = next_g * vb[..., None]
        cur_v = vb
        cur_w = next_w

    levels = len(g_imgs)
    lap_imgs: list[np.ndarray] = []
    for k in range(levels - 1):
        th, tw = g_imgs[k].shape[:2]
        v_next = g_vals[k + 1]
        up_num = _pyr_up_circular(g_imgs[k + 1] * v_next[..., None], (th, tw))
        up_den = _pyr_up_circular(v_next, (th, tw))
        valid_up = up_den > 1e-4
        up = g_imgs[k].copy()
        up[valid_up] = up_num[valid_up] / up_den[valid_up, None]
        lap = (g_imgs[k] - up) * (g_vals[k][..., None] > 0.0)
        lap_imgs.append(lap)

    lap_imgs.append(g_imgs[-1])
    return lap_imgs, g_weights


def _gaussian_kernel_2d(device: "torch.device", dtype: "torch.dtype", channels: int) -> "torch.Tensor":
    k1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype) / 16.0
    k2 = torch.outer(k1, k1)
    return k2.view(1, 1, 5, 5).repeat(channels, 1, 1, 1)


def _gpu_pyr_down(t: "torch.Tensor", k_3: "torch.Tensor", k_1: "torch.Tensor") -> "torch.Tensor":
    c = t.shape[1]
    ker = k_3 if c == 3 else k_1
    t_pad = F.pad(F.pad(t, (2, 2, 0, 0), mode="circular"), (0, 0, 2, 2), mode="replicate")
    return F.conv2d(t_pad, ker, stride=2, groups=c)


def _gpu_pyr_up(
    t: "torch.Tensor",
    target_hw: tuple[int, int],
    k_3: "torch.Tensor",
    k_1: "torch.Tensor",
) -> "torch.Tensor":
    th, tw = target_hw
    b, c, h, w = t.shape
    up = torch.zeros((b, c, h * 2, w * 2), device=t.device, dtype=t.dtype)
    up[:, :, ::2, ::2] = t * 4.0
    ker = k_3 if c == 3 else k_1
    up_pad = F.pad(F.pad(up, (2, 2, 0, 0), mode="circular"), (0, 0, 2, 2), mode="replicate")
    out = F.conv2d(up_pad, ker, stride=1, groups=c)
    return out[:, :, :th, :tw]


def _blend_circular_multiband_cuda(
    num_images: int,
    image_provider: Callable[[int], tuple[np.ndarray, np.ndarray]],
    owner_full: np.ndarray,
    out_w: int,
    out_h: int,
    num_bands: int,
) -> tuple[np.ndarray, np.ndarray]:
    """PyTorch CUDA GPU streaming mask-normalized circular multi-band Laplacian blender."""
    device = torch.device("cuda")
    # At 12K+ (out_w > 8192), keep level-0 accumulator in float16 to fit comfortably in 4GB VRAM
    lvl0_dtype = torch.float16 if out_w > 8192 else torch.float32

    k3_f32 = _gaussian_kernel_2d(device, torch.float32, 3)
    k1_f32 = _gaussian_kernel_2d(device, torch.float32, 1)

    owner_t = torch.from_numpy(owner_full).to(device=device, non_blocking=True)
    global_valid_t = torch.zeros((out_h, out_w), device=device, dtype=torch.bool)

    accum_lap: list["torch.Tensor"] | None = None
    accum_w: list["torch.Tensor"] | None = None

    with torch.no_grad():
        for idx in range(num_images):
            warped_bgr, valid_u8 = image_provider(idx)
            valid_cpu = valid_u8 > 128
            if not np.any(valid_cpu):
                continue

            valid_t = torch.from_numpy(valid_cpu).to(device=device, non_blocking=True)
            global_valid_t |= valid_t

            weight_t = ((owner_t == idx) & valid_t)
            if not torch.any(weight_t):
                weight_t = (owner_t < 0) & valid_t
            if not torch.any(weight_t):
                continue

            # Upload BGR uint8 -> (1, 3, H, W) float32 on GPU
            img_t = (
                torch.from_numpy(warped_bgr)
                .to(device=device, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(torch.float32)
            )
            val_f = valid_t.to(torch.float32).unsqueeze(0).unsqueeze(0)
            w_f = weight_t.to(torch.float32).unsqueeze(0).unsqueeze(0)

            g_imgs: list["torch.Tensor"] = [img_t]
            g_vals: list["torch.Tensor"] = [val_f]
            g_weights: list["torch.Tensor"] = [w_f]

            cur_p = img_t * val_f
            cur_v = val_f
            cur_w = w_f

            for _ in range(num_bands - 1):
                if min(cur_v.shape[2], cur_v.shape[3]) < 8:
                    break
                next_p = _gpu_pyr_down(cur_p, k3_f32, k1_f32)
                next_v = _gpu_pyr_down(cur_v, k3_f32, k1_f32)
                next_w = _gpu_pyr_down(cur_w, k3_f32, k1_f32)

                valid_next = next_v > 1e-4
                next_g = torch.where(valid_next, next_p / next_v.clamp_min(1e-4), 0.0)
                vb = valid_next.to(torch.float32)

                g_imgs.append(next_g)
                g_vals.append(vb)
                g_weights.append(next_w)

                cur_p = next_g * vb
                cur_v = vb
                cur_w = next_w

            levels = len(g_imgs)
            if accum_lap is None or accum_w is None:
                accum_lap = [
                    torch.zeros_like(g_imgs[k], dtype=(lvl0_dtype if k == 0 else torch.float32))
                    for k in range(levels)
                ]
                accum_w = [torch.zeros_like(g_weights[k], dtype=torch.float32) for k in range(levels)]

            for k in range(levels - 1):
                th, tw = g_imgs[k].shape[2], g_imgs[k].shape[3]
                v_next = g_vals[k + 1]
                up_num = _gpu_pyr_up(g_imgs[k + 1] * v_next, (th, tw), k3_f32, k1_f32)
                up_den = _gpu_pyr_up(v_next, (th, tw), k3_f32, k1_f32)
                up = torch.where(up_den > 1e-4, up_num / up_den.clamp_min(1e-4), g_imgs[k])
                lap = (g_imgs[k] - up) * (g_vals[k] > 0.0).to(torch.float32)
                contrib = lap * g_weights[k]
                accum_lap[k] += contrib.to(lvl0_dtype) if k == 0 else contrib
                accum_w[k] += g_weights[k]

            accum_lap[-1] += g_imgs[-1] * g_weights[-1]
            accum_w[-1] += g_weights[-1]

            del g_imgs, g_vals, g_weights, img_t, val_f, w_f, cur_p, cur_v, cur_w

        if accum_lap is None or accum_w is None:
            return np.zeros((out_h, out_w, 3), dtype=np.uint8), np.zeros((out_h, out_w), dtype=np.uint8)

        levels = len(accum_lap)
        blended: list["torch.Tensor"] = []
        for k in range(levels):
            ws = accum_w[k]
            ok = ws > 1e-6
            lvl = torch.where(ok, accum_lap[k].to(torch.float32) / ws.clamp_min(1e-6), 0.0)
            blended.append(lvl)

        del accum_lap, accum_w

        cur = blended[-1]
        for k in range(levels - 2, -1, -1):
            th, tw = blended[k].shape[2], blended[k].shape[3]
            cur = _gpu_pyr_up(cur, (th, tw), k3_f32, k1_f32) + blended[k]

        out_t = cur[0].clamp(0.0, 255.0).add_(0.5).to(torch.uint8).permute(1, 2, 0)
        out_t[~global_valid_t] = 0
        gv_u8 = (global_valid_t.to(torch.uint8) * 255).cpu().numpy()
        out_np = out_t.cpu().numpy()

    torch.cuda.empty_cache()
    return out_np, gv_u8


def blend_circular_multiband(
    num_images: int,
    image_provider: Callable[[int], tuple[np.ndarray, np.ndarray]],
    owner_small: np.ndarray,
    out_w: int,
    out_h: int,
    num_bands: int = 6,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Stream-blend N warped images into a circularly seamless 360° equirectangular image.

    Uses PyTorch CUDA GPU acceleration when available with automatic CPU fallback.
    Returns (blended_bgr uint8, global_valid_mask uint8, used_gpu bool).
    """
    owner_full = cv2.resize(
        owner_small.astype(np.int32),
        (out_w, out_h),
        interpolation=cv2.INTER_NEAREST,
    )

    if use_gpu and _HAS_TORCH and torch.cuda.is_available():
        try:
            out_u8, gv = _blend_circular_multiband_cuda(
                num_images=num_images,
                image_provider=image_provider,
                owner_full=owner_full,
                out_w=out_w,
                out_h=out_h,
                num_bands=num_bands,
            )
            return out_u8, gv, True
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    accum_lap: list[np.ndarray] | None = None
    accum_weight: list[np.ndarray] | None = None
    global_valid = np.zeros((out_h, out_w), dtype=np.uint8)

    for idx in range(num_images):
        warped_bgr, valid_u8 = image_provider(idx)
        valid_bool = valid_u8 > 128
        if not np.any(valid_bool):
            continue

        global_valid[valid_bool] = 255
        weight = ((owner_full == idx) & valid_bool).astype(np.float32)
        if not np.any(weight):
            weight = ((owner_full < 0) & valid_bool).astype(np.float32)
        if not np.any(weight):
            continue

        img_f32 = warped_bgr.astype(np.float32)
        valid_f32 = valid_bool.astype(np.float32)

        laps, weights = _build_mask_normalized_laplacian(img_f32, valid_f32, weight, num_bands)

        if accum_lap is None or accum_weight is None:
            accum_lap = [lap * w[..., None] for lap, w in zip(laps, weights)]
            accum_weight = [w.copy() for w in weights]
        else:
            for k in range(len(laps)):
                accum_lap[k] += laps[k] * weights[k][..., None]
                accum_weight[k] += weights[k]

    if accum_lap is None or accum_weight is None:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8), global_valid, False

    levels = len(accum_lap)
    blended_levels: list[np.ndarray] = []
    for k in range(levels):
        w_sum = accum_weight[k]
        ok = w_sum > 1e-6
        lvl = np.zeros_like(accum_lap[k])
        lvl[ok] = accum_lap[k][ok] / w_sum[ok, None]
        blended_levels.append(lvl)

    cur = blended_levels[-1]
    for k in range(levels - 2, -1, -1):
        th, tw = blended_levels[k].shape[:2]
        cur = _pyr_up_circular(cur, (th, tw)) + blended_levels[k]

    out_u8 = np.clip(cur + 0.5, 0, 255).astype(np.uint8)
    out_u8[global_valid == 0] = 0
    return out_u8, global_valid, False


def _circular_gaussian_blur(img: np.ndarray, sigma_x: float, sigma_y: float = 1.0) -> np.ndarray:
    pad = min(img.shape[1] // 2, max(8, int(math.ceil(sigma_x * 3.0))))
    padded = np.pad(img, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    return blurred[:, pad:-pad]


def _circular_strip_median(strip: np.ndarray, width: int) -> np.ndarray:
    """Suppress localized bright LEDs or knee blobs along polar boundary strips before blur."""
    win = max(15, (width // 20) | 1)
    pad = min(width // 2, win)
    padded = np.pad(strip, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    med = median_filter(padded, size=(1, win, 1), mode="nearest")
    return med[:, pad:-pad]


def fill_polar_caps(
    pano_bgr: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "smooth",
) -> np.ndarray:
    """Fill uncovered zenith/nadir polar caps seamlessly without vertical spoke streaks."""
    h, w = pano_bgr.shape[:2]
    invalid = valid_mask < 128
    if not np.any(invalid):
        return pano_bgr

    coverage = 1.0 - float(np.count_nonzero(invalid)) / float(h * w)
    if coverage >= 0.992:
        pad = 32
        img_pad = np.pad(pano_bgr, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
        mask_pad = np.pad((invalid.astype(np.uint8)) * 255, ((0, 0), (pad, pad)), mode="wrap")
        filled = cv2.inpaint(img_pad, mask_pad, 5, cv2.INPAINT_TELEA)
        return filled[:, pad:-pad]

    if mode == "raw":
        out = pano_bgr.copy()
        out[invalid] = 0
        return out

    out = pano_bgr.astype(np.float32)
    valid_b = ~invalid
    col_has = np.any(valid_b, axis=0)
    if not np.any(col_has):
        return pano_bgr

    y_top = np.argmax(valid_b, axis=0)
    y_bot = h - 1 - np.argmax(valid_b[::-1, :], axis=0)

    if not np.all(col_has):
        valid_cols = np.where(col_has)[0]
        all_cols = np.arange(w)
        nearest = valid_cols[np.argmin(np.abs(all_cols[:, None] - valid_cols[None, :]), axis=1)]
        y_top = np.where(col_has, y_top, y_top[nearest])
        y_bot = np.where(col_has, y_bot, y_bot[nearest])

    # Average 16 pixels inside each boundary, then apply circular median filter to eliminate vertical streaks
    top_strip = np.zeros((1, w, 3), dtype=np.float32)
    bot_strip = np.zeros((1, w, 3), dtype=np.float32)
    xs = np.arange(w)
    sample_depth = 16
    for off in range(sample_depth):
        yt = np.clip(y_top + off, 0, h - 1)
        yb = np.clip(y_bot - off, 0, h - 1)
        top_strip[0] += out[yt, xs]
        bot_strip[0] += out[yb, xs]
    top_strip /= float(sample_depth)
    bot_strip /= float(sample_depth)

    top_med = _circular_strip_median(top_strip, w)
    bot_med = _circular_strip_median(bot_strip, w)
    # Blend gentle boundary continuity at t=0 -> median-filtered smooth dome above/below
    sigmas = [max(4.0, w * 0.008), max(12.0, w * 0.025), max(32.0, w * 0.07), max(80.0, w * 0.18)]
    top_blurs = [
        _circular_gaussian_blur(top_strip, sigmas[0], 0.5)[0],
        _circular_gaussian_blur(top_med, sigmas[1], 0.5)[0],
        _circular_gaussian_blur(top_med, sigmas[2], 0.5)[0],
        _circular_gaussian_blur(top_med, sigmas[3], 0.5)[0],
    ]
    bot_blurs = [
        _circular_gaussian_blur(bot_strip, sigmas[0], 0.5)[0],
        _circular_gaussian_blur(bot_med, sigmas[1], 0.5)[0],
        _circular_gaussian_blur(bot_med, sigmas[2], 0.5)[0],
        _circular_gaussian_blur(bot_med, sigmas[3], 0.5)[0],
    ]
    zenith_mean = np.mean(top_med[0], axis=0)
    nadir_mean = np.mean(bot_med[0], axis=0)

    ys = np.arange(h, dtype=np.float32)[:, None]

    top_mask = ys < y_top[None, :]
    if np.any(top_mask):
        t_top = np.clip(1.0 - ys / np.maximum(1.0, y_top[None, :].astype(np.float32)), 0.0, 1.0)
        w0 = np.clip(1.0 - t_top * 3.0, 0.0, 1.0)
        w1 = np.clip(1.0 - np.abs(t_top - 0.33) * 3.0, 0.0, 1.0)
        w2 = np.clip(1.0 - np.abs(t_top - 0.66) * 3.0, 0.0, 1.0)
        w3 = np.clip((t_top - 0.66) * 3.0, 0.0, 1.0)
        w_sum = np.maximum(1e-5, w0 + w1 + w2 + w3)
        cap_top = (
            w0[..., None] * top_blurs[0][None, :, :]
            + w1[..., None] * top_blurs[1][None, :, :]
            + w2[..., None] * top_blurs[2][None, :, :]
            + w3[..., None] * top_blurs[3][None, :, :]
        ) / w_sum[..., None]
        pole_pull = (t_top ** 0.95)[..., None] * 0.72
        cap_top = cap_top * (1.0 - pole_pull) + zenith_mean[None, None, :] * pole_pull
        out = np.where(top_mask[..., None], cap_top, out)

    bot_mask = ys > y_bot[None, :]
    if np.any(bot_mask):
        span_b = np.maximum(1.0, (h - 1 - y_bot[None, :]).astype(np.float32))
        t_bot = np.clip((ys - y_bot[None, :].astype(np.float32)) / span_b, 0.0, 1.0)
        w0 = np.clip(1.0 - t_bot * 3.0, 0.0, 1.0)
        w1 = np.clip(1.0 - np.abs(t_bot - 0.33) * 3.0, 0.0, 1.0)
        w2 = np.clip(1.0 - np.abs(t_bot - 0.66) * 3.0, 0.0, 1.0)
        w3 = np.clip((t_bot - 0.66) * 3.0, 0.0, 1.0)
        w_sum = np.maximum(1e-5, w0 + w1 + w2 + w3)
        cap_bot = (
            w0[..., None] * bot_blurs[0][None, :, :]
            + w1[..., None] * bot_blurs[1][None, :, :]
            + w2[..., None] * bot_blurs[2][None, :, :]
            + w3[..., None] * bot_blurs[3][None, :, :]
        ) / w_sum[..., None]
        pole_pull = (t_bot ** 0.95)[..., None] * 0.72
        cap_bot = cap_bot * (1.0 - pole_pull) + nadir_mean[None, None, :] * pole_pull
        out = np.where(bot_mask[..., None], cap_bot, out)

    still_invalid = invalid & (~top_mask) & (~bot_mask)
    if np.any(still_invalid):
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        out_u8 = cv2.inpaint(out_u8, still_invalid.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
        return out_u8

    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def apply_unsharp_mask(bgr: np.ndarray, amount: float = 0.25) -> np.ndarray:
    """Apply subtle circular-horizontal unsharp mask for razor-sharp output."""
    if amount <= 1e-3:
        return bgr
    pad = 8
    padded = np.pad(bgr, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=1.1, sigmaY=1.1)[:, pad:-pad]
    return cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0.0)
