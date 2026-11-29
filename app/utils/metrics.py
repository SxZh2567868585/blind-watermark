"""画质指标：PSNR 与 SSIM（用于向用户展示不可见性）。"""

from __future__ import annotations

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """两幅 8 位 BGR 图像的 PSNR（dB）。完全相同时返回 99.0。"""
    if a.shape != b.shape:
        raise ValueError("尺寸不一致，无法计算 PSNR")
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float64)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """结构相似度（11x11 高斯窗，标准参数 K1=0.01, K2=0.03）。"""
    x = _to_gray(a)
    y = _to_gray(b)
    if x.shape != y.shape:
        raise ValueError("尺寸不一致，无法计算 SSIM")

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    win = (11, 11)
    sigma = 1.5

    mu_x = cv2.GaussianBlur(x, win, sigma)
    mu_y = cv2.GaussianBlur(y, win, sigma)

    mu_xx = mu_x * mu_x
    mu_yy = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_xx = cv2.GaussianBlur(x * x, win, sigma) - mu_xx
    sigma_yy = cv2.GaussianBlur(y * y, win, sigma) - mu_yy
    sigma_xy = cv2.GaussianBlur(x * y, win, sigma) - mu_xy

    num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    den = (mu_xx + mu_yy + c1) * (sigma_xx + sigma_yy + c2)
    return float(np.mean(num / den))
