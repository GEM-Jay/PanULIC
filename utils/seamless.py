# utils/seamless.py
import torch

@torch.no_grad()
def pixel_close(img: torch.Tensor, k: int = 64, window: str = "cosine"):
    """最终像素级闭合：左右各 k 列 cross-fade，融合带同时写回两侧。"""
    assert img.ndim == 4 and img.size(-1) >= 2*k
    L, R = img[..., :k], img[..., -k:]               # [B,C,H,k]
    j = torch.arange(k, device=img.device, dtype=img.dtype)
    if window == "linear":
        w = (j / (k-1)).view(1,1,1,k)               # 0→1
    else:  # 余弦窗更柔和
        w = (1 - torch.cos(torch.pi * j / (k-1))) * 0.5
        w = w.view(1,1,1,k)
    F = w * L + (1 - w) * R
    img[..., :k]  = F
    img[..., -k:] = F
    return img
