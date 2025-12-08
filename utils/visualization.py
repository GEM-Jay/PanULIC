# -*- coding: utf-8 -*-
"""
可视化工具模块

提供码率分配热力图和语义对齐图的生成功能
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from matplotlib import cm
import cv2
from typing import Tuple, List


def generate_bitrate_heatmap(
    bitrate_map_latent: torch.Tensor,
    target_size: Tuple[int, int] = (512, 1024)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成码率分配热力图
    
    Args:
        bitrate_map_latent: (H_lat, W_lat) 的码率图，单位：bits
        target_size: 目标图像尺寸 (H, W)
    
    Returns:
        heatmap_vis: (H, W, 3) uint8 可视化图像
        heatmap_data: (H, W) float32 数值数据
    """
    # 转换为 numpy
    if isinstance(bitrate_map_latent, torch.Tensor):
        bitrate_np = bitrate_map_latent.detach().cpu().numpy()
    else:
        bitrate_np = bitrate_map_latent
    
    # 确保是 2D
    if bitrate_np.ndim > 2:
        bitrate_np = bitrate_np.squeeze()
    
    # 上采样到目标尺寸
    heatmap_data = cv2.resize(
        bitrate_np, 
        (target_size[1], target_size[0]), 
        interpolation=cv2.INTER_LINEAR
    )
    
    # 归一化到 0-1
    vmin, vmax = heatmap_data.min(), heatmap_data.max()
    if vmax - vmin < 1e-8:
        heatmap_norm = np.zeros_like(heatmap_data)
    else:
        heatmap_norm = (heatmap_data - vmin) / (vmax - vmin)
    
    # 应用 colormap（jet 热力图配色）
    cmap = cm.get_cmap('jet')
    heatmap_colored = cmap(heatmap_norm)[:, :, :3]  # RGB
    heatmap_vis = (heatmap_colored * 255).astype(np.uint8)
    
    return heatmap_vis, heatmap_data


def generate_semantic_alignment_map(
    attention_maps: List[torch.Tensor],
    text_tokens: List[str],
    target_size: Tuple[int, int] = (512, 1024)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成语义对齐图（Cross-Attention 权重可视化）
    
    Args:
        attention_maps: List of attention weights, 每个形状可能是:
                       - (B, num_heads, H*W, text_len) 或
                       - (B, H*W, text_len)
        text_tokens: 文本 token 列表
        target_size: 目标图像尺寸 (H, W)
    
    Returns:
        alignment_vis: (H, W, 3) uint8 可视化图像
        alignment_data: (H, W, text_len) float32 每个token的注意力分布
    """
    if len(attention_maps) == 0:
        # 没有 attention maps，返回空白图
        alignment_vis = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
        alignment_data = np.zeros((target_size[0], target_size[1], len(text_tokens)), dtype=np.float32)
        return alignment_vis, alignment_data
    
    # 处理 attention maps
    processed_maps = []
    for attn in attention_maps:
        if attn.dim() == 4:  # (B, num_heads, H*W, text_len)
            # 平均所有 heads
            attn = attn.mean(dim=1)  # (B, H*W, text_len)
        processed_maps.append(attn)
    
    # 平均所有层
    attn_avg = torch.stack(processed_maps).mean(dim=0)  # (B, H*W, text_len)
    
    # Reshape 到空间维度
    B, HW, T = attn_avg.shape
    
    # 估计空间维度（假设是正方形或接近正方形）
    H_lat = int(np.sqrt(HW))
    W_lat = HW // H_lat
    
    # 如果不能完美分解，调整
    while H_lat * W_lat != HW and H_lat > 1:
        H_lat -= 1
        W_lat = HW // H_lat
    
    if H_lat * W_lat != HW:
        # 无法reshape，返回空白图
        print(f"[WARN] Cannot reshape attention map: HW={HW}")
        alignment_vis = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
        alignment_data = np.zeros((target_size[0], target_size[1], T), dtype=np.float32)
        return alignment_vis, alignment_data
    
    attn_spatial = attn_avg.reshape(B, H_lat, W_lat, T)[0]  # (H_lat, W_lat, T)
    attn_spatial = attn_spatial.cpu().numpy()
    
    # 上采样到目标尺寸
    alignment_data = np.zeros((target_size[0], target_size[1], T), dtype=np.float32)
    for t in range(T):
        attn_t = attn_spatial[:, :, t]
        alignment_data[:, :, t] = cv2.resize(
            attn_t, 
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
    
    # 可视化：取所有 token 的最大激活
    alignment_max = alignment_data.max(axis=2)
    
    # 归一化
    amin, amax = alignment_max.min(), alignment_max.max()
    if amax - amin < 1e-8:
        alignment_norm = np.zeros_like(alignment_max)
    else:
        alignment_norm = (alignment_max - amin) / (amax - amin)
    
    # 应用 colormap（viridis 配色）
    cmap = cm.get_cmap('viridis')
    alignment_colored = cmap(alignment_norm)[:, :, :3]
    alignment_vis = (alignment_colored * 255).astype(np.uint8)
    
    return alignment_vis, alignment_data


def save_heatmap_with_legend(
    heatmap_vis: np.ndarray,
    save_path: str,
    title: str,
    vmin: float,
    vmax: float
) -> None:
    """
    保存带有colorbar的热力图
    
    Args:
        heatmap_vis: (H, W, 3) 可视化图像
        save_path: 保存路径
        title: 图表标题
        vmin: colorbar 最小值
        vmax: colorbar 最大值
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(heatmap_vis)
    ax.set_title(title)
    ax.axis('off')
    
    # 添加 colorbar
    sm = cm.ScalarMappable(
        cmap=cm.get_cmap('jet'), 
        norm=plt.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Bits per element', rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
