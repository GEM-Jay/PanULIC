# -*- coding: utf-8 -*-
"""
RDEIC 推理脚本（第二阶段 / refine 阶段）

更新要点：
1) 使用 PanoPromptDB 替代 ResidualPromptDB
2) 删除所有下采样逻辑，统一使用原图分辨率
3) 支持语义信息辅助生成
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"

from argparse import ArgumentParser, Namespace
from typing import List, Tuple

import numpy as np
import torch
import einops
import pytorch_lightning as pl
from PIL import Image
from omegaconf import OmegaConf
import time

from ldm.xformers_state import disable_xformers
from model.spaced_sampler_relay import SpacedSampler
from model.ddim_sampler_relay import DDIMSampler
from model.rdeic import RDEIC
from utils.common import instantiate_from_config, load_state_dict
from utils.file import list_image_files, get_file_name_parts
from utils.image import pad
from utils.pano_prompt import PanoPromptDB


def latent_tail_extend(x: torch.Tensor, K_lat: int) -> torch.Tensor:
    """
    在 latent 域做"右侧扩宽"：把左侧 K_lat 列复制到最右侧。
    输入 x: [B, C, H, W]，输出: [B, C, H, W+K_lat]
    """
    if K_lat is None or K_lat <= 0:
        return x
    assert x.dim() == 4
    W = x.shape[-1]
    K_lat = min(K_lat, W)
    head = x[..., :K_lat]
    return torch.cat([x, head], dim=-1)


@torch.no_grad()
def process(
    model: RDEIC,
    imgs: List[np.ndarray],
    sampler: str,
    steps: int,
    stream_path: str,
    guidance_scale: float,
    c_crossattn: List[torch.Tensor],
    extend_px: int = -1,
) -> Tuple[List[np.ndarray], float]:

    assert len(imgs) > 0
    n_samples = len(imgs)

    # 原图分辨率
    H0, W0 = imgs[0].shape[:2]

    # pad 到 64 的倍数
    imgs_pad = [pad(x, scale=64) for x in imgs]
    x_np = np.stack(imgs_pad).astype(np.float32) / 255.0
    x = torch.from_numpy(x_np).to(model.device)
    x = einops.rearrange(x, "n h w c -> n c h w").contiguous()

    B, C, H_pad, W_pad = x.shape
    assert B == n_samples

    # 使用原图尺寸计算 bpp
    bpp = model.apply_condition_compress(
        x,
        stream_path=stream_path,
        H=H0,
        W=W0,
    )

    # 解码出 c_latent, guide_hint
    c_latent, guide_hint = model.apply_condition_decompress(stream_path)
    c_latent = c_latent.to(model.device)
    if guide_hint is not None:
        guide_hint = guide_hint.to(model.device)

    # 像素扩展宽度 -> latent 扩展宽度
    if extend_px is not None and extend_px >= 0:
        K_pix = int(extend_px)
    else:
        K_pix = int(getattr(model, "extend_k_pix_default", 0))
    K_pix = max(0, K_pix)

    ds = int(getattr(model, "first_stage_downsample", 8))
    K_lat = K_pix // max(ds, 1)

    # latent 右侧扩宽
    if model.is_refine and K_lat > 0:
        c_latent_ext = latent_tail_extend(c_latent, K_lat)
        guide_hint_ext = (
            latent_tail_extend(guide_hint, K_lat)
            if guide_hint is not None else None
        )
    else:
        c_latent_ext = c_latent
        guide_hint_ext = guide_hint
        K_pix = 0

    cond = {
        "c_latent": [c_latent_ext],
        "c_crossattn": c_crossattn,
        "guide_hint": guide_hint_ext,
    }

    b, cch, h_lat, w_lat = c_latent_ext.shape
    shape = (b, model.channels, h_lat, w_lat)

    # 构造起始噪声
    t = torch.ones((b,), device=model.device, dtype=torch.long) * (model.used_timesteps - 1)
    noise = torch.randn_like(c_latent_ext)
    x_T = model.q_sample(x_start=c_latent_ext, t=t, noise=noise)

    sampler_obj = SpacedSampler(model, var_type="fixed_small") if sampler == "ddpm" else DDIMSampler(model)

    if isinstance(sampler_obj, SpacedSampler):
        samples = sampler_obj.sample(
            steps,
            shape,
            cond,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=None,
            cond_fn=None,
            x_T=x_T,
        )
    else:
        samples, _ = sampler_obj.sample(
            S=steps,
            batch_size=shape[0],
            shape=shape[1:],
            conditioning=cond,
            unconditional_conditioning=None,
            unconditional_guidance_scale=guidance_scale,
            x_T=x_T,
            eta=0.0,
        )

    # VAE 解码
    model._static_W0_pix = int(W_pad)
    x_rec_full = model.decode_first_stage(samples)
    x_rec_pad = x_rec_full[..., :H_pad, :W_pad]
    x_rec = x_rec_pad[..., :H0, :W0]

    # 反归一化
    x_out = ((x_rec + 1.0) / 2.0).clamp(0.0, 1.0)
    x_out = einops.rearrange(x_out, "b c h w -> b h w c")
    x_out = (x_out * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    preds_final = [x_out[i] for i in range(n_samples)]

    return preds_final, float(bpp)


def parse_args() -> Namespace:
    p = ArgumentParser()

    p.add_argument("--ckpt", type=str, default="./weight/step2_1_12/last.ckpt")
    p.add_argument("--config", type=str, default="configs/model/rdeic.yaml")
    p.add_argument("--input", type=str, default="./dataset/test")
    p.add_argument("--output", type=str, default="output/with_text")
    p.add_argument("--sampler", type=str, default="ddpm", choices=["ddpm", "ddim"])
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=231)
    p.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--extend_px", type=int, default=-1)

    p.add_argument(
        "--prompt_json",
        type=str,
        default="./prompt/test_prompt.json",
        help="全景图语义描述 JSON 文件路径"
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    pl.seed_everything(args.seed)

    if args.device == "cpu":
        disable_xformers()

    cfg = OmegaConf.load(args.config)
    model: RDEIC = instantiate_from_config(cfg)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    try:
        load_state_dict(model, ckpt, strict=True)
    except RuntimeError as e:
        print(f"[WARN] strict=True load failed: {e}")
        print("[WARN] retry with strict=False ...")
        load_state_dict(model, ckpt, strict=False)

    if hasattr(model, "preprocess_model"):
        model.preprocess_model.update(force=True)
    model.freeze()
    model.to(args.device).eval()

    # 禁用 VAE 分块处理
    if hasattr(model, "split_input_params"):
        print(f"[INFO] disable VAE split_input_params (was {model.split_input_params})")
        model.split_input_params = None

    # 加载全景语义数据库
    prompt_db = None
    if args.prompt_json and os.path.isfile(args.prompt_json):
        prompt_db = PanoPromptDB(args.prompt_json)
        print(f"[INFO] Loaded panorama prompts from: {args.prompt_json}")
    else:
        print("[INFO] No prompt file provided, using empty prompts")

    src = args.input
    if os.path.isdir(src):
        paths = list_image_files(src, follow_links=True)
    else:
        paths = [src]

    assert len(paths) > 0, f"No images found under {src}"
    os.makedirs(args.output, exist_ok=True)

    print(f"[INFO] device={args.device}")
    print(f"[INFO] steps={args.steps} sampler={args.sampler}")
    print(f"[INFO] extend_px={args.extend_px}")

    bpps = []
    times = []

    # 逐张推理
    for file_path in paths:
        img = Image.open(file_path).convert("RGB")
        x = np.array(img)

        rel = (
            os.path.relpath(file_path, start=src)
            if os.path.isdir(src)
            else os.path.basename(file_path)
        )
        save_path = os.path.join(
            args.output,
            os.path.splitext(rel)[0] + ".png",
        )

        parent_path, stem, _ = get_file_name_parts(save_path)
        stream_parent_path = os.path.join(parent_path, "data")
        stream_path = os.path.join(stream_parent_path, stem)

        os.makedirs(parent_path, exist_ok=True)
        os.makedirs(stream_parent_path, exist_ok=True)

        # 获取语义 prompt
        pano_prompt = ""
        if prompt_db is not None:
            pano_prompt = prompt_db.get_full_prompt(file_path)
            c_crossattn = [model.get_learned_conditioning([pano_prompt])]
        else:
            c_crossattn = [model.get_learned_conditioning([""])]

        t0 = time.time()

        preds_final, bpp = process(
            model=model,
            imgs=[x],
            sampler=args.sampler,
            steps=args.steps,
            stream_path=stream_path,
            guidance_scale=args.guidance_scale,
            c_crossattn=c_crossattn,
            extend_px=args.extend_px,
        )

        img_final = preds_final[0]
        Image.fromarray(img_final).save(save_path)

        t1 = time.time()
        dt = t1 - t0
        times.append(dt)

        bpps.append(bpp)
        print(f"[SAVE] {save_path}  bpp={bpp:.4f}  time={dt:.3f}s")

    if bpps:
        avg_bpp = float(sum(bpps) / len(bpps))
        print(f"[DONE] avg bpp: {avg_bpp:.4f}")

    if times:
        avg_time = float(sum(times) / len(times))
        print(f"[DONE] avg time per image: {avg_time:.3f}s")


if __name__ == "__main__":
    main()
