#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pano2Text.py

Batch semantic description for 360-degree panoramic images (ERP)
using an OpenAI-compatible Chat Completions API with vision (e.g. GPT-4V).

- 输入: .list 文件，每行一张全景图路径
- 输出: JSON, key = 图片绝对路径, value = {
      "phrases": ["phrase1", "phrase2", ...],
      "full_prompt": "phrase1, phrase2, phrase3, ..."
  }

用法示例:

  export OPENAI_API_KEY=sk-...
  python Pano2Text.py \
      --list datalists/train.list \
      --root . \
      --out pano_descriptions.json \
      --model gpt-4o-mini \
      --max-workers 2 \
      --rate-limit 0.5 \
      --base-url https://api.laozhang.ai/v1
"""

import os
import sys
import time
import json
import base64
import argparse
import mimetypes
import threading
from typing import Iterable, List, Dict

from openai import OpenAI


# =====================================================================
# Prompt: 全景图结构化描述
# =====================================================================

DEFAULT_PANO_PROMPT = """
You are an expert in 360-degree equirectangular (ERP) panoramic images.

Describe this ERP panorama as a comma-separated list of short phrases.

Requirements:
- Output exactly 15-20 phrases (not more than 20)
- Prioritize the most visually distinctive and important features
- Each phrase should be 2-4 words
- Total output should be under 60 words
- Focus on what makes this panorama unique

Include (in order of importance):
1. Scene type and location (2-3 phrases)
2. Most prominent visual elements (5-7 phrases)
3. Lighting and colors (2-3 phrases)
4. Atmosphere and spatial characteristics (2-3 phrases)
5. Notable details (2-4 phrases)

Output format:
Just output a single comma-separated list. No explanations or sections.

Example (good - 15 phrases, ~40 words):
outdoor landscape, open grassland, winding pathway, distant trees, clear blue sky, natural sunlight, vibrant green vegetation, earthy brown tones, peaceful atmosphere, summer season, wide open space, gentle slopes, scattered wildflowers, textured ground, warm lighting

Example (bad - too many phrases):
outdoor landscape, natural setting, open field, pathway through grass, sparse vegetation, heather plants, distant trees, clear blue sky, sunlight, midday brightness, warm atmosphere, peaceful mood, vibrant greens, earthy browns, textured ground, shadows cast, soft clouds, expansive horizon, depth perception, slight distortion of edges, natural colors, summer scene, unpaved trail, surrounding flora, natural light, wide-open space, distant hills, inviting path, wildflowers scattered, remote area.
""".strip()


# =====================================================================
# 基础工具
# =====================================================================

def read_list_file(list_path: str) -> List[str]:
    """读取图片路径列表"""
    paths = []
    with open(list_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            paths.append(s)
    return paths


def image_path_to_data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def build_user_content(prior_prompt: str, data_url: str):
    instr = (
        "You are an expert in 360-degree panoramic images and semantic understanding. "
        "Carefully analyze this ERP panorama.\n\n"
    )
    if prior_prompt:
        instr += prior_prompt

    return [
        {"type": "text", "text": instr},
        {
            "type": "image_url",
            "image_url": {"url": data_url, "detail": "high"},
        },
    ]


def call_model(
    client: OpenAI,
    model: str,
    data_url: str,
    prior_prompt: str,
    timeout: float = 120.0,
) -> str:
    """调用带 vision 的 chat.completions，返回原始文本"""
    user_content = build_user_content(prior_prompt, data_url)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert assistant for 360-degree panoramas. "
                    "You only output structured descriptions."
                ),
            },
            {"role": "user", "content": user_content},
        ],
        timeout=timeout,
    )

    text = resp.choices[0].message.content or ""
    return text.strip()


def parse_pano_description(raw: str) -> Dict:
    """
    解析纯短语/词组描述:
    
    输入格式:
    indoor bedroom, modern minimalist, large window, wooden wardrobe, ...
    
    输出:
    {
        "phrases": ["indoor bedroom", "modern minimalist", ...],
        "full_prompt": "indoor bedroom, modern minimalist, ..."
    }
    """
    # 清理文本：移除多余空白和换行
    cleaned = " ".join(raw.split())
    
    # 按逗号分割成短语列表
    phrases = [p.strip() for p in cleaned.split(",") if p.strip()]
    
    # 完整 prompt 就是清理后的原文
    full_prompt = ", ".join(phrases)
    
    return {
        "phrases": phrases,
        "full_prompt": full_prompt,
    }


# =====================================================================
# 多线程 worker
# =====================================================================

def worker_loop(
    client: OpenAI,
    model: str,
    prior_prompt: str,
    img_queue: Iterable[str],
    results_dict: Dict[str, Dict],
    lock: threading.Lock,
    rate_limit_sec: float,
    retries: int,
    timeout: float,
):
    img_queue = list(img_queue)
    total = len(img_queue)

    for idx, img_path in enumerate(img_queue, start=1):
        abs_path = os.path.abspath(img_path)

        print(f"[worker] ({idx}/{total}) {abs_path}")

        data_url = image_path_to_data_url(abs_path)

        delay = 1.0
        text = ""
        for attempt in range(1, retries + 1):
            print(f"[worker] ({idx}/{total}) call API, attempt {attempt}/{retries}")
            try:
                text = call_model(
                    client,
                    model,
                    data_url=data_url,
                    prior_prompt=prior_prompt,
                    timeout=timeout,
                )
                break
            except Exception as e:
                print(f"[worker] API error ({attempt}/{retries}): {repr(e)}", file=sys.stderr)
                if attempt < retries:
                    time.sleep(delay)
                    delay = min(delay * 2.0, 30.0)

        if not text:
            print(f"[worker] ({idx}/{total}) empty response, skip.", file=sys.stderr)
            continue

        parsed = parse_pano_description(text)

        with lock:
            results_dict[abs_path] = parsed

        if rate_limit_sec > 0:
            time.sleep(rate_limit_sec)


def chunkify(lst: List, n: int) -> List[List]:
    n = max(1, n)
    k, m = divmod(len(lst), n)
    out, start = [], 0
    for i in range(n):
        end = start + k + (1 if i < m else 0)
        out.append(lst[start:end])
        start = end
    return out


# =====================================================================
# Main
# =====================================================================

def main():
    p = argparse.ArgumentParser(
        description="Batch semantic description for 360° ERP panoramas via Chat Completions API"
    )
    p.add_argument("--list", required=True, help=".list file, each line: <image_path>")
    p.add_argument("--root", default=".", help="Root for relative paths (default: .)")
    p.add_argument("--out", default="pano_descriptions.json", help="Output JSON")
    p.add_argument("--model", default="gpt-4o-mini", help="Vision model name")
    p.add_argument("--prior", default="", help="Custom prior prompt (optional)")
    p.add_argument("--max-workers", type=int, default=1, help="Threads")
    p.add_argument("--rate-limit", type=float, default=0.0, help="Sleep seconds per request")
    p.add_argument("--retries", type=int, default=3, help="Retries per image")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout")
    p.add_argument("--append", action="store_true", help="Append to existing JSON, skip existing keys")
    p.add_argument("--base-url", default="https://api.laozhang.ai/v1", help="OpenAI-compatible base URL")
    p.add_argument("--api-key", default=None, help="API key (default: use OPENAI_API_KEY env)")
    args = p.parse_args()

    list_path = os.path.abspath(args.list)
    out_path = os.path.abspath(args.out)
    root_abs = os.path.abspath(args.root)

    # 读取图片列表
    raw_paths = read_list_file(list_path)
    img_paths = []
    for rel_path in raw_paths:
        if os.path.isabs(rel_path):
            img_paths.append(os.path.normpath(rel_path))
        else:
            img_paths.append(os.path.normpath(os.path.join(root_abs, rel_path)))

    if not img_paths:
        print("No images found.", file=sys.stderr)
        return 1

    # 结果字典
    results: Dict[str, Dict] = {}
    if args.append and os.path.exists(out_path):
        print(f"[INFO] Append mode: load {out_path}")
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        exist = set(results.keys())
        img_paths = [p for p in img_paths if os.path.abspath(p) not in exist]
        print(f"[INFO] Skip {len(exist)} existing, process {len(img_paths)} new images")

    # prompt
    prior_prompt = args.prior.strip() if args.prior.strip() else DEFAULT_PANO_PROMPT

    # client
    if args.api_key:
        client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    else:
        client = OpenAI(base_url=args.base_url)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # 多线程
    lock = threading.Lock()
    n_workers = max(1, int(args.max_workers))
    chunks = chunkify(img_paths, n_workers)

    threads = []
    for i, chunk in enumerate(chunks, start=1):
        if not chunk:
            continue
        t = threading.Thread(
            target=worker_loop,
            args=(
                client,
                args.model,
                prior_prompt,
                chunk,
                results,
                lock,
                args.rate_limit,
                args.retries,
                args.timeout,
            ),
            daemon=True,
            name=f"worker-{i}",
        )
        t.start()
        threads.append(t)
        print(f"Started worker-{i} with {len(chunk)} images.")

    for t in threads:
        t.join()

    # 写出 JSON
    print(f"\n[INFO] Done. Writing {len(results)} entries to {out_path}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("[INFO] Finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

