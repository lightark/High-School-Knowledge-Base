#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate teaching materials with Chroma retrieval + OpenAI-compatible LLM.

Run (from physics-prep-rag/):
  python3 scripts/generate.py --task "圆周运动 45分钟教案" --category Physics
  python3 scripts/generate.py --task "圆周运动 强基专题讲义" --category Physics_QJ

Outputs:
  - prints to stdout
  - saves to output/ if --save is set (default ON)
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
import chromadb

import torch
from transformers import AutoTokenizer, AutoModel
from openai import OpenAI as OpenAIClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def build_where(category: str) -> Optional[Dict[str, Any]]:
    c = (category or "").strip()
    if not c:
        return None
    cats = [x.strip() for x in c.split(",") if x.strip()]
    if not cats:
        return None
    if len(cats) == 1:
        return {"category": cats[0]}
    return {"category": {"$in": cats}}


def mean_pooling(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class Embedder:
    def __init__(self, model_name_or_path: str, device: str = ""):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def encode_one(self, text: str, max_length: int = 512) -> List[float]:
        enc = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        emb = mean_pooling(out.last_hidden_state, enc["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.detach().cpu().tolist()[0]

def format_context(
    docs: List[str],
    metas: List[Dict[str, Any]],
    max_chars: int = 12000,   # 👈 总字符上限，可调：8000 / 12000 / 16000
) -> str:
    parts: List[str] = []
    total = 0

    for i, (d, m) in enumerate(zip(docs, metas), start=1):
        header = f"[{i}] category={m.get('category')} source={m.get('source_rel')} {m.get('locator')}\n"
        body = ((d or "").strip() + "\n\n")

        block = header + body
        if total + len(block) > max_chars:
            remaining = max_chars - total
            if remaining > 200:
                parts.append(block[:remaining])
                parts.append("\n[...context truncated...]\n")
            else:
                parts.append("\n[...context truncated...]\n")
            break

        parts.append(block)
        total += len(block)

    return "".join(parts).strip()


def safe_filename(s: str, max_len: int = 60) -> str:
    s = "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-", " "))
    s = s.strip().replace(" ", "_")
    return (s[:max_len] if len(s) > max_len else s) or "output"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--category", type=str, default="", help="Filter retrieval by category (comma-separated).")
    ap.add_argument("--save", action="store_true", help="Save result to output/ (default: OFF)")
    ap.add_argument("--out", type=str, default="", help="Explicit output path relative to project root (optional).")
    args = ap.parse_args()

    cfg = load_config()

    vs = cfg.get("vector_store") or {}
    persist_dir = str(vs.get("persist_dir", "index"))
    collection_name = str(vs.get("collection", "teaching_docs"))

    emb_cfg = cfg.get("embeddings") or {}
    emb_model = str(emb_cfg.get("model", "BAAI/bge-small-zh-v1.5"))
    cache_dir = str(emb_cfg.get("cache_dir", ".hf_cache"))
    os.environ.setdefault("HF_HOME", str((PROJECT_ROOT / cache_dir).resolve()))

    llm_cfg = cfg.get("llm") or {}
    base_url = str(llm_cfg.get("base_url", "")).strip()
    model = str(llm_cfg.get("model", "qwen-plus"))
    api_key_env = str(llm_cfg.get("api_key_env", "ALIYUN_API_KEY"))
    temperature = float(llm_cfg.get("temperature", 0.2))
    timeout_seconds = int(llm_cfg.get("timeout_seconds", 60))

    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key in env {api_key_env}")

    # Retrieve from Chroma using query embedding
    persist_path = (PROJECT_ROOT / persist_dir).resolve()
    client = chromadb.PersistentClient(path=str(persist_path))
    collection = client.get_or_create_collection(name=collection_name)

    embedder = Embedder(emb_model)
    qemb = embedder.encode_one(args.task)

    qkwargs: Dict[str, Any] = {"query_embeddings": [qemb], "n_results": args.topk}
    where = build_where(args.category)
    if where:
        qkwargs["where"] = where

    res = collection.query(**qkwargs)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]

    context = format_context(docs, metas) if docs else ""

    system = (
        "你是高中教学助手。你必须基于提供的【检索资料】来生成教学材料，"
        "结构清晰可直接用于课堂。若资料不足，请明确指出缺口并给出补充建议。"
    )

    user = f"""任务：
{args.task}

【检索资料】
{context if context else "（未检索到资料）"}

输出要求：
- 用中文
- 给出：教学目标、重点难点、教学流程（含时间分配）、板书设计、例题与讲解、课堂练习、易错点提醒
- 内容要可直接复制到教案中
"""

    llm = OpenAIClient(api_key=api_key, base_url=base_url, timeout=timeout_seconds)
    resp = llm.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )

    text = resp.choices[0].message.content or ""
    print(text)

    # Save
    if args.out:
        out_path = (PROJECT_ROOT / args.out).resolve()
        ensure_dir(out_path.parent)
        out_path.write_text(text, encoding="utf-8")
        print(f"\n✅ Saved to: {out_path}")
        return

    if args.save:
        out_dir = PROJECT_ROOT / "output"
        ensure_dir(out_dir)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = safe_filename(args.task)
        out_path = out_dir / f"{ts}_{name}.md"
        out_path.write_text(text, encoding="utf-8")
        print(f"\n✅ Saved to: {out_path}")


if __name__ == "__main__":
    main()
