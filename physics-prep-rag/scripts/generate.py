#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate teaching materials with RAG.

Usage:
  python scripts/generate.py --task "请从资料中找出：圆周运动的定义、3个关键公式、一个典型例题（含解），并注明出处片段编号"
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import yaml
import chromadb
from openai import OpenAI as OpenAIClient

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------- utils ----------

def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_prompt(task: str, context: str) -> str:
    return f"""你是一名经验丰富的高中物理教师助理。请严格基于【资料摘录】完成【任务】。

要求：
1) 只能使用资料摘录中的信息进行回答，不得编造。
2) 所有结论、定义、公式、例题，必须来自资料。
3) 每一条内容后必须标注引用的片段编号，例如：[片段12]。
4) 如果资料中不存在相关内容，请明确写“资料中未给出”。

【任务】
{task}

【资料摘录】
{context}

【输出格式】
- 使用 Markdown
- 条目化、结构清晰
- 每一条结论后必须有引用编号
"""


# ---------- main ----------

def main() -> None:
    cfg = load_config()

    # ---- CLI ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    # ---- Vector store config ----
    vs_cfg = cfg.get("vector_store", {})
    persist_dir = PROJECT_ROOT / vs_cfg.get("persist_dir", "index")
    collection_name = vs_cfg.get("collection", "teaching_docs")

    if not persist_dir.exists():
        raise FileNotFoundError(f"Chroma index not found: {persist_dir}")

    # ---- Chunking ----
    chunk_cfg = cfg.get("chunking", {})
    chunk_size = int(chunk_cfg.get("max_chars", 1800))
    chunk_overlap = int(chunk_cfg.get("overlap_chars", 200))

    # ---- Embeddings (LOCAL, 与 ingest 完全一致) ----
    emb_cfg = cfg.get("embeddings", {})
    model_ref = emb_cfg.get(
        "model",
        PROJECT_ROOT / ".hf_cache" / "BAAI" / "bge-small-zh-v1.5",
    )
    cache_dir = PROJECT_ROOT / emb_cfg.get("cache_dir", ".hf_cache")

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=str(model_ref),
        cache_folder=str(cache_dir),
    )
    Settings.node_parser = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # ---- Load Chroma ----
    chroma_client = chromadb.PersistentClient(path=str(persist_dir))
    chroma_collection = chroma_client.get_collection(collection_name)

    print("📦 Chroma persist_dir:", persist_dir)
    print("📦 Collection:", collection_name)
    print("📦 Collection count:", chroma_collection.count())

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # ---- Retrieve ----
    retriever = index.as_retriever(similarity_top_k=args.topk)
    results = retriever.retrieve(args.task)

    if not results:
        context = "（未检索到任何资料片段）"
    else:
        parts = []
        for r in results:
            node = r.node
            md = node.metadata or {}

            # ⭐ 使用 ingest 时写入的 chunk_id，保证稳定可引用
            chunk_id = md.get("chunk_id", "unknown")
            src = md.get("source_md", "")

            parts.append(
                f"### 片段{chunk_id}\n"
                f"来源：{src}\n\n"
                f"{node.get_content()}"
            )

        context = "\n\n---\n\n".join(parts)

    # ---- Save retrieval debug ----
    debug_path = PROJECT_ROOT / "output" / "debug_retrieval.md"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(context, encoding="utf-8")
    print(f"🧪 Retrieval debug saved: {debug_path}")

    # ---- Build prompt ----
    prompt = build_prompt(args.task, context)

    # ---- LLM ----
    llm_cfg = cfg.get("llm", {})
    base_url = llm_cfg.get("base_url")
    api_key_env = llm_cfg.get("api_key_env", "OPENAI_API_KEY")
    model = llm_cfg.get("model", "qwen-plus")
    temperature = float(llm_cfg.get("temperature", 0.2))
    timeout = int(llm_cfg.get("timeout_seconds", 60))

    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {api_key_env}")

    client = OpenAIClient(
        api_key=api_key,
        base_url=base_url,
    )

    # ---- Generate ----
    chat = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        timeout=timeout,
    )
    resp = chat.choices[0].message.content

    # ---- Write output ----
    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() else "_" for c in args.task)[:40]
    out_path = out_dir / f"{ts}_{safe_name}.md"
    out_path.write_text(resp, encoding="utf-8")

    print("\n✅ Generation complete.")
    print(f"- Retrieved chunks: {len(results)}")
    print(f"- Output: {out_path}")


if __name__ == "__main__":
    main()
