#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ingest manifest.jsonl -> Chroma (persist in ./index), with:
- incremental update via local state file
- store category in metadata for filtering
- compute embeddings locally using transformers (bge-small-zh-v1.5)

Run (from physics-prep-rag/):
  python3 scripts/ingest.py --rebuild
  python3 scripts/ingest.py
  python3 scripts/ingest.py --category Physics_QJ
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any, List, Iterable, Optional

import yaml
from tqdm import tqdm

import chromadb

# Embedding with transformers (no sentence-transformers dependency)
import torch
from transformers import AutoTokenizer, AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/parse_all.py first.")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rows.append(json.loads(ln))
    return rows


def batched(items: List[Any], bs: int) -> Iterable[List[Any]]:
    for i in range(0, len(items), bs):
        yield items[i : i + bs]


def load_state(state_path: Path) -> Dict[str, str]:
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state_path: Path, state: Dict[str, str]) -> None:
    ensure_dir(state_path.parent)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def build_category_set(s: str) -> Optional[set[str]]:
    s = (s or "").strip()
    if not s:
        return None
    return {x.strip() for x in s.split(",") if x.strip()}


# -----------------------------
# Embeddings (BGE style mean pooling)
# -----------------------------

def mean_pooling(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class Embedder:
    def __init__(self, model_name_or_path: str, device: str = ""):
        self.model_name_or_path = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path)
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 16, max_length: int = 512) -> List[List[float]]:
        out: List[List[float]] = []
        for batch in batched(texts, batch_size):
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            outputs = self.model(**enc)
            emb = mean_pooling(outputs.last_hidden_state, enc["attention_mask"])

            # optional: normalize for cosine similarity
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

            out.extend(emb.detach().cpu().tolist())
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default="manifest.jsonl")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--batch", type=int, default=64, help="Chroma upsert batch size")
    ap.add_argument("--emb_batch", type=int, default=16, help="Embedding batch size")
    ap.add_argument("--category", type=str, default="", help="Only ingest given category (comma-separated). Optional.")
    args = ap.parse_args()

    cfg = load_config()
    vs = cfg.get("vector_store") or {}
    persist_dir = str(vs.get("persist_dir", "index"))
    collection_name = str(vs.get("collection", "teaching_docs"))

    emb_cfg = cfg.get("embeddings") or {}
    emb_model = str(emb_cfg.get("model", "BAAI/bge-small-zh-v1.5"))
    cache_dir = str(emb_cfg.get("cache_dir", ".hf_cache"))

    # Ensure HF cache
    os.environ.setdefault("HF_HOME", str((PROJECT_ROOT / cache_dir).resolve()))

    persist_path = (PROJECT_ROOT / persist_dir).resolve()
    ensure_dir(persist_path)

    client = chromadb.PersistentClient(path=str(persist_path))

    if args.rebuild:
        try:
            client.delete_collection(collection_name)
            print(f"🗑️  Deleted collection: {collection_name}")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=collection_name)

    manifest_path = (PROJECT_ROOT / args.manifest).resolve()
    rows = read_jsonl(manifest_path)

    catset = build_category_set(args.category)
    if catset:
        rows = [r for r in rows if str(r.get("category") or "") in catset]

    # incremental state file
    state_path = persist_path / f".{collection_name}.state.json"
    state = load_state(state_path)

    to_upsert: List[Dict[str, Any]] = []
    skipped = 0

    for r in rows:
        cid = str(r.get("chunk_id", "")).strip()
        chash = str(r.get("content_hash", "")).strip()
        txt = r.get("text", "")

        if not cid or txt is None:
            continue

        if chash and state.get(cid) == chash:
            skipped += 1
            continue

        # skip empty text
        if not str(txt).strip():
            continue

        to_upsert.append(r)

    print(f"📦 persist_dir: {persist_path}")
    print(f"📦 collection: {collection_name}")
    print(f"🧾 manifest rows: {len(rows)}")
    print(f"⏭️  skipped unchanged: {skipped}")
    print(f"⬆️  to upsert: {len(to_upsert)}")

    if not to_upsert:
        print("✅ Nothing to update.")
        return

    # Load embedder once
    embedder = Embedder(emb_model)

    for batch_rows in tqdm(list(batched(to_upsert, args.batch)), desc="Embedding+Upsert"):
        ids: List[str] = []
        docs: List[str] = []
        metas: List[Dict[str, Any]] = []

        for r in batch_rows:
            cid = str(r.get("chunk_id"))
            text = str(r.get("text") or "")
            meta = {
                "category": str(r.get("category") or "Other"),
                "source_rel": str(r.get("source_rel") or ""),
                "source_type": str(r.get("source_type") or ""),
                "locator": str(r.get("locator") or ""),
                "ocr_used": bool(r.get("ocr_used", False)),
                "md_path": str(r.get("md_path") or ""),
                "text_len": int(r.get("text_len") or len(text)),
            }
            extra = r.get("extra") or {}
            if isinstance(extra, dict) and extra:
                meta["extra"] = extra

            ids.append(cid)
            docs.append(text)
            metas.append(meta)

        # embeddings
        embs = embedder.encode(docs, batch_size=args.emb_batch)

        # upsert (fallback logic)
        try:
            collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        except Exception:
            try:
                collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
            except Exception:
                try:
                    collection.delete(ids=ids)
                except Exception:
                    pass
                collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)

        # update state
        for r in batch_rows:
            cid = str(r.get("chunk_id", "")).strip()
            chash = str(r.get("content_hash", "")).strip()
            if cid and chash:
                state[cid] = chash

    save_state(state_path, state)
    print(f"✅ Done. State saved: {state_path}")


if __name__ == "__main__":
    main()
