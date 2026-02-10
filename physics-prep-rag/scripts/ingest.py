#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ingest docs_text/raw/*.md into Chroma using LlamaIndex + LOCAL HuggingFace embeddings.

Run from project root:
  python3 scripts/ingest.py

This script does NOT call any online API.
First run will download the embedding model (~100-200MB).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

import yaml
import chromadb

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    cfg = load_config()

    docs_dir = PROJECT_ROOT / "docs_text" / "raw"
    if not docs_dir.exists():
        raise FileNotFoundError(f"docs_text/raw not found: {docs_dir}")

    # ---- Chunking params ----
    chunk_cfg = (cfg.get("chunking") or {})
    max_chars = int(chunk_cfg.get("max_chars", 1800))
    overlap_chars = int(chunk_cfg.get("overlap_chars", 200))

    # ---- Vector store params ----
    vs_cfg = (cfg.get("vector_store") or {})
    persist_dir = PROJECT_ROOT / str(vs_cfg.get("persist_dir", "index"))
    collection_name = str(vs_cfg.get("collection", "teaching_docs"))

    # ---- Embeddings (local HF) ----
    emb_cfg = (cfg.get("embeddings") or {})
    provider = str(emb_cfg.get("provider", "huggingface_local"))
    if provider != "huggingface_local":
        raise RuntimeError(f"Unsupported embeddings.provider: {provider}")

    model_ref = str(
        emb_cfg.get(
            "model",
            PROJECT_ROOT / ".hf_cache" / "BAAI" / "bge-small-zh-v1.5",
        )
    )

    cache_dir = PROJECT_ROOT / str(emb_cfg.get("cache_dir", ".hf_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔧 Using LOCAL embeddings: {model_ref}")
    print(f"📦 HF cache dir: {cache_dir}")

    embed_model = HuggingFaceEmbedding(
        model_name=model_ref,
        cache_folder=str(cache_dir),
    )

    splitter = SentenceSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
    )

    Settings.embed_model = embed_model
    Settings.node_parser = splitter

    # ---- Rebuild index cleanly ----
    if persist_dir.exists():
        print(f"🧹 Removing existing index dir: {persist_dir}")
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load documents ----
    print(f"📚 Loading markdown documents from: {docs_dir}")
    reader = SimpleDirectoryReader(
        input_dir=str(docs_dir),
        required_exts=[".md"],
        recursive=True,
        filename_as_id=True,
    )
    documents = reader.load_data()
    if not documents:
        print("No markdown documents found under docs_text/raw. Nothing to ingest.")
        return

    for d in documents:
        d.metadata = d.metadata or {}
        d.metadata["source_md"] = d.metadata.get("file_path", "")

    # ---- Setup Chroma ----
    print(f"🧠 Building Chroma index: {collection_name}")
    chroma_client = chromadb.PersistentClient(path=str(persist_dir))
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # ---- Build index via LlamaIndex (may NOT write to Chroma reliably) ----
    index = VectorStoreIndex.from_documents(
        documents,
        vector_store=vector_store,
        show_progress=True,
    )

    print(f"🔎 Chroma count (in-process) after LlamaIndex build: {chroma_collection.count()}")

    # ---- Fallback: manual chunk + embed + upsert (GUARANTEED WRITE) ----
    if chroma_collection.count() == 0:
        print("🧯 Fallback: manual chunk + embed + upsert to Chroma")

        nodes = splitter.get_nodes_from_documents(documents, show_progress=True)

        texts: List[str] = []
        metadatas = []
        ids = []

        for i, n in enumerate(nodes):
            texts.append(n.get_content())
            md = dict(n.metadata or {})
            md["chunk_id"] = i
            metadatas.append(md)
            ids.append(f"{collection_name}_chunk_{i}")

        print(f"🧾 Prepared {len(texts)} chunks")

        embeddings = embed_model.get_text_embedding_batch(
            texts, show_progress=True
        )

        chroma_collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        if hasattr(chroma_client, "persist"):
            chroma_client.persist()

        print("✅ Fallback upsert done. Chroma count =", chroma_collection.count())

    # ---- Persist LlamaIndex sidecars (optional but safe) ----
    try:
        index.storage_context.persist(persist_dir=str(persist_dir))
        print("💾 index.storage_context.persist() done")
    except Exception as e:
        print("⚠️ storage_context.persist() failed:", repr(e))

    print("\n✅ Ingestion complete.")
    print(f"- Documents: {len(documents)}")
    print(f"- Chroma persist dir: {persist_dir}")
    print(f"- Collection: {collection_name}")


if __name__ == "__main__":
    main()
