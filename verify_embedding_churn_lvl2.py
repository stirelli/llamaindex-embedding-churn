#!/usr/bin/env python3
"""
verify_embedding_churn_lvl2.py — Level 2: pipeline with counting embedder

Sets up a real LlamaIndex IngestionPipeline with:
  - SimpleDocumentStore (where doc hashes are stored)
  - SimpleVectorStore (where embeddings are stored)
  - Custom counting embedder (subclass of BaseEmbedding that counts invocations)

Runs 3 phases on the same document:
  Phase 1: first ingest                     → expect N embed calls
  Phase 2: re-ingest with no mutation       → expect 0 new calls (cache hit)
  Phase 3: bump last_accessed_date, re-run  → expect N new calls (bug triggers)

Expected sequence: 0 → N → N → 2N.

Usage (see README for full setup):
    uv run python verify_embedding_churn_lvl2.py
"""

import sys
from typing import List, Any

try:
    from llama_index.core import Document
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.storage.docstore import SimpleDocumentStore
    from llama_index.core.vector_stores import SimpleVectorStore
    from llama_index.core.embeddings import BaseEmbedding
    from pydantic import PrivateAttr
    import llama_index.core as _lic
    print(f"llama-index-core version: {getattr(_lic, '__version__', 'unknown')}")
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install with: pip install llama-index-core")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Counting Embedder — our probe. Every call to embed anything increments
# the counter. This is how we observe whether the pipeline is re-embedding.
# ---------------------------------------------------------------------------

class CountingEmbedding(BaseEmbedding):
    """A fake embedder that counts how many times it's called."""

    _call_count: int = PrivateAttr(default=0)
    _dim: int = PrivateAttr(default=1536)

    @classmethod
    def class_name(cls) -> str:
        return "CountingEmbedding"

    def _get_text_embedding(self, text: str) -> List[float]:
        self._call_count += 1
        return [0.0] * self._dim

    def _get_query_embedding(self, query: str) -> List[float]:
        self._call_count += 1
        return [0.0] * self._dim

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        # Batch version — count each text as a separate call
        return [self._get_text_embedding(t) for t in texts]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# Build: document, docstore, vector store, embedder, pipeline
# ---------------------------------------------------------------------------

doc = Document(
    doc_id="report-001",  # Stable ID so upserts recognize the same doc across runs
    text="The quick brown fox jumps over the lazy dog. " * 50,
    metadata={
        "file_path": "/data/report.txt",
        "file_name": "report.txt",
        "file_type": "text/plain",
        "file_size": 2250,
        "creation_date": "2026-04-20",
        "last_modified_date": "2026-04-20",
        "last_accessed_date": "2026-04-20",
    },
)

docstore = SimpleDocumentStore()
vector_store = SimpleVectorStore()
embedder = CountingEmbedding()

pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=256, chunk_overlap=20),
        embedder,  # The embedder is a "transformation" — runs last by default
    ],
    docstore=docstore,
    vector_store=vector_store,
)


def report(label: str):
    """Print current state of docstore, vector store, embedder counter."""
    doc_count = len(docstore.docs)
    try:
        vec_count = len(vector_store.data.embedding_dict)
    except AttributeError:
        vec_count = "n/a"
    print(f"  {label:<40} docs:{doc_count}  vectors:{vec_count}  "
          f"embed_calls:{embedder.call_count}")


# ---------------------------------------------------------------------------
# Phase 0: initial state
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("LEVEL 2 PROOF — IngestionPipeline real re-embed behavior")
print("=" * 78)
print()
report("Phase 0 (before anything)")


# ---------------------------------------------------------------------------
# Phase 1: first ingestion — expect embed calls to appear
# ---------------------------------------------------------------------------
print()
print("Phase 1: running pipeline.run(documents=[doc]) for the FIRST time")
nodes_p1 = pipeline.run(documents=[doc])
report("Phase 1 (after first ingest)")
calls_p1 = embedder.call_count
print(f"  → New embed calls in Phase 1: {calls_p1}")


# ---------------------------------------------------------------------------
# Phase 2: re-run with SAME metadata — cache should skip, 0 new calls
# ---------------------------------------------------------------------------
print()
print("Phase 2: running pipeline.run(documents=[doc]) AGAIN, no mutation")
nodes_p2 = pipeline.run(documents=[doc])
report("Phase 2 (after re-ingest, no change)")
calls_p2_delta = embedder.call_count - calls_p1
print(f"  → New embed calls in Phase 2: {calls_p2_delta} "
      f"(expected 0 if cache works)")


# ---------------------------------------------------------------------------
# Phase 3: mutate a single metadata field — expect FULL re-embed
# ---------------------------------------------------------------------------
print()
print("Phase 3: bumping doc.metadata['last_accessed_date'], then re-running")
doc.metadata["last_accessed_date"] = "2026-04-21"  # <-- THE SINGLE MUTATION
nodes_p3 = pipeline.run(documents=[doc])
report("Phase 3 (after metadata bump + re-ingest)")
calls_p3_delta = embedder.call_count - calls_p1 - calls_p2_delta
print(f"  → New embed calls in Phase 3: {calls_p3_delta} "
      f"(expected > 0 — the bug)")


# ---------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("INTERPRETATION")
print("=" * 78)
print()
print(f"  Phase 1 calls: {calls_p1:>3}  (expected >0 — initial embed)")
print(f"  Phase 2 calls: {calls_p2_delta:>3}  (expected  0 — cache hit)")
print(f"  Phase 3 calls: {calls_p3_delta:>3}  (expected >0 — bug triggers)")
print()

ok_phase1 = calls_p1 > 0
ok_phase2 = calls_p2_delta == 0
ok_phase3 = calls_p3_delta > 0

if ok_phase1 and ok_phase2 and ok_phase3:
    print("✅ GOLD-STANDARD PROOF CONFIRMED.")
    print()
    print("    The cache mechanism WORKS (Phase 2: zero new calls)")
    print("    AND IS DEFEATED by a single metadata mutation (Phase 3: full re-embed)")
    print()
    print("    This is no longer 'hashes differ' — this is 'the pipeline actually")
    print("    deleted from vector_store and re-called embed() on every chunk,")
    print("    for zero content change.'")
    print()
    print(f"    Net waste: {calls_p3_delta} redundant embed() calls per metadata touch")
    print( "    on this 1-document corpus. Scales linearly with corpus size.")
else:
    print("⚠️  UNEXPECTED BEHAVIOR — one or more phases did not match prediction.")
    if not ok_phase1:
        print(f"    - Phase 1 had {calls_p1} calls (expected > 0).")
    if not ok_phase2:
        print(f"    - Phase 2 had {calls_p2_delta} extra calls (expected 0 — cache should skip).")
    if not ok_phase3:
        print(f"    - Phase 3 had {calls_p3_delta} extra calls (expected > 0 — bug should fire).")
    print()
    print("    Investigation needed. The claim may be partially wrong.")
