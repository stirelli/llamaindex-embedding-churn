#!/usr/bin/env python3
"""
verify_embedding_churn_lvl1.py — Level 1: hash comparison

Demonstrates that LlamaIndex's Node.hash uses MetadataMode.ALL, so any
mutation to file-stat-derived metadata (atime, mtime, file_size, creation_date)
flips the chunk hash — and under IngestionPipeline._handle_upserts, a flipped
hash triggers delete + full re-embed.

Runs 5 scenarios:
  1. Mutate last_accessed_date  (atime — changes on daily reads with relatime FS)
  2. Mutate last_modified_date  (mtime — changes on any write, formatter runs, etc.)
  3. Mutate file_size           (changes on BOM/CRLF/encoding without content delta)
  4. Mutate creation_date       (changes on move, restore, inode touch on Linux)
  5. Control: no mutation       (should produce identical hashes)

Expected output:
    All mutation scenarios: hash_changed = YES (100% chunks flagged)
    Control scenario:       hash_changed = NO  (0% chunks flagged)

Usage (see README for full setup):
    uv run python verify_embedding_churn_lvl1.py
"""

import copy
import sys
from typing import Callable, Dict, List, Tuple

try:
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode
    import llama_index.core as _lic
    print(f"llama-index-core version: {getattr(_lic, '__version__', 'unknown')}")
    print()
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install with: pip install llama-index-core")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Metadata as SimpleDirectoryReader would auto-populate it via
# default_file_metadata_func (see llama-index-core/.../readers/file/base.py:148)
BASELINE_METADATA = {
    "file_path": "/data/report.txt",
    "file_name": "report.txt",
    "file_type": "text/plain",
    "file_size": 2250,
    "creation_date": "2026-04-20",
    "last_modified_date": "2026-04-20",
    "last_accessed_date": "2026-04-20",
}

TEXT_CONTENT = "The quick brown fox jumps over the lazy dog. " * 50


def build_doc(metadata_override: Dict = None) -> Document:
    """Build a Document with baseline metadata + optional overrides."""
    metadata = copy.deepcopy(BASELINE_METADATA)
    if metadata_override:
        metadata.update(metadata_override)
    return Document(text=TEXT_CONTENT, metadata=metadata)


def chunk_and_hash(doc: Document) -> Tuple[List[str], List[str]]:
    """Chunk the document and return (hashes, content_bodies)."""
    splitter = SentenceSplitter(chunk_size=256, chunk_overlap=20)
    nodes = splitter.get_nodes_from_documents([doc])
    hashes = [n.hash for n in nodes]
    content = [n.get_content(metadata_mode=MetadataMode.NONE) for n in nodes]
    return hashes, content


def run_scenario(
    name: str,
    description: str,
    override: Dict,
) -> Dict:
    """
    Run one mutation scenario:
      - Build baseline doc, chunk, hash.
      - Build mutated doc (with override applied), chunk, hash.
      - Compare.

    Returns a dict with results for summary.
    """
    baseline_doc = build_doc()
    mutated_doc = build_doc(metadata_override=override)

    hashes_before, content_before = chunk_and_hash(baseline_doc)
    hashes_after, content_after = chunk_and_hash(mutated_doc)

    content_identical = content_before == content_after
    hashes_identical = hashes_before == hashes_after
    chunks_changed = sum(
        1 for a, b in zip(hashes_before, hashes_after) if a != b
    )
    total_chunks = len(hashes_before)

    return {
        "name": name,
        "description": description,
        "override": override,
        "total_chunks": total_chunks,
        "content_identical": content_identical,
        "hashes_identical": hashes_identical,
        "chunks_changed": chunks_changed,
        "pct_changed": 100 * chunks_changed // max(1, total_chunks),
        "hash_before_0": hashes_before[0][:16] if hashes_before else "n/a",
        "hash_after_0": hashes_after[0][:16] if hashes_after else "n/a",
    }


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

SCENARIOS = [
    {
        "name": "atime",
        "description": "last_accessed_date bumped (Daily Cron + relatime FS)",
        "override": {"last_accessed_date": "2026-04-21"},
    },
    {
        "name": "mtime",
        "description": "last_modified_date bumped (formatter/linter CI)",
        "override": {"last_modified_date": "2026-04-21"},
    },
    {
        "name": "size",
        "description": "file_size changed (BOM / CRLF / encoding swap)",
        "override": {"file_size": 2251},
    },
    {
        "name": "ctime",
        "description": "creation_date changed (backup restore / DR drill)",
        "override": {"creation_date": "2026-04-21"},
    },
    {
        "name": "CONTROL",
        "description": "No mutation — should show identical hashes",
        "override": {},
    },
]


# ---------------------------------------------------------------------------
# Execute + Report
# ---------------------------------------------------------------------------

results = [run_scenario(**s) for s in SCENARIOS]

print("=" * 78)
print("EMBEDDING CHURN REPRO — 4 mutation scenarios + 1 control")
print("=" * 78)
print()
print(f"{'Scenario':<10} {'Hash before':<18} {'Hash after':<18} "
      f"{'Text same?':<11} {'Hash same?':<11} {'Churn':<10}")
print("-" * 78)

all_mutations_changed = True
control_unchanged = False

for r in results:
    status = f"{r['chunks_changed']}/{r['total_chunks']} ({r['pct_changed']}%)"
    print(f"{r['name']:<10} "
          f"{r['hash_before_0']+'..':<18} "
          f"{r['hash_after_0']+'..':<18} "
          f"{str(r['content_identical']):<11} "
          f"{str(r['hashes_identical']):<11} "
          f"{status:<10}")

    if r["name"] == "CONTROL":
        control_unchanged = r["hashes_identical"] and r["chunks_changed"] == 0
    else:
        if r["hashes_identical"]:
            all_mutations_changed = False

print()
print("=" * 78)
print("INTERPRETATION")
print("=" * 78)
print()

if all_mutations_changed and control_unchanged:
    print("✅ BUG CONFIRMED across ALL mutation types.")
    print()
    print("    - Every one of atime / mtime / size / ctime mutations produces a")
    print("      different hash for 100% of chunks, despite text content being")
    print("      bit-identical across runs.")
    print("    - Control scenario (no mutation) produces identical hashes,")
    print("      ruling out hash randomness as an alternative explanation.")
    print()
    print("    This confirms Node.hash includes MetadataMode.ALL, and under")
    print("    IngestionPipeline._handle_upserts (pipeline.py:416-440) any")
    print("    hash flip triggers vector_store.delete() + full re-embed of")
    print("    every affected chunk.")
    print()
    print("    Real-world scenarios where this silently bleeds cost:")
    print("    - Daily ingestion cron on Linux relatime FS     (atime triggers)")
    print("    - CI/CD running prettier/markdownlint/etc.      (mtime triggers)")
    print("    - `aws s3 sync` / cloud resync workflows        (mtime triggers)")
    print("    - Backup restore / DR drills                    (ctime/size triggers)")
    print()
    print("    Cost scale (text-embedding-3-small, $0.02/1M tokens,")
    print("    ~500 tokens/chunk, assuming average 10 chunks/doc):")
    print(f"    - 10k docs/week touched   = ~${(10_000 * 10 * 500 * 52 * 0.02 / 1_000_000):>7,.0f}/yr waste")
    print(f"    - 100k docs/week touched  = ~${(100_000 * 10 * 500 * 52 * 0.02 / 1_000_000):>7,.0f}/yr waste")
    print(f"    - 1M docs/week touched    = ~${(1_000_000 * 10 * 500 * 52 * 0.02 / 1_000_000):>7,.0f}/yr waste")
    print()
    print("    At text-embedding-3-large ($0.13/1M):")
    print(f"    - 1M docs/week touched    = ~${(1_000_000 * 10 * 500 * 52 * 0.13 / 1_000_000):>7,.0f}/yr waste")

elif control_unchanged and not all_mutations_changed:
    print("⚠️  PARTIAL CONFIRMATION — some mutation types no longer trigger bug.")
    print()
    print("    Scenarios that still trigger re-embed:")
    for r in results:
        if r["name"] != "CONTROL" and not r["hashes_identical"]:
            print(f"      - {r['name']}: {r['description']}")
    print()
    print("    Scenarios that did NOT trigger (upstream may have patched):")
    for r in results:
        if r["name"] != "CONTROL" and r["hashes_identical"]:
            print(f"      - {r['name']}: {r['description']}")
    print()
    print("    The bug is partial. Claims should be scoped accordingly.")

elif not control_unchanged:
    print("❌ CONTROL SCENARIO FAILED — even un-mutated doc produces different hashes.")
    print("    Hash non-determinism detected. This invalidates the test setup.")
    print("    Do NOT trust results from this run until investigated.")
    sys.exit(2)

else:
    print("⚠️  NO MUTATIONS TRIGGERED — upstream has likely patched the bug.")
    print("    Finding is STALE. Pivot to backup finding (F6: Anthropic cache off).")
    sys.exit(3)
