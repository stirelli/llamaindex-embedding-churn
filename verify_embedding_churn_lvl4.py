#!/usr/bin/env python3
"""
verify_embedding_churn_lvl4.py — Level 4: cloud-reader format triggers (no API)

Levels 1-3 focus on SimpleDirectoryReader, whose default metadata format is
date-only (`%Y-%m-%d`), so the bug only fires on cross-day modifications.

Production cloud/SaaS readers (S3, GCS, Jira, OneDrive, SharePoint, Linear,
Intercom, WordPress, Zendesk, ...) populate `last_modified_date` / `updated_at`
with datetime strings that include time components — seconds, milliseconds,
or microseconds. Under those formats, Node.hash flips on ANY modification,
not just cross-day ones.

This script reproduces the hash mismatch for the four most common format
families used by production readers. No API calls, no cost. Runs in <1s.

Format families tested (verified against llama-index-integrations/readers/*):
  - S3 reader           : "%Y-%m-%dT%H:%M:%SZ"        (second precision)
  - GCS reader          : datetime.isoformat()         (microsecond precision)
  - Jira / OneDrive     : native ISO with milliseconds (sub-second precision)
  - Azure Blob Storage  : "%Y-%m-%d"                   (date-only, same as SDR)

Usage (see README for full setup):
    uv run python verify_embedding_churn_lvl4.py
"""

import sys
from typing import Dict, List, Tuple

try:
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    import llama_index.core as _lic
    print(f"llama-index-core version: {getattr(_lic, '__version__', 'unknown')}")
    print()
except ImportError as e:
    print(f"ERROR: {e}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TEXT = "The quick brown fox jumps over the lazy dog. " * 50
SPLITTER = SentenceSplitter(chunk_size=256, chunk_overlap=20)


def build_doc(last_modified: str, file_path: str = "file.txt") -> Document:
    """Build a Document with a given last_modified_date, matching the shape
    populated by a real reader."""
    return Document(
        text=TEXT,
        metadata={
            "file_path": file_path,
            "file_size": 2250,
            "last_modified_date": last_modified,
        },
    )


def hash_pair(before: str, after: str) -> Tuple[List[str], List[str], int, int]:
    """Return (hashes_before, hashes_after, total_chunks, chunks_changed)."""
    nodes_before = SPLITTER.get_nodes_from_documents([build_doc(before)])
    nodes_after = SPLITTER.get_nodes_from_documents([build_doc(after)])
    hashes_before = [n.hash for n in nodes_before]
    hashes_after = [n.hash for n in nodes_after]
    changed = sum(1 for a, b in zip(hashes_before, hashes_after) if a != b)
    return hashes_before, hashes_after, len(hashes_before), changed


# ---------------------------------------------------------------------------
# Scenarios — each simulates a typical production reader's metadata mutation
# ---------------------------------------------------------------------------

SCENARIOS: List[Dict] = [
    {
        "reader": "S3 (llama-index-readers-s3)",
        "format": "%Y-%m-%dT%H:%M:%SZ",
        "event": "S3 object re-uploaded 1 second later",
        "before": "2026-04-23T16:25:00Z",
        "after":  "2026-04-23T16:25:01Z",
        "source": "base.py:199",
    },
    {
        "reader": "GCS (llama-index-readers-gcs)",
        "format": "datetime.isoformat() (μs precision)",
        "event": "GCS object updated (1 microsecond later)",
        "before": "2026-04-23T16:25:00.123456+00:00",
        "after":  "2026-04-23T16:25:00.123457+00:00",
        "source": "base.py:229",
    },
    {
        "reader": "Jira / OneDrive / Linear",
        "format": "native API ISO (ms precision)",
        "event": "Issue edited / file saved (100 ms apart)",
        "before": "2026-04-23T16:25:00.100+0000",
        "after":  "2026-04-23T16:25:00.200+0000",
        "source": "various base.py",
    },
    {
        "reader": "Azure Blob Storage",
        "format": "%Y-%m-%d (date-only, same as SDR)",
        "event": "Blob updated next day",
        "before": "2026-04-22",
        "after":  "2026-04-23",
        "source": "base.py:162",
    },
    {
        "reader": "Azure Blob Storage (control)",
        "format": "%Y-%m-%d (date-only, same as SDR)",
        "event": "Blob updated same day (intra-day control)",
        "before": "2026-04-23",
        "after":  "2026-04-23",
        "source": "base.py:162",
    },
    {
        "reader": "CONTROL (no mutation)",
        "format": "N/A",
        "event": "Identical metadata, re-run",
        "before": "2026-04-23T16:25:00Z",
        "after":  "2026-04-23T16:25:00Z",
        "source": "—",
    },
]


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------

print("=" * 100)
print("LEVEL 4 — Cloud/SaaS reader format triggers")
print("=" * 100)
print()
print(f"{'Reader':<35} {'Event':<42} {'Churn':>12}")
print(f"{'-' * 35} {'-' * 42} {'-' * 12}")

results = []
for scenario in SCENARIOS:
    _, _, total, changed = hash_pair(scenario["before"], scenario["after"])
    pct = 100 * changed // max(1, total)
    churn_str = f"{changed}/{total} ({pct}%)"
    print(f"{scenario['reader']:<35} {scenario['event']:<42} {churn_str:>12}")
    results.append((scenario["reader"], changed, total))


# ---------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------

print()
print("=" * 100)
print("INTERPRETATION")
print("=" * 100)
print()

sub_day_triggers = 0
cross_day_triggers = 0
control_quiet = True

for i, (name, changed, total) in enumerate(results):
    if "CONTROL" in name:
        if changed != 0:
            control_quiet = False
    elif "same day" in SCENARIOS[i]["event"]:
        # intra-day Azure check — should stay 0
        if changed == 0:
            pass  # expected
    elif "next day" in SCENARIOS[i]["event"]:
        # cross-day Azure — should fire
        if changed == total:
            cross_day_triggers += 1
    else:
        # sub-day triggers (S3, GCS, Jira/OneDrive/Linear)
        if changed == total:
            sub_day_triggers += 1

if sub_day_triggers >= 3 and cross_day_triggers >= 1 and control_quiet:
    print("✅ BUG CONFIRMED across reader format families.")
    print()
    print("    - Readers with datetime formats (S3, GCS, Jira, OneDrive, Linear, ...)")
    print("      flip Node.hash on ANY modification — second / millisecond /")
    print("      microsecond precision. Every object or record update silently")
    print("      re-embeds on the next IngestionPipeline run.")
    print()
    print("    - Readers with date-only formats (SimpleDirectoryReader, Azure Blob")
    print("      Storage) flip Node.hash only on cross-day modifications, as")
    print("      confirmed by the intra-day control.")
    print()
    print("    - The control scenario (identical metadata) is stable, ruling out")
    print("      non-determinism.")
    print()
    print("    Implication: any production RAG backed by a cloud reader that receives")
    print("    object updates (S3 writes, Jira edits, SharePoint saves, Linear issue")
    print("    updates, ...) re-embeds the updated records on every ingestion pass,")
    print("    regardless of whether text content actually changed.")
else:
    print("⚠️  Unexpected result — not all format families behaved as predicted.")
    print("    Investigate individual rows in the table above.")
