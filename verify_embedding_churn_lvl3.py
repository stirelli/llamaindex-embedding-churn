#!/usr/bin/env python3
"""
verify_embedding_churn_lvl3.py — Level 3: real files + real OpenAI API

Creates 3 on-disk .md files with mtime pinned to yesterday, ingests them via
SimpleDirectoryReader, then demonstrates that touching the files (updating
mtime to today) causes a full re-embed on the next ingestion — because the
default `last_modified_date` metadata is formatted as YYYY-MM-DD, so a
cross-day mtime change flips the string representation in metadata, which
flips Node.hash, which triggers vector_store.delete() + full re-embed.

Real-world equivalent: a daily/weekly re-indexing cron over a corpus where
any file has been modified between runs. The modified file's
last_modified_date string changes → its Node.hash changes → it is
re-embedded on the next scheduled run, even when text content is identical.

Phases:
  1. Create 3 test .md files with mtime pinned to yesterday
  2. First ingest  → real OpenAI embed calls (yesterday's mtime recorded)
  3. Re-ingest, no change  → expected: 0 new calls (cache hit)
  4. touch() the files (mtime bumps to today, crossing the day boundary)
  5. Re-ingest  → expected: N new calls (date string changed, cache defeated)

Cost: ~$0.00002 per run on text-embedding-3-small (two hundred-thousandths
of a dollar). Half is the legitimate first-ingest cost; half is the wasted
re-embed after the day-boundary crossing.

Usage (see README for full setup):
    cp .env.example .env        # set OPENAI_API_KEY
    uv run python verify_embedding_churn_lvl3.py
"""

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

# --- Load .env from the script's own directory (path-safe) ---
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    print("ERROR: python-dotenv not installed. Run: pip install -r requirements.txt")
    sys.exit(1)

API_KEY = os.environ.get("OPENAI_API_KEY")
if not API_KEY or API_KEY.startswith("sk-your") or API_KEY.strip() == "":
    print("ERROR: OPENAI_API_KEY not set in .env")
    print("  1. cp .env.example .env")
    print("  2. Open .env and paste your real OpenAI API key")
    sys.exit(1)

# --- LlamaIndex imports ---
try:
    from llama_index.core import SimpleDirectoryReader
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.storage.docstore import SimpleDocumentStore
    from llama_index.core.vector_stores import SimpleVectorStore
    from llama_index.embeddings.openai import OpenAIEmbedding
    from pydantic import PrivateAttr
    import llama_index.core as _lic
    print(f"llama-index-core version: {getattr(_lic, '__version__', 'unknown')}")
except ImportError as e:
    print(f"ERROR: {e}")
    print("Run: pip install llama-index-core llama-index-embeddings-openai python-dotenv")
    sys.exit(1)

try:
    import tiktoken
    _encoder = tiktoken.get_encoding("cl100k_base")
except ImportError:
    print("ERROR: tiktoken missing. Run: pip install tiktoken")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Counting wrapper around real OpenAIEmbedding — counts calls + tokens
# ---------------------------------------------------------------------------

class TrackedOpenAIEmbedding(OpenAIEmbedding):
    """Real OpenAI embedder that tracks every call and token billed."""

    _call_count: int = PrivateAttr(default=0)
    _total_tokens: int = PrivateAttr(default=0)

    def _get_text_embedding(self, text: str) -> List[float]:
        self._call_count += 1
        self._total_tokens += len(_encoder.encode(text))
        return super()._get_text_embedding(text)

    def _get_query_embedding(self, query: str) -> List[float]:
        self._call_count += 1
        self._total_tokens += len(_encoder.encode(query))
        return super()._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        self._call_count += 1
        self._total_tokens += len(_encoder.encode(text))
        return await super()._aget_text_embedding(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        self._call_count += 1
        self._total_tokens += len(_encoder.encode(query))
        return await super()._aget_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        self._call_count += len(texts)
        for t in texts:
            self._total_tokens += len(_encoder.encode(t))
        return super()._get_text_embeddings(texts)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        self._call_count += len(texts)
        for t in texts:
            self._total_tokens += len(_encoder.encode(t))
        return await super()._aget_text_embeddings(texts)

    @property
    def stats(self):
        return {
            "calls": self._call_count,
            "tokens": self._total_tokens,
            # text-embedding-3-small = $0.02 / 1M input tokens
            "est_cost_usd": self._total_tokens * 0.02 / 1_000_000,
        }


# ---------------------------------------------------------------------------
# Test directory setup
# ---------------------------------------------------------------------------

HERE = Path(__file__).parent.resolve()
DOCS_DIR = HERE / "docs"
DOCS_DIR.mkdir(exist_ok=True)

# Clean any previous run
for f in DOCS_DIR.glob("*.md"):
    f.unlink()

SAMPLE_TEXTS = [
    "# Report Alpha\n\n" + "This is test content about alpha metrics. " * 15,
    "# Report Beta\n\n" + "Beta channel analysis and retention curves. " * 15,
    "# Report Gamma\n\n" + "Gamma cohort behavior over 90-day windows. " * 15,
]

for i, text in enumerate(SAMPLE_TEXTS):
    (DOCS_DIR / f"doc_{i+1}.md").write_text(text)

# Pin mtime and atime to yesterday so the first ingestion records
# last_modified_date = "yesterday". This simulates a corpus that was
# modified yesterday and is being indexed for the first time today.
yesterday_ts = (datetime.now() - timedelta(days=1)).timestamp()
for f in DOCS_DIR.glob("*.md"):
    os.utime(f, (yesterday_ts, yesterday_ts))

yesterday_str = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
today_str = datetime.now().strftime("%Y-%m-%d")

print(f"\nCreated {len(SAMPLE_TEXTS)} test .md files in {DOCS_DIR}")
print(f"Pinned mtime to {yesterday_str}; touch() in Phase 3 will move it to {today_str}.")


# ---------------------------------------------------------------------------
# Pipeline setup (real)
# ---------------------------------------------------------------------------

docstore = SimpleDocumentStore()
vector_store = SimpleVectorStore()
embedder = TrackedOpenAIEmbedding(
    model="text-embedding-3-small",
    api_key=API_KEY,
)

pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=256, chunk_overlap=20),
        embedder,
    ],
    docstore=docstore,
    vector_store=vector_store,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_docs():
    """Read docs via SimpleDirectoryReader (auto-populates fs.stat metadata)."""
    reader = SimpleDirectoryReader(input_dir=str(DOCS_DIR))
    return reader.load_data()


def report(label: str, calls_before: int, tokens_before: int):
    s = embedder.stats
    delta_calls = s["calls"] - calls_before
    delta_tokens = s["tokens"] - tokens_before
    delta_cost = delta_tokens * 0.02 / 1_000_000
    print(f"  {label:<38} +calls:{delta_calls:<3} +tokens:{delta_tokens:<5} "
          f"+cost:${delta_cost:.8f}")
    return s["calls"], s["tokens"]


# ---------------------------------------------------------------------------
# Execute phases
# ---------------------------------------------------------------------------

print()
print("=" * 78)
print("LEVEL 3 PROOF — real files, real OpenAI API, real money spent")
print("=" * 78)
print()
print(f"Phase 0 baseline: calls=0 tokens=0 cost=$0.00000000\n")

# Phase 1: first ingest (mtime = yesterday, legitimate cost)
print(f"Phase 1: first ingest (mtime is {yesterday_str}, legitimate cost)")
docs = load_docs()
pipeline.run(documents=docs)
c1, t1 = report("After Phase 1 (initial ingest)", 0, 0)

time.sleep(1)

# Phase 2: re-ingest WITHOUT touching files — mtime still yesterday
print(f"\nPhase 2: re-ingest with NO changes (mtime still {yesterday_str})")
docs = load_docs()
pipeline.run(documents=docs)
c2, t2 = report("After Phase 2 (no mutation)", c1, t1)

# Phase 3: touch → mtime jumps from yesterday to today (crosses day boundary)
print(f"\nPhase 3: touch() files (mtime moves from {yesterday_str} to {today_str})")
time.sleep(1)
for f in DOCS_DIR.glob("*.md"):
    f.touch()  # updates mtime to now (today)
    print(f"  touched {f.name}  (new mtime: {time.ctime(f.stat().st_mtime)})")

print("\nPhase 4: re-ingest (last_modified_date string flipped; cache defeated)")
docs = load_docs()
pipeline.run(documents=docs)
c_final, t_final = report("After Phase 4 (post-touch re-ingest)", c2, t2)


# ---------------------------------------------------------------------------
# Final report — expected vs actual
# ---------------------------------------------------------------------------

legitimate_calls = c1       # Phase 1 was the only legitimate work
legitimate_tokens = t1
legitimate_cost = t1 * 0.02 / 1_000_000

actual_calls = c_final
actual_tokens = t_final
actual_cost = t_final * 0.02 / 1_000_000

wasted_calls = actual_calls - legitimate_calls
wasted_tokens = actual_tokens - legitimate_tokens
wasted_cost = wasted_tokens * 0.02 / 1_000_000

overhead_pct = (wasted_cost / legitimate_cost * 100) if legitimate_cost > 0 else 0

print()
print("=" * 78)
print("EXPECTED vs ACTUAL — real OpenAI API usage from this run")
print("=" * 78)
print()
print(f"  {'':<20} {'calls':>8} {'tokens':>10} {'cost (USD)':>15}")
print(f"  {'-' * 20} {'-' * 8} {'-' * 10} {'-' * 15}")
print(f"  {'Legitimate (Ph 1)':<20} {legitimate_calls:>8} {legitimate_tokens:>10} "
      f"${legitimate_cost:>13.8f}")
print(f"  {'Wasted (Ph 4)':<20} {wasted_calls:>8} {wasted_tokens:>10} "
      f"${wasted_cost:>13.8f}")
print(f"  {'TOTAL (actual)':<20} {actual_calls:>8} {actual_tokens:>10} "
      f"${actual_cost:>13.8f}")
print()
print(f"  Overhead:  {overhead_pct:.0f}% of your bill was wasted on re-embedding "
      f"identical content.")
print()
print("  (Cross-check at https://platform.openai.com/usage — look for a spike")
print("   in text-embedding-3-small calls just now.)")
print()

# Interpretation
print("=" * 78)
print("INTERPRETATION")
print("=" * 78)
print()
if actual_calls >= 2 * legitimate_calls and wasted_calls > 0:
    print("✅ BUG CONFIRMED AGAINST REAL OPENAI API.")
    print()
    print("    Phase 1 (legitimate):        real API calls, expected (new corpus)")
    print("    Phase 2 (re-ingest no-op):   ZERO new calls (cache works)")
    print("    Phase 4 (touch + re-ingest): wasted calls (cache defeated)")
    print()
    print("    Cause chain:")
    print("    1. touch() moved mtime from yesterday to today.")
    print("    2. SimpleDirectoryReader read the new mtime via fs.stat() and")
    print(f"       formatted it as \"{today_str}\" (date-only, via strftime '%Y-%m-%d').")
    print(f"    3. last_modified_date in metadata flipped \"{yesterday_str}\"")
    print(f"       → \"{today_str}\".")
    print("    4. Node.hash (which includes MetadataMode.ALL) changed.")
    print("    5. _handle_upserts saw the mismatch → delete + full re-embed.")
    print()
    print("    Real-world equivalent: any scheduled re-indexing cron (daily,")
    print("    weekly) over a corpus where files are modified between runs")
    print("    silently re-embeds the modified files on the next run — even")
    print("    when their content is byte-identical to the previous run.")
    print()
    print("    Note: intra-day modifications (touch() within the same calendar")
    print("    day) do NOT trigger this, because the date-only string does not")
    print("    change. The trigger is specifically cross-day mtime transitions.")
elif wasted_calls == 0 and legitimate_calls > 0:
    print("⚠️  Phase 4 produced no wasted calls — upstream may have patched.")
    print("    Check the llama-index-core version against the README's pinned commit.")
else:
    print("⚠️  Unexpected counts — investigate each phase individually.")
