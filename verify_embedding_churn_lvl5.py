#!/usr/bin/env python3
"""
verify_embedding_churn_lvl5.py — Level 5: S3 E2E (the accidental non-fire)

Tests a subtle interaction: does the embedding-churn bug fire for S3-backed
ingestion? Intuitively yes — S3 object metadata has second-precision
`LastModified`, so every re-upload should flip the hash. Empirically no —
and the reason reveals a separate design gap in LlamaIndex.

Three experiments:

  Experiment A: Standard S3Reader.load_data() re-ingest flow
    Expected if bug fires: Phase-4 embed count > Phase-2 (re-upload triggers re-embed)
    Actual: no new calls (bug does NOT fire for default S3 path)

  Experiment B: Data-availability check
    Verifies that s3fs.modified(path) returns a datetime — so the data
    needed to populate temporal metadata is present in the fsspec backend.
    The bug-not-firing in A is not because the data is unavailable; it's
    because LlamaIndex doesn't query for it using the fsspec API.

  Experiment C: Custom file_metadata callable that DOES query s3fs.modified()
    Injects last_modified_date into the Document metadata via a user-supplied
    callable. Re-upload → new LastModified → hash flips → full re-embed.
    Bug fires as expected.

Conclusion: LlamaIndex's `default_file_metadata_func` in
`readers/file/base.py` looks for POSIX-style keys (`mtime`, `atime`,
`created`) in the stat dict. Fsspec cloud backends (s3fs, gcsfs, adlfs)
return API-style keys (`LastModified`, `updated`, etc.) instead. The
mismatch silently strips temporal metadata from cloud-backed Documents.
This accidentally suppresses the Node.hash churn bug for the default S3
code path. A fix to `default_file_metadata_func` — to use fsspec's
standard `fs.modified(path)` instead of `stat.get("mtime")` — would
activate the bug for every cloud backend simultaneously.

Requirements:
  - AWS credentials configured (aws sts get-caller-identity should succeed)
  - A bucket name in /tmp/test_bucket_name.txt OR set BUCKET_NAME in .env
  - `pip install llama-index-readers-s3` (or uv pip install)

Cost: ~$0.0001 (a few S3 PUT/GET operations). No OpenAI calls.

Usage:
    uv run python verify_embedding_churn_lvl5.py
"""

import os
import sys
import time
from pathlib import Path
from typing import List

from pydantic import PrivateAttr

try:
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.storage.docstore import SimpleDocumentStore
    from llama_index.core.vector_stores import SimpleVectorStore
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.readers.s3 import S3Reader
    import llama_index.core as _lic
    print(f"llama-index-core version: {getattr(_lic, '__version__', 'unknown')}")
except ImportError as e:
    print(f"ERROR: {e}")
    print("Run: uv pip install llama-index-core llama-index-readers-s3")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Resolve bucket name
# ---------------------------------------------------------------------------
BUCKET_FILE = Path("/tmp/test_bucket_name.txt")
if BUCKET_FILE.exists():
    BUCKET = BUCKET_FILE.read_text().strip()
else:
    BUCKET = os.environ.get("BUCKET_NAME")

if not BUCKET:
    print("ERROR: No bucket name found.")
    print("  Either write a bucket name to /tmp/test_bucket_name.txt")
    print("  or export BUCKET_NAME=your-bucket-name")
    sys.exit(1)

print(f"Using bucket: {BUCKET}")


# ---------------------------------------------------------------------------
# Counting embedder
# ---------------------------------------------------------------------------
class CountingEmbedding(BaseEmbedding):
    _call_count: int = PrivateAttr(default=0)

    @classmethod
    def class_name(cls):
        return "Counting"

    def _get_text_embedding(self, text):
        self._call_count += 1
        return [0.0] * 1536

    def _get_query_embedding(self, query):
        self._call_count += 1
        return [0.0] * 1536

    async def _aget_text_embedding(self, text):
        return self._get_text_embedding(text)

    async def _aget_query_embedding(self, q):
        return self._get_query_embedding(q)

    def _get_text_embeddings(self, texts):
        return [self._get_text_embedding(t) for t in texts]

    async def _aget_text_embeddings(self, texts):
        return self._get_text_embeddings(texts)

    @property
    def count(self):
        return self._call_count


# ---------------------------------------------------------------------------
# Setup: local files → upload to S3
# ---------------------------------------------------------------------------
PREFIX = "lvl5"
test_dir = Path("/tmp/s3_lvl5_files")
test_dir.mkdir(exist_ok=True)
for f in test_dir.glob("*.md"):
    f.unlink()

for i in range(3):
    (test_dir / f"doc_{i+1}.md").write_text(
        f"# Report {i+1}\n\n" + f"Content for document {i+1}. " * 15
    )

print(f"Uploading 3 test files to s3://{BUCKET}/{PREFIX}/ ...")
os.system(f"aws s3 cp {test_dir}/ s3://{BUCKET}/{PREFIX}/ --recursive --quiet")


# ===========================================================================
# EXPERIMENT A — Default S3Reader.load_data() flow
# ===========================================================================
print()
print("=" * 78)
print("EXPERIMENT A — Default S3Reader.load_data() flow")
print("=" * 78)

reader_a = S3Reader(bucket=BUCKET, prefix=PREFIX)
docstore_a = SimpleDocumentStore()
vstore_a = SimpleVectorStore()
embedder_a = CountingEmbedding()
pipeline_a = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=256, chunk_overlap=20), embedder_a],
    docstore=docstore_a,
    vector_store=vstore_a,
)

# Phase A1: first ingest
docs_a = reader_a.load_data()
pipeline_a.run(documents=docs_a)
print(f"Phase A1 (first ingest):    embed_calls = {embedder_a.count}")

# Phase A2: re-ingest, no change
reader_a._get_s3fs().invalidate_cache()
docs_a = S3Reader(bucket=BUCKET, prefix=PREFIX, invalidate_s3fs_cache=True).load_data()
pipeline_a.run(documents=docs_a)
print(f"Phase A2 (no change):       embed_calls = {embedder_a.count}  (expect unchanged)")

# Phase A3: re-upload same content (S3 LastModified advances)
time.sleep(2)
os.system(f"aws s3 cp {test_dir}/ s3://{BUCKET}/{PREFIX}/ --recursive --quiet")

# Phase A4: re-ingest after re-upload
docs_a = S3Reader(bucket=BUCKET, prefix=PREFIX, invalidate_s3fs_cache=True).load_data()
pipeline_a.run(documents=docs_a)
print(f"Phase A4 (after re-upload): embed_calls = {embedder_a.count}  "
      f"(expect unchanged if bug does NOT fire)")

# Inspect what metadata the reader produced
print()
print(f"Document metadata keys returned by S3Reader.load_data():")
print(f"  {list(docs_a[0].metadata.keys())}")
print(f"→ No temporal fields. Bug has no metadata to flip.")


# ===========================================================================
# EXPERIMENT B — Data-availability check
# ===========================================================================
print()
print("=" * 78)
print("EXPERIMENT B — Is the LastModified data accessible in the fsspec backend?")
print("=" * 78)

s3fs_client = S3Reader(bucket=BUCKET, prefix=PREFIX)._get_s3fs()
s3fs_client.invalidate_cache()
sample_path = f"{BUCKET}/{PREFIX}/doc_1.md"

stat_dict = s3fs_client.stat(sample_path)
modified_via_standard_api = s3fs_client.modified(sample_path)

print(f"s3fs.stat(path) keys: {sorted(stat_dict.keys())}")
print(f"→ No 'mtime' / 'atime' / 'created' (POSIX-style keys that default_file_metadata_func looks for).")
print(f"→ But 'LastModified' is present: {stat_dict.get('LastModified')}")
print()
print(f"s3fs.modified(path) returns: {modified_via_standard_api}")
print(f"→ Data IS available via fsspec's standard API. LlamaIndex just doesn't query it.")


# ===========================================================================
# EXPERIMENT C — Custom file_metadata callable → bug fires
# ===========================================================================
print()
print("=" * 78)
print("EXPERIMENT C — Custom file_metadata callable that uses s3fs.modified()")
print("=" * 78)

shared_s3fs = S3Reader(bucket=BUCKET, prefix=PREFIX)._get_s3fs()


def s3_aware_metadata(file_path: str) -> dict:
    """A file_metadata callable that properly queries the fsspec backend
    for LastModified, the way a correctly-written reader should."""
    shared_s3fs.invalidate_cache()
    return {
        "file_path": file_path,
        "file_size": shared_s3fs.size(file_path),
        "last_modified_date": shared_s3fs.modified(file_path).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


reader_c = S3Reader(bucket=BUCKET, prefix=PREFIX, file_metadata=s3_aware_metadata)
docstore_c = SimpleDocumentStore()
vstore_c = SimpleVectorStore()
embedder_c = CountingEmbedding()
pipeline_c = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=256, chunk_overlap=20), embedder_c],
    docstore=docstore_c,
    vector_store=vstore_c,
)

# Phase C1: first ingest with proper metadata
docs_c = reader_c.load_data()
print(f"Document metadata keys (with s3_aware_metadata): {list(docs_c[0].metadata.keys())}")
print(f"  last_modified_date: {docs_c[0].metadata.get('last_modified_date')}")
pipeline_c.run(documents=docs_c)
print(f"Phase C1 (first ingest):    embed_calls = {embedder_c.count}")

# Phase C2: re-ingest, no change
reader_c2 = S3Reader(bucket=BUCKET, prefix=PREFIX, file_metadata=s3_aware_metadata,
                     invalidate_s3fs_cache=True)
docs_c = reader_c2.load_data()
pipeline_c.run(documents=docs_c)
print(f"Phase C2 (no change):       embed_calls = {embedder_c.count}  (expect unchanged)")

# Phase C3: re-upload with delay so LastModified advances
time.sleep(2)
os.system(f"aws s3 cp {test_dir}/ s3://{BUCKET}/{PREFIX}/ --recursive --quiet")

# Phase C4: re-ingest after re-upload
reader_c3 = S3Reader(bucket=BUCKET, prefix=PREFIX, file_metadata=s3_aware_metadata,
                     invalidate_s3fs_cache=True)
docs_c = reader_c3.load_data()
print(f"  last_modified_date after re-upload: {docs_c[0].metadata.get('last_modified_date')}")
pipeline_c.run(documents=docs_c)
print(f"Phase C4 (after re-upload): embed_calls = {embedder_c.count}  "
      f"(expect HIGHER if bug fires)")


# ===========================================================================
# Summary
# ===========================================================================
print()
print("=" * 78)
print("SUMMARY")
print("=" * 78)
print()
a_fires = embedder_a.count > 3  # more than initial 3 embeds
c_fires = embedder_c.count > 3

print(f"  Experiment A (default S3Reader.load_data()):      "
      f"total embed calls = {embedder_a.count}  → bug fires: {a_fires}")
print(f"  Experiment C (custom s3_aware_metadata callable): "
      f"total embed calls = {embedder_c.count}  → bug fires: {c_fires}")
print()

if not a_fires and c_fires:
    print("✅ CONFIRMED: the bug does NOT fire for default S3Reader.load_data(),")
    print("   but DOES fire the moment a caller populates last_modified_date using")
    print("   the correct fsspec API (s3fs.modified()).")
    print()
    print("   The non-fire in experiment A is accidental: fsspec backends return")
    print("   keys like 'LastModified' that don't match the POSIX-style 'mtime'")
    print("   that default_file_metadata_func looks for in readers/file/base.py.")
    print()
    print("   A one-line fix to default_file_metadata_func (use fs.modified(path)")
    print("   instead of stat.get('mtime')) would activate the Node.hash churn bug")
    print("   for every fsspec-backed reader (S3, GCS, Azure Blob, etc.) at once.")
elif a_fires and c_fires:
    print("⚠️  Both experiments fired the bug — default path may have changed.")
elif not a_fires and not c_fires:
    print("⚠️  Neither experiment fired the bug — the Node.hash mechanism may have")
    print("   been patched upstream. Re-check with pinned llama-index-core==0.14.21.")
