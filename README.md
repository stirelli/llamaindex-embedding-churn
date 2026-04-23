# llamaindex-embedding-churn

Reproducer for a two-bug interaction in LlamaIndex that silently wastes embedding spend under specific conditions — and almost certainly wastes much more the moment a separate, unrelated design gap gets fixed.

## Summary

There are two independent bugs in `llama-index-core`:

**Bug 1 — Node.hash includes volatile metadata.**
`Node.hash` (`schema.py`) is computed over `MetadataMode.ALL`, which includes all metadata fields regardless of `excluded_embed_metadata_keys`. Under `IngestionPipeline._handle_upserts` (`ingestion/pipeline.py`), any hash mismatch between the docstore entry and the current node triggers `vector_store.delete()` followed by a full re-embedding — even when text content is byte-identical.

**Bug 2 — `default_file_metadata_func` uses POSIX-only stat keys.**
The function in `readers/file/base.py` looks for `stat.get("mtime")`, `stat.get("atime")`, `stat.get("created")` — keys that only exist for local filesystem stat dicts. Fsspec cloud backends (s3fs, gcsfs, adlfs) populate their stat dicts with API-style keys instead (`LastModified`, `updated`, etc.). The lookups return `None`, the dates are filtered out, and cloud-backed Documents arrive without temporal metadata.

**Combined effect**: Bug 2 silently suppresses Bug 1 for every fsspec-backed reader. The churn bug is real, but it only manifests under specific conditions — summarized below.

| Reader path | Temporal metadata populated? | Churn bug fires? |
|---|:-:|:-:|
| `SimpleDirectoryReader` over local filesystem | Yes — `last_modified_date` as `YYYY-MM-DD` | Yes, on cross-day modifications (E2E verified) |
| `SimpleDirectoryReader` over s3fs / gcsfs / adlfs | No — key mismatch filters temporal fields | No (E2E verified for S3) |
| Caller-supplied `file_metadata` using `fs.modified(path)` | Yes — at whatever precision the caller uses | Yes, on any modification (E2E verified for S3) |
| Reader `get_resource_info()` / `load_resource()` paths | Yes — each reader builds its own metadata | Yes, at the reader's native precision |
| Documents constructed manually with temporal metadata | Yes — by the user | Yes, at the user's chosen precision |

A one-line change in `default_file_metadata_func` — using `fs.modified(path)` (fsspec's standard API) instead of `stat.get("mtime")` — would activate Bug 1 simultaneously for every fsspec-backed reader in the ecosystem. The churn bug is "one fix away" from affecting S3, GCS, Azure Blob Storage, and every other fsspec-integrated reader.

## Real-world scenarios where the bug manifests today

- `SimpleDirectoryReader` + local filesystem + daily/weekly cron ingestion: any file modified between scheduled runs re-embeds on the next run (cross-day `last_modified_date` flip).
- Any reader that explicitly builds metadata with a datetime field (via `get_resource_info()`, a custom `file_metadata` callable, or manual Document construction) — re-embed on every source update at the precision of the datetime format.

## Reproducers

| Script | What it proves | Needs external services? |
|---|---|:-:|
| `verify_embedding_churn_lvl1.py` | Hash comparison across 4 metadata mutation types + 1 control. `Node.hash` flips on any included metadata change. | No |
| `verify_embedding_churn_lvl2.py` | Real `IngestionPipeline` with a counting `BaseEmbedding` subclass. Cache works when undisturbed; defeated by a metadata mutation. | No |
| `verify_embedding_churn_lvl3.py` | `SimpleDirectoryReader` + real `.md` files + real OpenAI API + cross-day `touch()`. Billed usage appears on the OpenAI dashboard. | OpenAI API key |
| `verify_embedding_churn_lvl4.py` | Hash comparison for reader-format families (second / millisecond / microsecond / date-only precision). Manually-constructed Documents only. | No |
| `verify_embedding_churn_lvl5.py` | S3 E2E: three experiments showing (A) default `S3Reader.load_data()` does NOT fire the bug, (B) `LastModified` is available via `fs.modified()`, (C) a proper `file_metadata` callable activates the bug on re-upload. | AWS credentials + an S3 bucket |

## Prerequisites

- Python 3.11 or later
- [`uv`](https://docs.astral.sh/uv/) — install with `curl -LsSf https://astral.sh/uv/install.sh | sh`
- (Level 3 only) an OpenAI account with an API key
- (Level 5 only) AWS credentials configured, an S3 bucket, and `llama-index-readers-s3`

## Setup

```bash
uv venv
uv pip install -r requirements.txt
```

For Level 3, configure an API key:

```bash
cp .env.example .env
# edit .env, set OPENAI_API_KEY=sk-...
```

For Level 5, also install the S3 reader and prepare a bucket:

```bash
uv pip install llama-index-readers-s3
aws s3 mb s3://your-bucket-name
echo "your-bucket-name" > /tmp/test_bucket_name.txt
```

The `.env` file is gitignored.

## Run

```bash
uv run python verify_embedding_churn_lvl1.py
uv run python verify_embedding_churn_lvl2.py
uv run python verify_embedding_churn_lvl3.py   # billed: ~$0.00002
uv run python verify_embedding_churn_lvl4.py
uv run python verify_embedding_churn_lvl5.py   # a few cents of S3 request fees
```

Level 3 cost breakdown (`text-embedding-3-small`, ~600 tokens per run):

| Phase | Tokens | Legitimate? |
|---|---|---|
| 1 — first ingest (mtime = yesterday) | ~600 | Yes (corpus was empty) |
| 2 — re-ingest, no change | 0 | Cache hit — correct behavior |
| 4 — re-ingest after cross-day `touch()` | ~600 | **Wasted** — identical content, re-embedded |

Expected cost if the hash excluded volatile metadata: **~$0.000012**.
Actual cost: **~$0.000024** (2× expected — 50% of the bill is wasted re-embedding).

## Expected output

### Level 1
```
Scenario   Text same?  Hash same?  Churn
atime      True        False       4/4 (100%)
mtime      True        False       4/4 (100%)
size       True        False       4/4 (100%)
ctime      True        False       4/4 (100%)
CONTROL    True        True        0/4 (0%)
```

### Level 2
```
Phase 0: docs:0  vectors:0  embed_calls:0
Phase 1: docs:1  vectors:4  embed_calls:4     # first ingest
Phase 2: docs:1  vectors:4  embed_calls:4     # cache hit, 0 new
Phase 3: docs:1  vectors:4  embed_calls:8     # +4 after metadata mutation
```

### Level 3
Same pattern as Level 2 with real `text-embedding-3-small` calls. Cross-check billed usage at https://platform.openai.com/usage.

### Level 4
```
Reader                        Event                                     Churn
S3-format metadata            object re-uploaded 1 second later         3/3 (100%)
GCS-format metadata           object updated (1 microsecond later)      3/3 (100%)
Jira / OneDrive / Linear      issue edited / file saved (100 ms apart)  3/3 (100%)
Azure Blob-format             next-day update                           3/3 (100%)
Azure Blob-format (control)   same-day update                           0/3 (0%)
CONTROL (no mutation)         identical metadata, re-run                0/3 (0%)
```

### Level 5
```
Experiment A (default S3Reader.load_data()):      total embed_calls = 3  → bug fires: False
Experiment C (custom s3_aware_metadata callable): total embed_calls = 6  → bug fires: True
```

## Pinned versions

- `llama-index-core == 0.14.21`
- `llama-index-embeddings-openai == 0.6.0`
- `python-dotenv == 1.1.0`
- `tiktoken == 0.9.0`

The `llama-index` monorepo commit analyzed at the time of writing: `5802b8ded5a3a0ed9b8153805134bfcde09eb375`.

## License

MIT
