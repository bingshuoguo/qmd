# Benchmarking Guide

`qmde bench` supports two evaluation formats:
- **v1 JSON fixtures**: lightweight sanity checks against a local collection.
- **v2 Canonical Qrels**: reproducible macro-averaged `nDCG@10`, `MRR@10`, and `Recall@1/3/5/10/20/30` with frozen index fingerprints and offline expansion artifacts.

---

## Legacy v1 Fixtures

From a git checkout, an example corpus and fixture ship in the repository (not included in the published npm tarball):

```sh
# One-time setup
qmde collection add test/eval-docs --name eval-docs
qmde embed -c eval-docs

# Table output
qmde bench src/bench/fixtures/example.json

# JSON output
qmde bench src/bench/fixtures/example.json --json
```

Against your own collection (works with npm-installed `qmde`):

```sh
qmde bench my-fixture.json -c my-collection
```

### Evaluated Backends

| Backend | What It Tests | Models Required |
|---|---|---|
| `bm25` | Soft-MSM BM25 full-text search only | None |
| `vector` | Vector semantic search only | Embedding |
| `hybrid` | BM25 + vector RRF fusion (no reranker) | Embedding |
| `full` | Full pipeline with expansion + reranking | All three |

### Custom v1 Fixture Format

```json
{
  "description": "My benchmark",
  "version": 1,
  "collection": "my-collection",
  "queries": [
    {
      "id": "find-auth",
      "query": "authentication flow",
      "type": "semantic",
      "expected_files": ["docs/auth-design.md"],
      "expected_in_top_k": 3
    }
  ]
}
```

`expected_files` are collection-relative paths as shown by `qmde ls`. The `type` field (`exact`, `semantic`, `topical`, `cross-domain`, `alias`) only groups reporting rows. Verify the target collection is indexed (`qmde ls <collection>`) before running.

---

## Canonical Qrels Benchmarks (v2)

The frozen `finetune/benchmarks/qmd-expansion-scifact-v1` benchmark (and external BEIR/FreshStack datasets prepared via `finetune/`) uses binary/graded qrels and standard IR metrics (`nDCG@10`, `MRR@10`, `Recall@1/3/5/10/20/30`). The v2 runner **never generates query expansions online**, guaranteeing apples-to-apples comparisons across models and retrieval changes.

### Workflow

Collection indexing and embedding are explicit operator steps:

```sh
# 1. Index and embed the benchmark corpus
qmde collection add "$(pwd)/finetune/benchmarks/qmd-expansion-scifact-v1/corpus" \
  --name qmd-expansion-scifact-v1
qmde embed -c qmd-expansion-scifact-v1

# 2. Freeze and verify the collection-scoped index fingerprint
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --check-index

# 3. Run the frozen original-query baseline (no expansions)
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --run raw

# 4. Generate a frozen, resumable expansion artifact per model
# Uses the production expansion prompt, grammar, and decoding; refuses to resume
# a .partial file if the generator model or profile hash changed.
npm run bench:expand -- \
  --benchmark finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf

# 5. Evaluate named runs against expansions/<run-name>.jsonl
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf

# Optional: isolate a single expansion channel (e.g. --only lex | vec | hyde)
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run candidate-v1 --model <candidate-model-id> --only vec
```

### Validation & Failure Semantics

- Each expansion JSONL must contain exactly one validated record per benchmark `qid`.
- Runs write `runs/<run-id>.json` (summary + provenance) and per-query rankings under `runs/results/`.
- **Retrieval errors** mark the run as failed and suppress the official summary.
- **Model format or generation errors** fall back to empty expansions for the affected query and are reported transparently via separate format/generation error rates.

For SFT training pipelines, distillation datasets, and experiment archive provenance, see [`finetune/README.md`](../../finetune/README.md) and [`finetune/SFT-EXPERIMENT-ARCHIVE.md`](../../finetune/SFT-EXPERIMENT-ARCHIVE.md). For full head-to-head results comparing upstream `tobi/qmd` vs `qmde` across all 5 benchmarks, see [Head-to-Head Benchmark Results](benchmark-results.md).
