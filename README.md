# QMD Enhanced (`qmde`)

**On-device hybrid search for markdown notes, docs, and AI agent knowledge bases — rebuilt around measurable retrieval quality.**

> **Independent enhanced distribution evolved from [tobi/qmd](https://github.com/tobi/qmd).**
> Installs as `qmde` (coexists cleanly with upstream `qmd`) while remaining **100% compatible with existing `qmd` SQLite indexes, collections, and configs** — zero schema migration and zero re-indexing required.

```mermaid
flowchart LR
  Q[User Query] --> X["Query Expansion (VH-SFT)"]
  Q --> FTS["BM25 Search (Soft-MSM)"]
  Q --> VS[Vector Search]
  X --> HYDE[HyDE]
  X --> VEC[Vec dense sentences]
  HYDE --> VS
  VEC --> VS
  VS --> RRF[Reciprocal Rank Fusion]
  FTS --> RRF
  RRF --> RR[LLM Reranker]
  RRF --> RF[Rank Fusion]
  RR --> RF
  RF --> OUT[Final ranked results]
```

All inference runs locally via `node-llama-cpp` and GGUF models. The default VH-SFT expansion model generates only `hyde` (1 hypothetical passage) and `vec` (1–2 complementary semantic queries), routed exclusively to vector search — there is no `lex` expansion. The original query runs on both BM25 (with Soft-MSM multi-term reranking) and vector search, then all lists fuse via RRF (Top 40) and combine with the cross-encoder reranker through Rank Fusion. *(Manual structured queries still accept explicit `lex:` sub-queries.)*

---

## What's Enhanced vs Upstream `tobi/qmd`

| Area | Upstream `tobi/qmd` | QMD Enhanced (`qmde`) |
|---|---|---|
| **Query Expansion** | `tobil/qmd-query-expansion-1.7B` emitting `lex`/`vec`/`hyde` | Fine-tuned **v2-VH SFT** ([`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`](https://huggingface.co/BiteCloud/qmd-query-expansion-vh-1.7B-gguf)) under a pinned **Profile D** contract (`hyde` + `vec` only, empty system prompt, greedy decoding, strict grammar & natural-stop fallback) |
| **BM25 / FTS5** | Strict all-term `AND` queries | Stopword filtering + narrowed prefix wildcards + **Soft-MSM** multi-term reranking (`N=1` exact, `N=2` AND→OR fallback, `N≥3` OR Top-200 rescored with soft match threshold & term-length coverage) + adaptive RRF weight (`2.0×` → `1.0×` when relaxed) |
| **Reranker Fusion** | Position-aware score blend | **Rank Fusion**: `1/(60 + rrf_rank) + 1/(60 + rerank_rank)` — monotonic in both orders, insensitive to reranker calibration |
| **Evaluation** | Legacy v1 fixture checks | **Bench v2**: canonical qrels (`nDCG@10`, `R@1..30`, `MRR@10`), frozen index fingerprints, resumable expansion generation, and offline injection seams |
| **Packaging** | `@tobilu/qmd` (`qmd` CLI) | `qmde` package & CLI — coexists side-by-side with `qmd` and reuses existing `~/.config/qmd` & `~/.cache/qmd` |

### Measured Retrieval Gains

Evaluated on frozen public BEIR / FreshStack benchmarks (paired stratified bootstrap, 20,000 resamples; zero index rebuilds):

| Pipeline / Milestone | Benchmarks (Queries) | Baseline `nDCG@10` | Enhanced `nDCG@10` | Key Impact |
|---|---|---:|---:|---|
| **Pure BM25 (`qmde search`)** — Soft-MSM vs strict `AND` | 5 sets (2,254 q: FiQA, SciFact, Android, Webmasters, FreshStack) | `0.1060` | **`0.3668`** (`+0.2608`) | Zero-hit rate **`71.1% → 0.03%`**, R@30 `+0.4078` |
| **Reranker Fusion** — Rank Fusion vs position-aware blend | 3 sets (1,647 q: FiQA, SciFact, Android) | `0.539` | **`0.588`** (`+0.049`) | Fixes non-monotonic score blending |
| **Query Expansion** — v2-VH SFT (Q8_0, Profile D) | 3 sets (1,647 q) | `0.588` | **`0.591`** | Significant R@30 `+1.6–3.2pp`, Pool Recall `+2.7pp` |
| **Full Online Hybrid (`qmde query`)** — Soft-MSM + v2-VH + Rank Fusion | 3 sets (1,647 q) | `0.5906` | **`0.5968`** (`+0.0062`) | Positive on all 3 sets (FiQA `0.4718`, SciFact `0.7849`, Android `0.5336`), Pool R@40 `+0.0128` |

---

## Quick Start

### Requirements

- **Node.js** `>= 22.0.0` (or **Bun** `>= 1.0.0`)
- **macOS (Bun only)**: `brew install sqlite` for SQLite extension loading

### Install & Index

```sh
# Install globally
npm install -g qmde
# or
bun install -g qmde

# Or run without installing
npx qmde --help
bunx qmde --help
```

```sh
# 1. Register markdown collections
qmde collection add ~/notes --name notes
qmde collection add ~/work/docs --name docs

# 2. Add tree-scoped context descriptions (returned alongside search results for LLMs)
qmde context add qmd://notes "Personal notes and ideas"
qmde context add qmd://docs "Work documentation"

# 3. Build vector embeddings (auto-downloads local GGUF models on first use)
qmde embed

# 4. Search
qmde search "project timeline"           # Fast Soft-MSM BM25 full-text search
qmde vsearch "how to deploy"             # Vector semantic search
qmde query "quarterly planning process"  # Full hybrid: BM25 + Vector + VH-SFT + Rerank

# 5. Retrieve documents
qmde get "notes/2025-05-10.md"
qmde get "#abc123"                       # By 6-char docid shown in search results
qmde multi-get "journals/2025-05*.md"
```

> **Compatibility & Coexistence with Upstream `qmd`**
> Installing `qmde` will not overwrite an existing `qmd` binary. By default, `qmde` reads and writes the same config (`~/.config/qmd/index.yml`), SQLite index (`~/.cache/qmd/index.sqlite`), model cache (`~/.cache/qmd/models/`), `qmd://` virtual URIs, and `QMD_*` environment variables, so existing `qmd` users get the retrieval upgrades immediately with zero re-indexing. To isolate state, pass `--index <name>` or set `QMD_CONFIG_DIR`.

### Local Development

```sh
git clone https://github.com/bingshuoguo/qmd-enhanced
cd qmd-enhanced
npm install
npm run build
npm link
```

---

## AI Agents, MCP Server & SDK

### Agent-Friendly CLI Output

```sh
qmde search "authentication" --format json -n 10
qmde query "error handling" --all --format files --min-score 0.4
qmde get "docs/api-reference.md" --full
```

### MCP Server

`qmde mcp` exposes a Model Context Protocol server over **stdio** (default) or **HTTP**.

**Tools exposed:**
- `query` — Structured hybrid search (`lex`/`vec`/`hyde` sub-queries, metadata `filter`, `collections`, `intent`, `rerank`)
- `get` — Retrieve a document by path, docid (`#abc123`), or line range (`path:from:count`)
- `multi_get` — Batch retrieve by glob pattern or comma-separated list
- `status` — Index health, collection list, and top metadata keys
- `metadata` — Discover indexed metadata keys, types, and value counts

**Claude Code plugin:**

```sh
claude plugin marketplace add bingshuoguo/qmd-enhanced
claude plugin install qmd-enhanced@qmd-enhanced
```

**Manual MCP config** (`~/.claude/settings.json` or Claude Desktop's `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "qmde": {
      "command": "qmde",
      "args": ["mcp"]
    }
  }
}
```

**HTTP transport & background daemon** (keeps GGUF models warm in VRAM across clients):

```sh
qmde mcp --http                 # Foreground on localhost:8181
qmde mcp --http --port 8080     # Custom port
qmde mcp --http --daemon        # Background daemon (PID in ~/.cache/qmd/mcp.pid)
qmde mcp stop                   # Stop daemon
qmde status                     # Shows active MCP daemon status
```

HTTP endpoints: `POST /mcp` (Streamable HTTP), `POST /query` (alias `/search`), `POST /metadata`, and `GET /health`. Requests carrying non-loopback `Origin` or mismatched `Host` headers are rejected with `403` to prevent DNS rebinding; override via `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` when intentionally exposing off-host (add your own auth layer when binding `--host 0.0.0.0`).

<details>
<summary>MCP Tool Parameter Reference</summary>

| Tool | Key Parameters | Notes |
|---|---|---|
| `query` | `searches` (`{type, query}[]`, required, 1–10), `collections` (`string[]`), `filter` (JSON AST), `intent`, `limit` (10), `minScore` (0), `candidateLimit` (40), `rerank` (`true`) | First search gets `2×` weight. Use plural `collections` (array). |
| `get` | `file` (path, `#docid`, or `path:from:count`), `fromLine`, `maxLines`, `lineNumbers` (`true`) | Fuzzy path suggestions on miss. |
| `multi_get` | `pattern`, `maxBytes` (10240), `maxLines`, `lineNumbers` (`true`) | Glob or comma-separated paths/docids. |
| `metadata` | `collections`, `match` (AST on `key`/`value`), `filter` (AST on docs), `keyLimit` (50), `keyOffset`, `valueLimit` (10), `valueOffset`, `sort` (`count`\|`value`), `minCount` (1) | Same AST format as `query.filter`. |

</details>

### SDK / Library Usage

See [docs/guides/sdk.md](docs/guides/sdk.md) for the complete API, types, and lifecycle reference.

```sh
npm install qmde
```

```typescript
import { createStore } from 'qmde'

const store = await createStore({
  dbPath: './my-index.sqlite',
  config: {
    collections: {
      docs: { path: '/path/to/docs', pattern: '**/*.md' },
    },
  },
})

// Hybrid search (BM25 Soft-MSM + Vector + VH-SFT expansion + Rank Fusion rerank)
const results = await store.search({
  query: 'authentication flow',
  limit: 10,
  collections: ['docs'],
})

// Or target individual backends / structured sub-queries:
// store.searchLex(query, opts)
// store.searchVector(query, opts)
// store.search({ queries: [{ type: 'lex', query: '...' }, { type: 'vec', query: '...' }] })

await store.close()
```

---

## How Retrieval & Models Work

For indexing/embedding flows, Smart/AST chunking weights, and full scoring details, see [docs/guides/architecture.md](docs/guides/architecture.md).

### Hybrid Retrieval Pipeline (`qmde query`)

1. **Soft-MSM BM25 (`searchFTS`)**:
   - Removes high-frequency English stopwords and narrows short-term prefix wildcards.
   - `N = 1` (or all-stopword fallback): strict exact / `AND` matching.
   - `N = 2`: strict `AND` first; falls back to `OR` (`0.45×` score penalty, marked `relaxed`) only on zero hits.
   - `N ≥ 3`: single FTS5 `OR` recall of Top-200 candidates, rescored in TypeScript with Soft-MSM (`m_soft = 2` for `3..5` terms, `3` for `≥ 6`; `0.45×` gate below threshold) weighted by term-length coverage `(0.4 + 0.6 * L_hit / L_total) * |bm25|`, aligned with SQLite `unicode61`, NFD diacritics, and CJK tokenization.
   - Preserves a lightweight Tier-1 `AND LIMIT 2` probe so strong exact-match hits can bypass LLM expansion cleanly.
2. **VH-SFT Query Expansion (`src/query-expansion-vh.ts`)**:
   - Runs under the sealed **Profile D** contract (`temperature=0`, empty system prompt, GBNF grammar requiring 1 `hyde:` line + 1–2 `vec:` lines, natural stop required).
   - Malformed or truncated generations safely fall back to the original query alone with a warning on stderr. Skipped automatically on stores without vector embeddings.
3. **Reciprocal Rank Fusion (RRF)**:
   - Combines original BM25 (`2.0×` weight, automatically downweighted to `1.0×` when `relaxed`), original vector (`2.0×`), and `hyde`/`vec` vector lists (`1.0×` each) with `k = 60` and top-rank bonus (`+0.05` for `#1`, `+0.02` for `#2–3`).
   - Selects the top **40** candidates (`RERANK_CANDIDATE_LIMIT = 40`).
4. **Cross-Encoder Reranking & Rank Fusion**:
   - `Qwen3-Reranker-0.6B` scores each candidate via `node-llama-cpp`'s `createRankingContext()`.
   - Final score fuses ranks monotonically: `1 / (60 + rrf_rank) + 1 / (60 + rerank_rank)`, normalized so ranking `#1` in both lists scores `1.0`.

### Default Local GGUF Models

Models auto-download from Hugging Face on first use and cache in `~/.cache/qmd/models/`:

| Role | Default Model | Size |
|---|---|---|
| **Embed** | `hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf` | ~300 MB |
| **Rerank** | `hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf` | ~640 MB |
| **Generate (Expansion)** | `hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf` | ~1.8 GB |

Override models in `~/.config/qmd/index.yml` (under `models:`) or set `QMD_EMBED_MODEL` for multilingual/CJK corpora (e.g. `hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf`, then re-run `qmde embed -f`). Note that replacing `generate` requires a model trained for the VH `hyde:`/`vec:` contract in [`src/query-expansion-vh.ts`](src/query-expansion-vh.ts).

---

## CLI Reference

### Collections, Contexts & Embeddings

```sh
# Collections
qmde collection add ~/notes --name notes --mask "**/*.md"   # Brace/comma masks supported
qmde collection list
qmde collection show notes                                  # Path, mask, contexts, top metadata keys
qmde collection rename old-name new-name
qmde collection remove notes
qmde collection exclude scratch                             # Skip in unscoped queries (`include` reverses)
qmde collection update-cmd notes "git pull"                 # Pre-update hook before `qmde update`

# Contexts (hierarchical hints attached to qmd:// virtual paths)
qmde context add qmd://notes "Personal notes"
qmde context add / "Global context for all collections"
qmde context list
qmde context rm qmd://notes

# Indexing & Embeddings
qmde update                                                 # Re-index changed files
qmde embed                                                  # 900 tokens/chunk, 15% overlap
qmde embed -f                                               # Force re-embed all chunks
qmde embed --chunk-strategy auto                            # AST-aware chunking for TS/JS/Py/Go/Rs
```

### Search Modes & Options

| Command | Alias | Behavior |
|---|---|---|
| `qmde search <q>` | — | Soft-MSM BM25 full-text search only |
| `qmde vsearch <q>` | `vector-search` | Vector semantic search only |
| `qmde query <q>` | `deep-search` | Full hybrid: Soft-MSM BM25 + Vector + VH-SFT + Rerank |

Common flags:
- `-n <num>` — Result limit (default `5`, or `20` for `json`/`files`)
- `-c, --collection <name>` — Filter by collection (repeatable for OR)
- `--all`, `--min-score <num>` — Return all matches above threshold
- `--format <kind>` — `cli` (default) | `json` | `csv` | `md` | `xml` | `files`
- `--filter <json>` — Typed frontmatter metadata filter (see below)
- `--intent "<text>"` — Disambiguation hint for reranking/retrieval
- `--no-rerank`, `-C, --candidate-limit <n>` — Skip reranker or override Top-40 pool
- `--explain` — Show per-result RRF + rank-fusion score breakdown
- `--full`, `--full-path`, `--line-numbers`, `--index <name>`

### Metadata Filtering & Discovery

Documents can declare typed metadata under `qmd.metadata` in YAML frontmatter (strings, numbers, booleans, and flat homogeneous arrays):

```markdown
---
qmd:
  metadata:
    topics: [typescript, search]
    status: published
    priority: 3
    reviewed: true
---
```

Discover indexed keys/values first, then pass the same JSON AST to `--filter` on `search`, `vsearch`, or `query`:

```sh
# Discover metadata keys and value distributions
qmde collection metadata notes
qmde collection metadata notes --match '{"field":"key","operator":"eq","value":"topics"}'
qmde collection metadata notes \
  --match '{"field":"key","operator":"eq","value":"topics"}' \
  --filter '{"field":"status","operator":"eq","value":"published"}'

# Search with composed metadata filters
qmde query "dependency injection" -c notes --filter '{
  "operator": "and",
  "operands": [
    { "field": "status", "operator": "eq", "value": "published" },
    { "field": "topics", "operator": "all", "value": ["typescript"] },
    { "field": "priority", "operator": "gte", "value": 3 }
  ]
}'
```

Supported AST operators: `and`, `or`, `not`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `nin`, `all`, `contains`, `prefix`, `suffix`, `type`, `exists` (plus `"caseInsensitive": true` on string conditions). Filters are applied strictly before RRF fusion and reranking. See [docs/guides/metadata.md](docs/guides/metadata.md) for full typing semantics, discovery pagination, and SDK/MCP examples.

### Document Retrieval & Maintenance

```sh
qmde get "notes/plan.md"                  # Full file (line-numbered by default)
qmde get "#abc123:120:40"                 # 40 lines starting at line 120
qmde get "notes/plan.md" --no-line-numbers
qmde multi-get "journals/2025-*.md" -l 80 --max-bytes 20480

qmde status                               # Index health, collections, metadata coverage
qmde doctor                               # Check runtime, sqlite-vec, fingerprints, GPU probe
qmde init                                 # Create a project-local index in current directory
qmde cleanup                              # Vacuum caches/orphans and repack vector partitions
```

### Benchmarking (Canonical Qrels v2)

`qmde bench` supports both legacy JSON fixtures (`v1`) and canonical qrels suites (`v2`, macro `nDCG@10`, `MRR@10`, `Recall@1..30`) with frozen indexes and reproducible expansion artifacts:

```sh
# Index a canonical benchmark corpus (from a git checkout)
qmde collection add "$(pwd)/finetune/benchmarks/qmd-expansion-scifact-v1/corpus" \
  --name qmd-expansion-scifact-v1
qmde embed -c qmd-expansion-scifact-v1

# Verify index fingerprint & run raw baseline
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --check-index
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --run raw

# Generate resumable frozen expansions & evaluate a named run
npm run bench:expand -- \
  --benchmark finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf

qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf
```

Training, distillation, and experiment provenance live in [`finetune/README.md`](finetune/README.md) and [`finetune/SFT-EXPERIMENT-ARCHIVE.md`](finetune/SFT-EXPERIMENT-ARCHIVE.md). For legacy v1 fixtures and full v2 failure/validation semantics, see [docs/guides/benchmarking.md](docs/guides/benchmarking.md).

---

## Configuration, Storage & Environment Variables

See [docs/guides/configuration.md](docs/guides/configuration.md) for the full `index.yml` schema, checked-in `.qmd` trust model, embedding memory controls, terminal OSC 8 editor links, `--explain` output, and MCP HTTP security details.

### `index.yml` (`~/.config/qmd/index.yml`)

```yaml
global_context: "Personal knowledge base"
editor_uri: "vscode://file/{path}:{line}"   # Optional terminal hyperlink template

models:                                      # Optional per-role GGUF overrides
  embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
  rerank: "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf"
  generate: "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf"

collections:
  notes:
    path: /Users/you/notes
    pattern: "**/*.md"
    context:
      "/": "Personal notes and ideas"
```

### SQLite Storage (`~/.cache/qmd/index.sqlite`)

Stores `collections`, `path_contexts`, `documents`, `documents_fts` (FTS5), `content_vectors`, partitioned `sqlite-vec` tables (`vector_collection_ids`, `vector_rows`, `vectors_by_collection`), and `llm_cache`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` | `~/.config` / `~/.cache` | Base directories for `index.yml` and `index.sqlite` |
| `QMD_CONFIG_DIR` | unset | Override config directory outright (takes precedence over `XDG_CONFIG_HOME`) |
| `QMD_EMBED_MODEL` | EmbeddingGemma-300M | Override embedding GGUF URI |
| `QMD_LLAMA_GPU` | `auto` | Force llama.cpp GPU backend (`metal`, `vulkan`, `cuda`) or `false` |
| `QMD_FORCE_CPU` | unset | Set `1`/`true` to force CPU before GPU probing (same as `--no-gpu`) |
| `QMD_EMBED_PARALLELISM` | auto | Context parallelism (`1`–`8`) for embedding/reranking |
| `QMD_EDITOR_URI` | unset | Override clickable terminal editor URI template |
| `QMD_HOST` / `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` | `localhost` / loopback | HTTP MCP bind address and Origin/Host allowlists |

---

### Full Guides

- [SDK & Library Reference](docs/guides/sdk.md) — Complete `createStore()` modes, search/retrieval/collection/context/metadata methods, TypeScript types, and utilities.
- [Metadata Filtering & Discovery](docs/guides/metadata.md) — Typed frontmatter schema, AST semantics, discovery pagination, and mixed-type handling.
- [Configuration, Trust & Output](docs/guides/configuration.md) — Full `index.yml` reference, update hooks, local `.qmd` trust model, batch memory tuning, OSC 8 editor links, `--explain`, and MCP HTTP security.
- [Architecture & Retrieval Internals](docs/guides/architecture.md) — Smart/AST chunking, Soft-MSM BM25 math, VH-SFT Profile D contract, RRF + Rank Fusion, and SQLite schema.
- [Benchmarking Guide](docs/guides/benchmarking.md) — Legacy v1 fixtures and Canonical Qrels v2 reproducible evaluation workflow.

---

## Upstream Attribution & License

QMD Enhanced is an independent fork evolved from [tobi/qmd](https://github.com/tobi/qmd) by Tobi Lütke. Please report issues and pull requests specific to this distribution at [bingshuoguo/qmd-enhanced](https://github.com/bingshuoguo/qmd-enhanced/issues).

Released under the [MIT License](LICENSE).
