# Configuration, Trust Model & Output Formats

## Configuring `index.yml`

All `qmde collection` and `qmde context` commands read and write a single YAML file that you can also edit directly. A fully commented starter template ships as [`example-index.yml`](../../example-index.yml).

**Locations:**
- **Global default**: `~/.config/qmd/index.yml` (honors `XDG_CONFIG_HOME` → `$XDG_CONFIG_HOME/qmd/index.yml`, and `QMD_CONFIG_DIR` takes precedence over both).
- **Named index**: `qmde --index work ...` uses `{config_dir}/work.yml` and `{cache_dir}/work.sqlite`.
- **Project-local index**: `qmde init` creates `.qmd/index.yml` (`.qmd/index.yaml` also supported) paired with a local `.qmd/index.sqlite`.

```yaml
# ~/.config/qmd/index.yml

# Context applied to every collection (system-message style). Optional.
global_context: "Knowledge base for my projects"

# Terminal hyperlink template for clickable search results. Optional.
# Overridden by QMD_EDITOR_URI.
editor_uri: "vscode://file/{path}:{line}:{col}"

# Optional per-role GGUF overrides. Omit to use built-in defaults.
models:
  embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
  rerank: "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf"
  generate: "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf"

collections:
  notes:
    path: /Users/me/notes        # absolute directory to index (required)
    pattern: "**/*.md"           # glob mask (default: **/*.md; comma/brace unions supported)
    ignore:                      # YAML-only glob exclusions (additive with built-in ignores)
      - "Archive/**"
      - "**/drafts/**"
    update: "git pull --rebase"  # bash command run before `qmde update`
    includeByDefault: true       # include in unscoped queries (default: true)
    context:                     # path prefix -> description; longest match wins
      "/": "Personal notes and ideas"
      "/work": "Work-related notes"
```

### Schema Reference

| Key | Scope | Purpose |
|---|---|---|
| `global_context` | top-level | Context prepended for every collection (`qmde context add /`). |
| `editor_uri` (alias `editor_uri_template`) | top-level | Clickable terminal hyperlink template (`QMD_EDITOR_URI` overrides). |
| `models.embed` / `.rerank` / `.generate` | top-level | Hugging Face GGUF URIs (`hf:<user>/<repo>/<file>`) or local GGUF paths overriding defaults. |
| `collections.<name>.path` | per-collection | Absolute directory to index. |
| `collections.<name>.pattern` | per-collection | Glob mask (`qmde collection add --mask`). Comma-separated lists and brace groups (`{a,b}`) form a union. |
| `collections.<name>.ignore` | per-collection | **YAML-only** glob exclusions. Additive with built-in exclusions (`node_modules`, `.git`, `.cache`, `vendor`, `dist`, `build`). |
| `collections.<name>.update` | per-collection | Bash command executed before `qmde update` re-indexes this collection (`qmde collection update-cmd`). |
| `collections.<name>.includeByDefault` | per-collection | Whether unscoped queries include this collection (`qmde collection include`/`exclude`). |
| `collections.<name>.context` | per-collection | Path-prefix → description map; most specific (longest) prefix wins. |

> Editing `index.yml` does not trigger re-indexing automatically. Run `qmde update` after changing `path`, `pattern`, or `ignore`, and `qmde embed -f` after changing `models.embed`.

---

## Automatic Update Commands & Local Config Trust

A collection's `update` field runs via `bash -c` inside the collection's own `path` **before** `qmde update` scans files:

```sh
qmde collection update-cmd wiki 'git pull --ff-only'   # set hook
qmde collection update-cmd wiki                         # clear hook
```

If an update hook exits non-zero, `qmde update` prints the error and **aborts the entire run** so downstream collections are not re-indexed in a half-synced state.

### Checked-In `.qmd/index.yml` Trust Gate

Because a project-local `.qmd/index.yml` can travel inside a `git clone`, three fields that can reach outside the project are **never executed unattended**:

1. `update` shell commands
2. `collections.*.path` pointing **outside** the project root
3. Custom `models.embed` / `models.rerank` / `models.generate` URIs differing from the built-in defaults

In-project paths (e.g. `./docs`) still index normally. In an interactive terminal, `qmde` lists the gated fields and prompts for approval, recording the exact approved set in `~/.config/qmd/trusted.json`. In non-interactive environments (agents, CI, MCP), gated fields are **skipped** while in-project indexing continues. Editing any gated field re-triggers approval.

```sh
qmde trust          # review and approve gated fields for the current project
qmde trust list     # list all approved project configs
qmde trust revoke   # revoke approval for the current project
```

Set `QMD_TRUST_LOCAL_CONFIG=1` (or `QMD_TRUST_UPDATE_HOOKS=1`) in trusted CI environments to allow gated fields unattended. Your personal `~/.config/qmd/*.yml` is never gated.

---

## Embedding Memory & Batch Control

For large corpora or memory-constrained machines:

```sh
qmde embed --max-docs-per-batch 50   # cap documents per embedding batch
qmde embed --max-batch-mb 64         # cap batch payload size in MB
```

You can also cap concurrent embedding/reranking contexts via `QMD_EMBED_PARALLELISM` (`1`–`8`; defaults to `1` on Windows CUDA for stability).

---

## Output Formats, Editor Links & `--explain`

### Terminal Output & Clickable Editor Links (OSC 8)

Default output is colorized CLI format (honors `NO_COLOR`). When stdout is a TTY, result paths emit clickable OSC 8 terminal hyperlinks; when piped or redirected, plain paths are emitted with no escape codes.

```sh
# VS Code (default)
export QMD_EDITOR_URI="vscode://file/{path}:{line}:{col}"

# Cursor
export QMD_EDITOR_URI="cursor://file/{path}:{line}:{col}"

# Zed
export QMD_EDITOR_URI="zed://file/{path}:{line}:{col}"

# Sublime Text
export QMD_EDITOR_URI="subl://open?url=file://{path}&line={line}"
```

Placeholders: `{path}` (URI-encoded absolute path), `{line}` (1-based line), `{col}` / `{column}` (1-based column).

### Structured Formats

Use `--format <kind>` (`cli`, `json`, `csv`, `md`, `xml`, `files`; legacy flags `--json`, `--csv`, `--md`, `--xml`, `--files` remain supported):

```sh
qmde query -n 10 --min-score 0.3 "API design patterns"
qmde search --format md --full "error handling"
qmde query --format json --explain "quarterly reports"
```

### Inspecting Scores with `--explain`

`--explain` attaches backend scores, RRF ranks/weights, top-rank bonus, and per-subquery contributions to each result (JSON and CLI):

```json
{
  "docid": "#6c90f0",
  "score": 0.89,
  "file": "qmd://docs/README.md",
  "explain": {
    "ftsScores": [0.892],
    "vectorScores": [0.540, 0.484],
    "rrf": {
      "rank": 1,
      "weight": 2,
      "baseScore": 0.123,
      "topRankBonus": 0.05,
      "totalScore": 0.173,
      "contributions": [
        {
          "source": "fts",
          "queryType": "original",
          "query": "reranking",
          "rank": 1,
          "weight": 2,
          "backendScore": 0.892,
          "rrfContribution": 0.0328
        }
      ]
    }
  }
}
```

---

## MCP HTTP Security (Origin & Host Validation)

When running `qmde mcp --http`, every request is screened before routing:
- Requests carrying a non-loopback `Origin` header are rejected with `403`.
- Requests carrying a `Host` header that does not match the bind address are rejected with `403`.
- Requests without an `Origin` header (curl, native MCP clients, editors) pass normally.

This protects against browser-based DNS rebinding reading your local index.

| Variable | Effect |
|---|---|
| `QMD_HOST` | Bind host for `qmde mcp --http` (default `localhost`). |
| `QMD_ALLOWED_ORIGINS` | Comma-separated extra origins to accept (e.g. `https://notes.internal`), or `*` to disable origin checks. |
| `QMD_ALLOWED_HOSTS` | Comma-separated extra `Host` headers to accept. |

Binding `--host 0.0.0.0` skips the automatic host check and prints a warning at startup. Endpoints are unauthenticated — place your own authentication proxy in front of any off-host server.

---

## Environment Variables Summary

| Variable | Default | Description |
|---|---|---|
| `XDG_CONFIG_HOME` | `~/.config` | Base directory for `qmd/index.yml` |
| `XDG_CACHE_HOME` | `~/.cache` | Base directory for `qmd/index.sqlite` and `qmd/models/` |
| `QMD_CONFIG_DIR` | unset | Override config directory outright (beats `XDG_CONFIG_HOME`) |
| `QMD_EMBED_MODEL` | EmbeddingGemma-300M | Override default embedding GGUF URI |
| `QMD_LLAMA_GPU` | `auto` | Force llama.cpp GPU backend (`metal`, `vulkan`, `cuda`) or `false` |
| `QMD_FORCE_CPU` | unset | `1`/`true` forces CPU before GPU probing (same as `--no-gpu`) |
| `QMD_EMBED_PARALLELISM` | auto | Embedding/reranking context concurrency (`1`–`8`) |
| `QMD_EDITOR_URI` | VS Code template | Terminal OSC 8 clickable hyperlink template |
| `QMD_TRUST_LOCAL_CONFIG` | unset | `1` allows gated fields in project-local `.qmd/index.yml` unattended |
| `QMD_HOST` | `localhost` | Bind address for HTTP MCP server |
| `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` | loopback | Allowlists for HTTP MCP Origin/Host validation |
| `QMD_METAL_KEEP_RESIDENCY` | unset | `1` opts back into Metal residency sets on macOS |
