# Metadata Filtering & Discovery

Documents can opt into typed metadata through a namespaced YAML frontmatter block. Documents without `qmd.metadata` behave identically to plain markdown, and frontmatter remains ordinary searchable text (no chunking, embedding, or line-number changes).

## Frontmatter Schema

```markdown
---
qmd:
  metadata:
    topics:
      - typescript
      - programming
    status: published
    priority: 3
    reviewed: true
---

# Document body starts here
```

Supported value types are **strings**, **numbers**, **booleans**, and **flat homogeneous arrays** of one of those types. Nested objects, `null`, empty arrays, and mixed-type arrays are rejected (the document still indexes; it is excluded from filtered searches until corrected). All keys (`tags`, `topics`, `labels`, etc.) are user-defined data with no special built-in semantics.

---

## Metadata Filtering

Every search surface (CLI, SDK, MCP, HTTP) accepts the same recursive JSON AST discriminated by `operator`. Each leaf condition specifies `field` (metadata key), `operator`, and `value`:

```sh
# Single condition
qmde search "authentication" \
  --filter '{"field":"status","operator":"eq","value":"published"}'

# Composed conditions — works with search, vsearch, and query
qmde query "dependency injection" --filter '{
  "operator": "and",
  "operands": [
    { "field": "topics", "operator": "all", "value": ["typescript", "programming"] },
    { "field": "status", "operator": "nin", "value": ["draft", "archived"] },
    { "operator": "or", "operands": [
      { "field": "priority", "operator": "gte", "value": 3 },
      { "field": "reviewed", "operator": "eq", "value": true }
    ] },
    { "field": "topics", "operator": "prefix", "value": "sql", "caseInsensitive": true },
    { "operator": "not", "operand": { "field": "audience", "operator": "eq", "value": "internal" } }
  ]
}'
```

### Filter AST Operators

| Node | Shape |
|---|---|
| Logical group | `{ "operator": "and" \| "or", "operands": [...] }` |
| Negation | `{ "operator": "not", "operand": {...} }` |
| Comparison | `{ "field", "operator": "eq" \| "ne" \| "gt" \| "gte" \| "lt" \| "lte", "value" }` |
| Membership | `{ "field", "operator": "in" \| "nin" \| "all", "value": [...] }` |
| Text | `{ "field", "operator": "contains" \| "prefix" \| "suffix", "value": "..." }` |
| Type | `{ "field", "operator": "type", "value": "string" \| "number" \| "boolean" }` |
| Presence | `{ "field", "operator": "exists", "value": true \| false }` |

Any condition whose `value` is a string or string array may also set `"caseInsensitive": true`.

### Semantics

- **Strict typing**: No string/number/boolean coercion. A type mismatch never matches (including for `ne` and `nin`). Text operators match string values only. Use `type` to target one side of a key whose documents disagree on type.
- **Array-valued fields act as sets**: A condition matches when any element satisfies it. `all` requires every filter value to be present. `ne` and `nin` require that no element equals the operand (with at least one element of the operand's type present).
- **Missing keys**: Missing keys do **not** match `ne`/`nin`; combine with `{ "field": "...", "operator": "exists", "value": false }` inside an `or` group to include them.
- **Case sensitivity**: Matching is case-sensitive unless `caseInsensitive: true` is set, which folds ASCII letters on both sides (non-ASCII letters compare exactly).
- **No implicit AND**: Multiple conditions must be wrapped in an explicit `and` group (no `$`-prefixed shorthand).

### Guarantees & Limits

- Every returned result satisfies the filter **before** RRF fusion and reranking.
- Highly selective filters can return fewer than `limit` results. Lexical search filters a bounded over-fetch window; vector search scans the filter-eligible set **exactly** when it holds at most **20,000 chunk vectors**, and above that over-fetches and post-filters.
- Filtered search only considers documents whose metadata has been extracted (run `qmde update` after adding metadata or upgrading; `qmde status` reports pending counts).
- `--format json`, SDK results, MCP structured output, and HTTP endpoints include each document's indexed metadata.

---

## Metadata Discovery

Discovery reports the metadata keys, types, and document counts currently in the index so filters can be constructed from real data instead of guesses. It reads the exact same tables as filtering with no re-indexing.

Conceptually: **show metadata matching `--match` for documents filtered by `--filter`**.
- `--filter` narrows **documents** (same AST as search) and sets the denominator for coverage counts.
- `--match` narrows **the metadata entries reported** using the same AST, where `field` is `"key"` or `"value"`. Every operator applies except `exists` and `all` (which have no meaning for a single entry).

### Common `--match` Patterns

| `--match` | Question answered |
|---|---|
| *(omitted)* | Which keys exist, with a window of values each |
| `{"field":"key","operator":"eq","value":"topics"}` | Everything about one key |
| `{"field":"key","operator":"prefix","value":"mem-"}` | A family of keys |
| `{"field":"key","operator":"in","value":["tags","topics","labels"]}` | Which of these key names exist |
| `{"field":"value","operator":"eq","value":"docs-team"}` | Which keys hold this value |
| `{"field":"value","operator":"prefix","value":"2025-"}` | Which keys hold values with this prefix |
| `{"field":"value","operator":"type","value":"boolean"}` | Which keys hold booleans |
| `and` of `key eq priority` + `value gte 3` | Numeric values of a key above a threshold |
| `and` of `key eq priority` + `value type number` | Numeric side of a mixed-type key |

### CLI Examples & Output

```sh
# Overview of keys in a collection (`qmde collection show notes` previews top five)
qmde collection metadata notes

# Drill down into one key
qmde collection metadata notes --match '{"field":"key","operator":"eq","value":"topics"}'

# Reverse lookup: which keys hold a value
qmde collection metadata notes --match '{"field":"value","operator":"eq","value":"docs-team"}'

# Preview remaining vocabulary after applying a document filter
qmde collection metadata notes \
  --match '{"field":"key","operator":"eq","value":"topics"}' \
  --filter '{"field":"status","operator":"eq","value":"published"}' \
  --value-limit 5
```

Example output with `--filter`:

```text
filter: 312 of 480 documents

topics  string[]  260 of 312 documents  811 distinct
  typescript    104
  sqlite         70
  search         58
  architecture   40
  mcp            31
806 more values, use --value-limit <n>, --value-offset <n>, or --all-values
```

### Pagination & Filtering Flags

```sh
--key-limit <n>      # Keys reported, in coverage order (default 50)
--key-offset <n>     # Keys skipped before the window
--all-keys           # Remove the key window
--value-limit <n>    # Values reported per key and type (default 10)
--value-offset <n>   # Values skipped per key and type, in --sort order
--all-values         # Remove the value window
--sort count|value   # Order values by document count (default) or value
--min-count <n>      # Hide values held by fewer than N documents
```

Omitting the collection name queries all default-included collections.

### Reading Output & Handling Type Conflicts

- **Counts are documents, not occurrences**: A document with `topics: [a, b]` contributes `1` to each.
- **Ambiguous strings print as JSON strings** (`"42"`, `""`, `"a, b"`) so they can be pasted directly into a filter.
- **Numbers report `min`, `median`, and `max`** alongside enumerated counts when they fit.
- **Type conflicts are reported, not coerced**: If one document has `priority: 3` and another has `priority: high`, discovery splits the key by type:

```text
priority  number | string  1,427 of 2,100 documents
  number    223 docs  min 1  median 3  max 5               notes, work
  string  1,204 docs  high (700), medium (380), low (124)  work
```

Use a `type` predicate to inspect or query one side cleanly:

```sh
qmde collection metadata --match '{
  "operator": "and",
  "operands": [
    { "field": "key", "operator": "eq", "value": "priority" },
    { "field": "value", "operator": "type", "value": "number" }
  ]
}'
qmde query "release checklist" --filter '{"field":"priority","operator":"type","value":"number"}'
```

### SDK, MCP & HTTP Discovery

Structured discovery uses the same options (`collection`/`collections`, `match`, `filter`, `keyLimit`, `keyOffset`, `valueLimit`, `valueOffset`, `sort`, `minCount`) across:
- **SDK**: `store.listMetadata(options)` — typed via `MetadataFilter` and `MetadataMatch`; throws `MetadataOptionError` on invalid options and `MetadataBindingBudgetError` if combined predicates exceed SQLite's parameter limit.
- **MCP**: `metadata` tool (returns CLI text + `structuredContent`); `status` tool also previews top keys per collection.
- **HTTP**: `POST /metadata` (returns `400` on invalid `match`, `filter`, or options).
