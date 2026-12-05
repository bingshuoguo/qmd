# Head-to-Head Benchmark Results: Upstream `tobi/qmd` vs `qmde`

This document reports a controlled, side-by-side evaluation comparing **upstream `tobi/qmd` default retrieval** against **QMD Enhanced (`qmde`) `main`** across **5 public retrieval benchmarks (2,253 queries)** and **all 3 user-facing CLI search modes** (`search`, `query --no-rerank`, and `query`).

---

## 1. Evaluation Setup & Fairness Controls

Both systems ran on the **exact same read-only SQLite index** (`256,673` indexed documents across 11 collections, opened `{ readonly: true }`, zero writes) with identical retrieval limits and neural models:

| Parameter | Upstream `tobi/qmd` (`v2.8.3` / `v2.9.0`) | QMD Enhanced (`qmde` `main`) |
|---|---|---|
| **BM25 (`searchFTS`)** | Upstream `buildFTS5Query` (strict all-term `AND`, no stopword removal, 1+ char `*` prefix) | Stopword removal + narrowed prefix wildcards + **Soft-MSM** multi-term reranking (`N=1` exact, `N=2` AND→OR fallback, `N≥3` OR Top-200 + length coverage) |
| **Query Expansion** | Official `tobil/qmd-query-expansion-1.7B` (`offprod`, Q4_K_M default, emits `lex`/`vec`/`hyde`) | Fine-tuned **v2-VH SFT** `BiteCloud/qmd-query-expansion-vh-1.7B-gguf` (Q8_0, Profile D: empty system prompt, greedy, `hyde` + `vec` only) |
| **RRF Weights** | Original FTS `2.0×`, original Vec `2.0×`, expansions `1.0×` | Adaptive `w1`: relaxed FTS downweighted `2.0× → 1.0×`; original Vec `2.0×`; `hyde`/`vec` `1.0×` |
| **Reranker Fusion** | Position-aware score blend (`0.75 / 0.60 / 0.40` × `1/rrf_rank` + `(1-w)` × `rerank_score`) | **Rank Fusion**: `(1/(60+rrf_rank) + 1/(60+rerank_rank)) / (2/61)` |
| **Shared Embedding** | `hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf` | Identical (same query embeddings shared on original query) |
| **Shared Reranker** | `hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf` (`node-llama-cpp 3.20.0`) | Identical *(fixed reranker without historical double-sigmoid bug — upstream is not penalized by its older bug)* |
| **Limits** | `per_list_limit = 30`, `candidate_limit = 40`, `result_limit = 30` | Identical |
| **Statistical Test** | Dataset-stratified paired bootstrap (`20,000` resamples, `seed = 42`), equal-weight Macro averages | — |

### Datasets (5 Benchmarks, 2,253 Evaluated Queries)

| Dataset | Split | Queries | Corpus Docs | Domain |
|---|---|---:|---:|---|
| **FiQA** (`qmd-eval-v1-fiqa-test`) | Main | 648 | 57,638 | Personal finance & investing Q&A |
| **SciFact** (`qmd-expansion-scifact-v1`) | Main | 300 | 5,183 | Scientific claim verification over paper abstracts |
| **CQADup-Android** (`qmd-eval-v1-cqadup-android`) | Main | 699 | 22,998 | StackExchange Android technical Q&A |
| **CQADup-Webmasters** (`qmd-eval-v1-cqadup-webmasters`) | Out-of-Domain (OOD) | 506 | 17,405 | StackExchange Webmasters Q&A (unseen in SFT) |
| **FreshStack** (`qmd-nf-freshstack-v1-freshstack-test`) | Out-of-Domain (OOD) | 100* | 3,804 | Long, multi-paragraph developer & code troubleshooting queries (unseen in SFT) |

*\* One FreshStack query (`000549`, a 72 KB PHP stack/object dump) exceeded the reranker's context size on both arms and is excluded from both arms (`100 / 101` evaluated).*

---

## 2. Macro Summary Across Splits (All-5, Main-3, OOD-2)

Every reported delta (`*`) is statistically significant (`95%` bootstrap CI strictly above `0`, or strictly below `0` for zero-hit rate).

### 2.1 All-5 Macro (2,253 Queries)

| CLI Mode | Metric | Upstream `tobi/qmd` | `qmde` | Δ | 95% Bootstrap CI | Verdict |
|---|---|---:|---:|---:|---|---|
| **`search`** (Pure BM25) | `nDCG@10` | `0.0974` | **`0.3673`** | **`+0.2699`** | `[+0.2532, +0.2871]` | **SIG** |
| | `Recall@10` | `0.1009` | **`0.4249`** | **`+0.3240`** | `[+0.3053, +0.3430]` | **SIG** |
| | `Recall@30` | `0.1029` | **`0.5256`** | **`+0.4226`** | `[+0.4030, +0.4426]` | **SIG** |
| | `MRR@10` | `0.1064` | **`0.4018`** | **`+0.2954`** | `[+0.2741, +0.3171]` | **SIG** |
| | Zero-Hit Rate | `73.4%` | **`0.03%`** | **`-73.3pp`** | `[-74.8pp, -71.9pp]` | **SIG** |
| **`query --no-rerank`** (Hybrid RRF) | `nDCG@10` | `0.4268` | **`0.4696`** | **`+0.0428`** | `[+0.0326, +0.0530]` | **SIG** |
| | `Recall@10` | `0.5236` | **`0.5656`** | **`+0.0420`** | `[+0.0292, +0.0548]` | **SIG** |
| | `Recall@30` | `0.6552` | **`0.6939`** | **`+0.0387`** | `[+0.0274, +0.0504]` | **SIG** |
| | `MRR@10` | `0.4466` | **`0.4948`** | **`+0.0482`** | `[+0.0320, +0.0641]` | **SIG** |
| **`query`** (Full Hybrid + Rerank) | `nDCG@10` | `0.4343` | **`0.5051`** | **`+0.0709`** | `[+0.0597, +0.0820]` | **SIG** |
| | `Recall@10` | `0.5344` | **`0.5995`** | **`+0.0650`** | `[+0.0513, +0.0789]` | **SIG** |
| | `Recall@30` | `0.6677` | **`0.7103`** | **`+0.0426`** | `[+0.0309, +0.0546]` | **SIG** |
| | `Pool Recall@40` | `0.6814` | **`0.7281`** | **`+0.0467`** | `[+0.0352, +0.0586]` | **SIG** |
| | `MRR@10` | `0.4563` | **`0.5295`** | **`+0.0732`** | `[+0.0570, +0.0896]` | **SIG** |

### 2.2 Main-3 vs Out-of-Domain (OOD-2) Macro Comparison

| Split | CLI Mode | `nDCG@10` (Up → `qmde` / Δ) | `R@10` (Up → `qmde` / Δ) | `R@30` (Up → `qmde` / Δ) | `MRR@10` (Up → `qmde`) |
|---|---|---:|---:|---:|---:|
| **Main-3** (1,647 q) | `search` | `0.0975 → 0.4214` (**`+0.3238*`**) | `0.0986 → 0.4991` (**`+0.4005*`**) | `0.1011 → 0.5806` (**`+0.4795*`**) | `0.1105 → 0.4316` |
| | `query --no-rerank` | `0.5217 → 0.5657` (**`+0.0439*`**) | `0.6399 → 0.6836` (**`+0.0437*`**) | `0.7659 → 0.7884` (**`+0.0225*`**) | `0.5310 → 0.5766` |
| | `query` (Full) | `0.5212 → 0.5968` (**`+0.0756*`**) | `0.6468 → 0.7135` (**`+0.0667*`**) | `0.7780 → 0.8008` (**`+0.0228*`**) | `0.5315 → 0.6068` |
| **OOD-2** (606 q) | `search` | `0.0972 → 0.2862` (**`+0.1890*`**) | `0.1044 → 0.3137` (**`+0.2093*`**) | `0.1058 → 0.4431` (**`+0.3373*`**) | `0.1004 → 0.3572` |
| | `query --no-rerank` | `0.2844 → 0.3255` (**`+0.0412*`**) | `0.3491 → 0.3885` (**`+0.0394*`**) | `0.4891 → 0.5522` (**`+0.0631*`**) | `0.3200 → 0.3721` |
| | `query` (Full) | `0.3039 → 0.3677` (**`+0.0638*`**) | `0.3660 → 0.4285` (**`+0.0625*`**) | `0.5023 → 0.5746` (**`+0.0723*`**) | `0.3433 → 0.4135` |

---

## 3. Per-Dataset Full Metric Breakdown

### 3.1 Full Online Hybrid + Rerank (`query`)

| Dataset (n) | Split | `nDCG@10` (Up → `qmde` / Δ) | `R@10` (Up → `qmde` / Δ) | `R@30` (Up → `qmde` / Δ) | `Pool R@40` (Up → `qmde` / Δ) | `MRR@10` (Up → `qmde` / Δ) |
|---|---|---:|---:|---:|---:|---:|
| **FiQA** (648) | Main | `0.3874 → 0.4718` (**`+0.0844`**) | `0.4945 → 0.5587` (`+0.0643`) | `0.6385 → 0.6675` (`+0.0289`) | `0.6441 → 0.6819` (`+0.0378`) | `0.4516 → 0.5429` (`+0.0913`) |
| **SciFact** (300) | Main | `0.7234 → 0.7849` (**`+0.0615`**) | `0.8854 → 0.9172` (`+0.0318`) | `0.9456 → 0.9589` (`+0.0133`) | `0.9489 → 0.9656` (`+0.0167`) | `0.6802 → 0.7490` (`+0.0688`) |
| **CQADup-Android** (699) | Main | `0.4527 → 0.5336` (**`+0.0808`**) | `0.5604 → 0.6645` (`+0.1041`) | `0.7499 → 0.7760` (`+0.0261`) | `0.7677 → 0.7962` (`+0.0286`) | `0.4628 → 0.5286` (`+0.0658`) |
| **CQADup-Webmasters** (506) | OOD | `0.3909 → 0.4478` (**`+0.0568`**) | `0.4908 → 0.5660` (`+0.0752`) | `0.6691 → 0.7038` (`+0.0347`) | `0.6953 → 0.7197` (`+0.0245`) | `0.3907 → 0.4328` (`+0.0421`) |
| **FreshStack** (100) | OOD | `0.2169 → 0.2877` (**`+0.0708`**) | `0.2411 → 0.2909` (`+0.0497`) | `0.3355 → 0.4453` (`+0.1098`) | `0.3509 → 0.4771` (`+0.1262`) | `0.2960 → 0.3942` (`+0.0982`) |
| **All-5 Macro** (2,253) | **All** | **`0.4343 → 0.5051` (`+0.0709*`)** | **`0.5344 → 0.5995` (`+0.0650*`)** | **`0.6677 → 0.7103` (`+0.0426*`)** | **`0.6814 → 0.7281` (`+0.0467*`)** | **`0.4563 → 0.5295` (`+0.0732*`)** |

### 3.2 Hybrid RRF without Reranker (`query --no-rerank`)

| Dataset (n) | Split | `nDCG@10` (Up → `qmde` / Δ) | `R@10` (Up → `qmde` / Δ) | `R@30` (Up → `qmde` / Δ) | `MRR@10` (Up → `qmde` / Δ) |
|---|---|---:|---:|---:|---:|
| **FiQA** (648) | Main | `0.3799 → 0.4252` (**`+0.0453`**) | `0.4682 → 0.5155` (`+0.0473`) | `0.6084 → 0.6560` (`+0.0475`) | `0.4468 → 0.4971` (`+0.0503`) |
| **SciFact** (300) | Main | `0.7018 → 0.7725` (**`+0.0707`**) | `0.8399 → 0.9091` (`+0.0691`) | `0.9422 → 0.9556` (`+0.0133`) | `0.6647 → 0.7364` (`+0.0716`) |
| **CQADup-Android** (699) | Main | `0.4835 → 0.4994` (**`+0.0159`**) | `0.6117 → 0.6263` (`+0.0147`) | `0.7469 → 0.7537` (`+0.0067`) | `0.4815 → 0.4963` (`+0.0148`) |
| **CQADup-Webmasters** (506) | OOD | `0.4182 → 0.4184` (`+0.0002`) | `0.5328 → 0.5427` (`+0.0099`) | `0.6618 → 0.6949` (`+0.0331`) | `0.4098 → 0.4011` (`-0.0087`) |
| **FreshStack** (100) | OOD | `0.1506 → 0.2327` (**`+0.0821`**) | `0.1655 → 0.2343` (`+0.0689`) | `0.3164 → 0.4094` (`+0.0930`) | `0.2302 → 0.3430` (`+0.1128`) |
| **All-5 Macro** (2,253) | **All** | **`0.4268 → 0.4696` (`+0.0428*`)** | **`0.5236 → 0.5656` (`+0.0420*`)** | **`0.6552 → 0.6939` (`+0.0387*`)** | **`0.4466 → 0.4948` (`+0.0482*`)** |

### 3.3 Pure BM25 Full-Text Search (`search`)

| Dataset (n) | Split | `nDCG@10` (Up → `qmde` / Δ) | `R@10` (Up → `qmde` / Δ) | `R@30` (Up → `qmde` / Δ) | `MRR@10` (Up → `qmde` / Δ) | Zero-Hit Rate (Up → `qmde`) |
|---|---|---:|---:|---:|---:|---:|
| **FiQA** (648) | Main | `0.0297 → 0.2310` (**`+0.2013`**) | `0.0299 → 0.2819` (`+0.2520`) | `0.0327 → 0.3898` (`+0.3571`) | `0.0425 → 0.2844` (`+0.2420`) | `67.1% → 0.15%` |
| **SciFact** (300) | Main | `0.0500 → 0.6554` (**`+0.6054`**) | `0.0492 → 0.7539` (`+0.7047`) | `0.0492 → 0.8066` (`+0.7574`) | `0.0533 → 0.6282` (`+0.5749`) | `94.0% → 0.00%` |
| **CQADup-Android** (699) | Main | `0.2128 → 0.3777` (**`+0.1649`**) | `0.2167 → 0.4615` (`+0.2448`) | `0.2213 → 0.5454` (`+0.3241`) | `0.2356 → 0.3820` (`+0.1464`) | `51.4% → 0.00%` |
| **CQADup-Webmasters** (506) | OOD | `0.1943 → 0.3075` (**`+0.1132`**) | `0.2088 → 0.3624` (`+0.1536`) | `0.2116 → 0.4589` (`+0.2473`) | `0.2008 → 0.3115` (`+0.1108`) | `54.3% → 0.00%` |
| **FreshStack** (100) | OOD | `0.0000 → 0.2648` (**`+0.2648`**) | `0.0000 → 0.2650` (`+0.2650`) | `0.0000 → 0.4273` (`+0.4273`) | `0.0000 → 0.4029` (`+0.4029`) | `100.0% → 0.00%` |
| **All-5 Macro** (2,253) | **All** | **`0.0974 → 0.3673` (`+0.2699*`)** | **`0.1009 → 0.4249` (`+0.3240*`)** | **`0.1029 → 0.5256` (`+0.4226*`)** | **`0.1064 → 0.4018` (`+0.2954*`)** | **`73.4% → 0.03%`** |

---

## 4. Component Attribution (Isolating Each Improvement)

To show how each engineering change contributes independently to the full hybrid `nDCG@10` gain, the table below decomposes the progression on every dataset (comparing upstream default, upstream with **only** Rank Fusion swapped in, and full `qmde`):

| Dataset | Upstream Default (`AND` + `offprod` + Pos-Aware) | Upstream + Rank Fusion Only | Full `qmde` (Rank Fusion + `v2-VH` + Soft-MSM + `w1`) | Gain from Rank Fusion | Additional Gain from `v2-VH` + Soft-MSM + `w1` | Total Gain |
|---|---:|---:|---:|---:|---:|---:|
| **FiQA** (648) | `0.3874` | `0.4520` | **`0.4718`** | `+0.0646` | `+0.0198` | **`+0.0844`** |
| **SciFact** (300) | `0.7234` | `0.7546` | **`0.7849`** | `+0.0312` | `+0.0303` | **`+0.0615`** |
| **CQADup-Android** (699) | `0.4527` | `0.5303` | **`0.5336`** | `+0.0776` | `+0.0033` | **`+0.0808`** |
| **Main-3 Macro** | **`0.5212`** | **`0.5790`** | **`0.5968`** | **`+0.0578`** | **`+0.0178`** | **`+0.0756*`** |
| **CQADup-Webmasters** (506) | `0.3909` | `0.4492` | **`0.4478`** | `+0.0583` | `-0.0014` | **`+0.0568`** |
| **FreshStack** (100) | `0.2169` | `0.2343` | **`0.2877`** | `+0.0174` | **`+0.0534`** | **`+0.0708`** |
| **OOD-2 Macro** | **`0.3039`** | **`0.3418`** | **`0.3677`** | **`+0.0379`** | **`+0.0260`** | **`+0.0638*`** |
| **All-5 Macro** | **`0.4343`** | **`0.4841`** | **`0.5051`** | **`+0.0498`** | **`+0.0211`** | **`+0.0709*`** |

*(On Main-3, the `+0.0178` beyond Rank Fusion further splits into `+0.0116` from replacing `offprod` with `v2-VH` Profile D + stopword/prefix hygiene (`0.5790 → 0.5906`), and `+0.0062` from Soft-MSM BM25 + adaptive `w1` RRF weight (`0.5906 → 0.5968`).)*

---

## 5. Key Takeaways

1. **Upstream's position-aware rerank blend actively hurt accuracy on some corpora**: On `CQADup-Android` (`0.4835 → 0.4527`, `-3.08pp`) and `CQADup-Webmasters` (`0.4182 → 0.3909`, `-2.73pp`), turning on the reranker in upstream `tobi/qmd` *lowered* `nDCG@10` below `--no-rerank`, even with the fixed `node-llama-cpp 3.20.0` reranker. Replacing it with monotonic **Rank Fusion** turns reranking into a consistent gain on all 5 datasets (`+4.98pp` All-5 Macro on its own).
2. **Strict `AND` BM25 failed on 73.4% of queries**: Upstream `search` returned zero results on `94.0%` of SciFact queries and `100.0%` of FreshStack queries. **Soft-MSM BM25** drops zero-hit rates to **`0.03%`** (only 1 of 2,253 queries had no matching token anywhere in the corpus) and lifts pure BM25 `nDCG@10` from `0.0974` to **`0.3673`**.
3. **Strong out-of-domain generalization**: On `OOD-2` (Webmasters + FreshStack, neither seen during `v2-VH` SFT training), `qmde` improves full hybrid `nDCG@10` by **`+0.0638` SIG**, `Recall@30` by **`+0.0723` SIG**, and `Pool Recall@40` by **`+0.0753` SIG** — with FreshStack seeing a `+0.1262` jump in `Pool Recall@40`.
4. **Zero migration cost**: All gains were measured on the exact same pre-existing SQLite index (`0` schema changes, `0` re-indexing).

For instructions on running your own canonical qrels evaluations, see the [Benchmarking Guide](benchmarking.md).
