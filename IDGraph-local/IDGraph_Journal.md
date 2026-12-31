# ID Graph Project Journal

Identity-resolution / ID-graph pipeline for ShareThis/Predactiv ad-tech data.
Nodes are `(type, value)` identifiers across six types — `HARDWARE_IDFA`,
`HARDWARE_ANDROID_AD_ID`, `HEM_MD5`, `ID5_UID`, `TTD`, `ST` — and edges connect
two nodes when they co-occur under a shared grouping key: `individual_id5`,
`individual_id_tapad`, or `liid`. Goal: merge these into "identities" (connected
components) while excluding untrustworthy bulk/bot evidence.

## 1. Timeline: local → Databricks

Started on a local machine (32GB RAM, 12 CPUs) against a ~2.29B-row dataset,
using DuckDB for out-of-core SQL and scipy's `connected_components` (C-optimized
union-find) for the graph traversal. This is `connected_components.py` and
`IDGraph_ConnectedComponents.ipynb`.

A new raw dataset arrived at ~9B rows, with `node_types` alone at **4,914,094,515
distinct nodes**. That node count rules out the local approach on its own — a
Python `NODE_INDEX` dict mapping every node to an integer, plus a scipy sparse
adjacency matrix, would need several hundred GB of RAM regardless of how small
`edges` gets. This forced a port to PySpark/Databricks with GraphFrames for the
actual `connectedComponents()` call, while keeping small aggregate outputs
(summaries, histograms) designed to come back down locally for visualization.

## 2. Core concepts

- **`weight`** (raw co-occurrence count) vs. **`via_type_count`** (how many of
  the 3 grouping-key *types* corroborate a pair) — `via_type_count` is the more
  reliable confidence signal; most edges have `via_type_count=1` in practice.
- **`MAX_FANOUT`** — per grouping-key-*value*, per via_type. If a key ties
  together more nodes than this, its evidence is excluded entirely from pair
  generation. This is the real "trust this evidence or not" / individual-vs-family
  lever. Does *not* cap final component size — nodes can still merge transitively
  through other, smaller keys (see Finding: transitive closure risk, below).
- **`STAR_THRESHOLD`** — pure performance/storage lever. Groups above this size
  (up to `MAX_FANOUT`) get a **star** (every member linked only to a chosen hub,
  `k-1` edges) instead of a full **clique** (`k(k-1)/2` edges). Does not change
  which nodes end up in the same component — GraphFrames/scipy only need *a
  path*, not direct adjacency. Cost: star sacrifices direct pairwise
  `weight`/`via_type_count` between two non-hub members of a large group.
- **`DENYLIST`** — value-level exclusion for confirmed bad actors, independent
  of fanout (belt-and-suspenders alongside `MAX_FANOUT`).
- **Hub priority** — a star's hub is chosen `HEM_MD5 > other HEM_* > ST >
  everything else` (hardware/cookie IDs, which churn most), since `HEM_MD5` is
  the most durable anchor. A naive `MIN(node_id)` approach was found to actually
  bias toward the *least* stable type, since `"HARDWARE_..."` sorts
  alphabetically before `"HEM_MD5"`.

## 3. Key findings

1. **`ST` is not a US state code** — it's a fixed-schema, protobuf-serialized
   Predactiv token (confirmed via base64/hex decoding).
2. **Fraud/bot cliques**, found via `plot_component()` visualization: an 8-node
   complete clique (`weight` up to 81,225, `via_type_count=1`, tapad-driven),
   and a 70-node all-`HARDWARE_ANDROID_AD_ID` clique driven by one `tapad` value
   fanning out to 70 distinct hardware IDs. That specific value
   (`No8xjSC1%2BF8tmUR6x2oK%2BwN5kOn4r6EQMogME9KNx4Ef6i2iPbTIaEY8POYimlBf`)
   **reappeared in the new dataset too** (fanout=1,557 in the latest audit) —
   confirmed persistent bad actor, now in `DENYLIST`.
3. **Transitive closure risk** — `connected_components` merges via *any* path,
   which is powerful but means excluding a specific large-fanout key doesn't
   prevent its members from merging anyway through a chain of other,
   individually-small, individually-legitimate-looking keys.
4. **Giant component** (found on an IDGraph2 sample CC run, pre-hybrid-star,
   `MAX_FANOUT=300`): one component covered **330,669,904 of 1,028,484,669**
   sampled nodes (~32%). Type breakdown of that component: TTD 43.2%,
   `HARDWARE_ANDROID_AD_ID` 23.1%, `HARDWARE_IDFA` 20.7%, `ST` 8.5%, `HEM_MD5`
   2.8%, `ID5_UID` 1.8% — dominated by the churniest types, reassuringly light
   on the more durable identifiers. **This is the central open validation
   question for IDGraph3**: does `MAX_FANOUT=64` + hybrid star actually shrink
   this, or does it persist via chains of individually-small groups?
5. **`liid` is messier than `tapad`**, contrary to where most scrutiny went —
   `liid` excludes ~7.7% of its groups at `MAX_FANOUT=64` vs. `tapad`'s ~0.55%,
   has 3 group-size-histogram anomaly zones (n≈13, 38, 52-55, the last nearly
   *doubling* before resuming decay) vs. `id5`'s 2 and `tapad`'s 0, and is the
   only via_type showing measurable within-via_type pair collapse (3.78%, vs.
   0% for `id5`/`tapad`).
6. **First measurement, at `MAX_FANOUT=32`/`STAR_THRESHOLD=10`** (see §4 for
   why that's tighter than the originally-settled 64/20, which never
   completed CC). One component had **2,326,645,218 nodes — 47.3% of all
   4,914,094,515 nodes**, larger in relative terms than the ~32% found on the
   IDGraph2 sample. Its composition had also shifted: `ID5_UID`+`HEM_MD5`
   (the durable/trustworthy types) went from ~4.6% combined (old sample) to
   ~39.6% combined — no longer mostly churn/bot noise. At the time this
   looked like evidence that threshold tightening doesn't work — **see
   Finding 7, which overturns that conclusion.**
7. **Corrected: tightening DOES curb the giant component, non-linearly.** A
   second CC run at `MAX_FANOUT=16`/`STAR_THRESHOLD=6` shrank the giant
   component to **697,176,027 nodes — 14.19%** of all nodes (down from
   47.3% at 32/10). Only two real data points exist (32/10, 16/6), but the
   jump suggests a **percolation-like threshold effect** — moderate
   tightening (300ish→32) barely helped, aggressive tightening (32→16)
   caused real fragmentation. **The cost**: singleton rate nearly doubled,
   25.01%→**49.21%** — tightening strands far more nodes with zero links at
   all, a real tradeoff, not a free win. The 16/6 giant component's type mix
   also shifted: `TTD` rose to 35.85% (from 28.94%) while hardware types fell
   (`HARDWARE_ANDROID_AD_ID` 14.0%→10.48%, `HARDWARE_IDFA` 14.17%→8.35%) —
   hardware-driven bridging was cut much more effectively than TTD-driven
   bridging, suggesting `TTD` needs its own targeted fix regardless of where
   the threshold ends up. One specific pathology at 32/10 — near-total `TTD`
   dominance (79-81%) in the 257-1024 component-size range, breaking an
   otherwise smooth trend — **disappeared completely** at 16/6, concrete
   evidence `MAX_FANOUT` does targeted, not just uniform, work. See §8 for
   next steps; don't re-litigate "does tightening help" — it's resolved.

## 4. Threshold decisions

- **`MAX_FANOUT=64`**: `id5`'s organic ceiling is ~32 (with an unexplained
  spike exactly at n=32, and a smaller one at n=16 — never fully resolved,
  worth double-checking these aren't query/rollup artifacts); `tapad`/`liid`
  values above ~100 started looking bot-like (100+ distinct nodes sharing one
  key reads as shared-default/bot, not a family) once actually reasoned
  through, not just eyeballed from curve shape. 64 sits between those anchors.
- **`STAR_THRESHOLD=20`** (not lowered to 10): the 11-20 size band alone holds
  ~11.5M `id5` groups — more aggregate clique cost than the entire 21-32 band —
  and is also the size range most likely to be genuine household/churn
  evidence worth preserving pairwise fidelity for.
- A single **global** `MAX_FANOUT` is a known compromise — `id5`, `tapad`, and
  `liid` have demonstrably different distribution shapes, so one number can't
  be exactly right for all three. Not yet split into per-via_type values.
- **Update**: the 64/20 config above was too big for `connectedComponents()`
  to actually complete on the full dataset (16.95B edges — almost certainly
  the cause of the `MetadataFetchFailedException` shuffle failure). The
  pipeline was rerun at **`MAX_FANOUT=32`/`STAR_THRESHOLD=10`** (6.65B
  edges), which is what actually produced the CC results in §3 Finding 6 and
  §6b. This was a tractability concession, not a change in the reasoning
  above — the STAR_THRESHOLD=20 rationale (preserving fidelity for the 11-20
  band) still applies in principle, just couldn't be afforded in practice on
  the available cluster.

## 5. Bugs found & fixed (Databricks pipeline)

1. **8TB `edges` blowup** — root cause: `O(k²)` full-clique cost summed across
   many *medium*-sized groups (not just extreme outliers) exploded total
   volume even with `MAX_FANOUT` bounding any single group. Fixed via the
   hybrid star/clique split.
2. **Pair canonicalization** — once hub selection stopped being purely
   alphabetical, `node_a` was no longer guaranteed `<` `node_b`, risking the
   same physical pair fragmenting into two `edges` rows (splitting its
   `weight`/`via_type_count`). Fixed via `F.least`/`F.greatest` in `pairs_fn`.
3. **Weight-inflation dedup bug** — `base` is an outer join across
   id5/tapad/liid; a node with one fixed key value but several different
   *other*-key values legitimately produced multiple `base` rows identical
   from one via_type's perspective, and the self-join multiplied every pair by
   however many such duplicate rows existed. Fixed via `filtered_base_fn`
   deduping to `(node_id, type, key_col)` per via_type. `fanout_fn` was always
   immune (uses `countDistinct`), which is why the group-size histograms used
   to set `MAX_FANOUT`/`STAR_THRESHOLD` remained trustworthy throughout.
4. **Unstaged diagnostic counts** — `pairs_via`'s denylist/excluded-count/
   group-count `.count()` calls ran as real Spark actions on *every* call,
   even when the downstream staged output already existed. Fixed via an
   `already_built` guard.
5. **Redundant union writes** — `all_pairs` and the denylist-candidates union
   were separately re-staging data that was already separately staged
   elsewhere. Fixed by replacing with lazy multi-path reads (metadata-only
   union, no new write).
6. **File fragmentation** — no stage ever called `.repartition()`; `edges`
   landed in 63,047 files for 1.7TB (vs. `via_keys`' 15,003 files for a third
   the size) — disproportionate even accounting for size, and it directly
   hurts compression and read performance. Fixed via explicit `repartition`
   targets (`edges_fn=8500`, `via_keys_fn=2600`, ~200MB/file). **Only affects
   future writes** — the existing 1.7TB `edges`/522.5GB `via_keys` predate
   this fix and would need deletion + rebuild to benefit.
7. **`is_singleton` never persisted, surfaced by the notebook split** —
   `IDGraph_CC_Databricks.py` added `is_singleton` via `.withColumn()`
   *after* `result_with_size_fn` had already written `result` to Delta and
   read it back — a purely in-memory, lazy addition never written to disk.
   Invisible in the original single-file version (one continuous in-memory
   `result` object); surfaced once `IDGraph_CC_Analysis_Databricks.py` read
   `result` fresh from `RESULT_PATH` and `type_totals_fn` referenced a
   column that didn't exist there. Fixed by computing singleton directly
   from `component_size == 1` (a column that *is* persisted); the dead
   `.withColumn()` line was removed from the compute notebook.

## 6. Measured IDGraph3 dataset characteristics

(Full detail in the `idgraph3-dataset-characteristics` memory entry.)
Measured under `MAX_FANOUT=64`, `STAR_THRESHOLD=20`, current hub priority, and
the row-dedup fix.

| table | size | rows |
|---|---|---|
| `node_types` | 183.5GB | 4,914,094,515 |
| `via_keys` | 522.5GB | ~6.27B (histogram-derived estimate) |
| `all_pairs` (id5+tapad+liid pairs) | 454.9GB | 17,321,706,793 |
| `edges` | 1.7TB | ≤17,120,085,672 (upper bound; true count not yet measured, likely ~16-17B) |

Node type split: `ID5_UID` 32.1%, `TTD` 26.0%, `HARDWARE_ANDROID_AD_ID` 15.4%,
`HARDWARE_IDFA` 14.8%, `HEM_MD5` 9.2%, `ST` 2.4%.

Edge counts by via_type (`pair_rows` vs. `distinct_edges`, i.e. within-via_type
collapse): `tapad` 9,253,864,915 = 9,253,864,915 (0%); `id5` 2,736,742,603 =
2,736,742,603 (0%); `liid` 5,331,099,275 → 5,129,478,154 (3.78% collapse — the
only via_type showing any).

**Note**: the table above is all under `MAX_FANOUT=64`/`STAR_THRESHOLD=20`.
That config was never actually run through CC successfully (see §4 update) —
`edges` at that config is 16,951,041,699 rows, 1.7TB. The config that
actually completed CC is `MAX_FANOUT=32`/`STAR_THRESHOLD=10`, with
**6,647,886,786 edges** over the same 4,914,094,515 nodes. `node_types` is
unaffected by MAX_FANOUT either way (always 4,914,094,515 / 183.5GB).

## 6b. IDGraph3 CC results (MAX_FANOUT=32/STAR_THRESHOLD=10)

Full results in the `idgraph3-current-status` memory entry. Headline: giant
component confirmed and worse than the IDGraph2 sample suggested — see §3
Finding 6. Supporting detail:

- **Singletons**: 1,228,969,090 nodes (25.0% of all nodes) are true
  singletons (never linked to anything) — the first real, unbiased singleton
  measurement (earlier sample-based attempts were structurally incapable of
  seeing singletons at all).
- **Component-size distribution**: smooth decay from n=2 (95,007,081) through
  the hundreds, then nothing until the single giant outlier at
  2,326,645,218 — same bimodal "blob + thin tail" shape as the IDGraph2
  sample, confirmed at full scale.
- **Per-type connectivity** (`pct_conn` = % of that type's nodes that are
  non-singleton): `ID5_UID` highest at 89.3%, `HEM_MD5` 83.7%, `ST` 69.7%,
  `TTD` 67.6%, `HARDWARE_ANDROID_AD_ID` 66.1%, `HARDWARE_IDFA` lowest at
  61.7%. `avg_deg_conn` (average degree among non-singleton nodes) ranges
  2.18 (`HARDWARE_IDFA`) to 7.24 (`HEM_MD5`) — modest across the board,
  which is what makes the giant component's existence a small-world/
  cross-type-linking phenomenon rather than a "everything has huge degree"
  one.
- **`via_type_count`**: 99.31% of edges are single-source (`via_type_count=1`),
  0.70% dual-source, 0.002% triple-source — confirms the earlier prediction
  that cross-via_type overlap is modest.
- **`weight`**: 98.37% of edges have `weight=1` (single co-occurrence
  instance) — most evidence is single-instance, not repeated.

## 7. What each file owns

**Location (2026-10-30)**: repo reorganized by project. ID graph local
side in `IDGraph-local/`: this journal, local notebooks (`IDGraph_EDA`,
`IDGraph_ConnectedComponents` + `connected_components.py`), saved CSV outputs
in `IDGraph-local/results/`, HTML reports in `IDGraph-local/reports/`.
Databricks notebooks in `python-databricks/IDGraph/`, shared `staging_df.py`
in `python-databricks/`. TTD pricing work in `TTD/`, other notebooks in
`misc/`. Older entries below that say a file is "in python-notebooks/" or
"in this directory" refer to these locations now.

| File | Owns |
|---|---|
| `IDGraph_EDA.ipynb` | Earliest exploratory pass (pandas) over the raw joined ID data, before DuckDB was adopted. |
| `connected_components.py` | Standalone local (no Spark) production script for the *old* (~2.29B row) dataset: DuckDB builds the weighted edge list out-of-core; scipy runs `connected_components`. Superseded once node count made local processing infeasible. |
| `IDGraph_ConnectedComponents.ipynb` | The canonical, most-iterated local analysis notebook. DuckDB build cells (one connection per via_type — combining all three in one UNION-ALL query with shared CTEs caused a DuckDB planner hang), `run_cc()`, the per-type summary table, point-query helpers (`view_component`/`largest_components`/`component_of_node`/`component_of_node_pair`/`component_of_edge`), `plot_component()` visualization, type×type matrix, weight/via_type_count histograms, the "why we pair" writeup, and the 5 numbered findings. |
| `staging_df.py` | **Not authored here** — the user's own pre-existing utility providing the `@stage_dataframe` decorator (skip-if-output-exists resumability). Lives at `python-databricks/staging_df.py`; since 2026-10-30 every Databricks notebook imports it (`sys.path.append(os.path.abspath(".."))` then `from staging_df import _path_exists, stage_dataframe`) instead of pasting it inline. `_path_exists` now gets `dbutils` via `pyspark.dbutils.DBUtils`, since a notebook's global `dbutils` isn't visible inside an imported module. |
| `IDGraph_Build_Databricks.py` | Production PySpark build script for IDGraph3. Owns: raw read (optional file-based `SAMPLE`), `base`/`node_types` (with `REUSE_BASE`/`REUSE_NODE_TYPES` to skip recompute from IDGraph2), fan-out audit + group-size histograms, the hybrid star/clique `pairs_via()` orchestration per via_type, hub selection, `hub_diversity_fn`/`denylist_candidates_fn` (review tooling for finding more bad actors), and `all_pairs`/`via_keys`/`edges` assembly. |
| `IDGraph_CC_Databricks.py` | Production GraphFrames CC script for IDGraph3 -- split (see chat) into compute-only + analysis-only notebooks so the expensive, failure-prone `connectedComponents()` step doesn't need rerunning every time a new diagnostic is added. Owns ONLY: loading `node_types`/`edges`, building the `GraphFrame`, running `connectedComponents()`, and writing `result` (Delta, Z-ORDER by `component`). Needs GraphFrames (`graphframes-py==0.12.1`) installed; nothing else does. |
| `IDGraph_CC_Analysis_Databricks.py` | All downstream analysis, reading `node_types`/`edges`/`via_keys`/the per-via_type `pairs` tables/`result` -- none of it computed by this notebook. Does NOT need GraphFrames installed (nothing here touches a `GraphFrame` object), so it can be iterated on freely without the CC notebook's dependency or cost. Owns: per-type summary/type-matrix/weight histograms mirroring the local notebook at Spark scale, the component-size diagnostics built specifically to validate the giant-component question (including `type_mix_by_size_bucket_fn`, which tracks how the type composition shifts across the same geometric size buckets used for the component-size histogram chart), node/edge counts by type/via_type, node distribution by (type, via_type) for singleton vs. plural nodes (with a built-in cross-check: CC-derived singleton counts vs. independently via_keys-derived ones, since "zero via_keys rows" and "CC singleton" are the same population by construction), and point-query helpers for the ~4B-row `result` table. |
| `IDGraph2_CC_Databricks.py` | Standalone, disposable GraphFrames smoke-test/cost-calibration script against IDGraph2's *already-computed* (pre-hybrid, `MAX_FANOUT=300`) output. Answered "does GraphFrames even work on this cluster" using existing data rather than waiting on the IDGraph3 rebuild — this is the run that first surfaced the giant-component finding. |

## 8. Open items / next steps

- **Resolved**: the `MetadataFetchFailedException` shuffle failure, via two
  changes landed in `IDGraph_CC_Databricks.py`: (1) switched GraphFrames
  install to `%pip install --force-reinstall graphframes-py==0.12.1`,
  confirmed working on Databricks Runtime 17.3 LTS/Spark 4.0.0/Scala 2.13 —
  resolves the GraphFrames/Spark-4.0 compatibility risk flagged early in the
  project and never verified until now; (2) `connectedComponents()` now
  called with `broadcastThreshold=-1`, disabling GraphFrames' internal
  broadcast-join optimization (default threshold 1M rows) — a plausible OOM
  source under skew, independent of edge count. Combined with dialing the
  config back to 32/10 (6.65B edges, down from 64/20's 16.95B), the rerun
  completed. **Not yet disambiguated** whether `broadcastThreshold` or the
  smaller edge count is what actually fixed it — worth testing `broadcastThreshold=-1`
  against the original 64/20 config if that config is ever revisited.
  (2026-12-11: cluster now on graphframes-py 0.12.2, which rejects -1; both CC
  notebooks pass `broadcastThreshold=2**31 - 1` instead -- no vertex reaches
  it, so broadcasting stays off.) A
  `spark.catalog.clearCache()`/`spark.conf.set(io.cache.enabled, false)`
  attempt was also tried and found unnecessary — left commented in the
  script as a tried-and-rejected marker.
- **Resolved, corrected**: does tightening `MAX_FANOUT`/`STAR_THRESHOLD` curb
  the giant component? **Yes, non-linearly** — 47.3% (32/10) → 14.19% (16/6).
  See §3 Finding 7. Don't re-litigate the earlier "no" conclusion (Finding 6)
  — it was based on only one data point and is superseded.
- **New decision needed**: only two points on the threshold/giant-component
  curve exist (32/10, 16/6), and 16/6's improvement came at the cost of
  nearly doubling the singleton rate (25.01%→49.21%). Decide: (a) test a
  point between or below these to map the curve properly, (b) whether 16/6's
  tradeoff is actually better than 32/10's given the real goal (avoiding
  over-merging vs. under-merging), (c) run the still-not-executed
  via_type_count>=2-filtered CC test and per-via_type CC test to check
  whether `TTD` specifically needs a targeted fix — its share of the giant
  component *rose* under tightening (28.94%→35.85%) while hardware types'
  fell, suggesting it's the more stubborn contributor.
- **New**: `size2_type_pair_breakdown_fn` (added to
  `IDGraph_CC_Analysis_Databricks.py`) has not been run yet — would settle
  the "~85% of size-2 components are pure ID5_UID-ID5_UID pairs" question
  directly instead of via the mathematical lower-bound inference currently
  backing it.
- **New**: the `id5` n=16 anomaly is now confirmed a THIRD independent time
  (raw histogram, 32/10 type-mix, 16/6 type-mix) — recurs at exactly size 16
  regardless of whether 16 is our own `MAX_FANOUT` boundary, pointing at an
  artifact intrinsic to `id5`'s upstream data generation. Worth an actual
  dedicated investigation now rather than continuing to just note it.
- `liid`'s real tail beyond n=101 and its 3 histogram anomalies are still
  uninvestigated — worth inspecting real groups near those sizes.
- `tapad`'s real tail beyond n=101 is also still unseen (`.show(100)`-truncated).
- Consider rebuilding `via_keys`/`edges` now to get the better file layout
  from the repartition fix (currently only helps future writes) — though
  note the currently-relevant `edges` is now built at whichever config is
  live (32/10 or 16/6), not the 64/20 one (16.95B rows) the repartition
  targets (8500/2600) were originally sized against; may need re-sizing.
- Consider per-via_type `MAX_FANOUT` given the three via_types' clearly
  different distribution shapes, and given `TTD` now looks like the
  specific lever worth isolating (see above).
- **Resolved (2026-10-20): recovered the full 16/6 component-size histogram**
  that a prior session (`f235666f-...`) pasted in full but only ever
  summarized into memory ("573 distinct ordinary sizes, zero gap") rather
  than preserving the raw per-size counts — a real gap, since that session
  ended (crashed) shortly after. Recovered by reading that session's own
  transcript file directly. Both configs' full per-size histograms (573
  ordinary sizes at 16/6, 276 at 32/10 — each independently verified to sum
  to the known exact node/component totals with zero gap) are now saved as
  `idgraph3_component_size_histogram_{16_6,32_10}.csv` alongside this
  journal, and used directly (not bounded/estimated) in the
  `idgraph3-threshold-report` artifact's "by number of components"
  distribution.
- **New finding, from the same recovered data: extreme single-via_type
  components exist at the very top of the "ordinary" (non-giant) size range,
  in both configs** — a nuance the bucket-averaged `257-512`/`513-1024`
  TTD-dominance pathology (§3 Finding 7) doesn't capture on its own. At
  32/10, the single largest non-giant component (size 617) is **100% TTD**
  — every one of its 617 nodes is a TTD cookie, with zero cross-type
  bridging. At 16/6, the single largest non-giant component (size 865) is
  **77.7% TTD** (672/865 nodes). Both sit in `513-1024`, the exact bucket
  where 32/10's bucket-*average* TTD share was reported as resolved/smooth
  at 16/6 — the average looking normal doesn't mean individual outlier
  components aren't still extreme. Full per-type breakdown of each config's
  top 5 largest components (giant + next 4) saved to
  `idgraph3_top5_components_by_type.csv`. Worth deciding whether this
  changes the read on "is the TTD pathology actually resolved."

## 9. The `idgraph3-threshold-report` artifact — structure & reproducibility

Live at https://claude.ai/code/artifact/c534d31d-b335-49f3-b465-9178336b9916
(private Claude artifact). The canonical, editable HTML source — the page
content only, without the viewer's injected `<head>`/frame-runtime wrapper —
is saved alongside this journal as `idgraph3_threshold_report.html`. To
update it in a future session: edit that file, then publish it to the same
artifact URL (Claude's `Artifact` tool, `action: "publish"`, passing `url`).
To pull a fresh copy of what's live instead (e.g. if it was edited from the
artifact's own share UI), use `action: "read"` on the URL, then strip the
single leading line (injected preamble/style/`<body>`) and the trailing
`</body></html>` — the real content is everything in between.

**Units convention**: every figure in the report is a NODE count unless
explicitly tagged COMPONENTS (a small pill next to the section heading, e.g.
`<span class="unit-tag">NODES</span>` / `<span class="unit-tag
components">COMPONENTS</span>`) — this was added after a reader mistook a
"giant component" value for a *count* of giant components (there's exactly
one, per config) rather than its node count. A mixed-unit table (the
per-type summary) gets a text legend instead of a single tag.

**Section-by-section structure, in order, with data source**:
1. Methodology — static prose + a units-convention callout box.
2. Headline numbers (`.stat-strip`, 4-wide grid) — total nodes; giant
   component % + exact node counts per config; singleton rate; total
   components + singleton/non-singleton split per config (singletons are
   ~83%/89% of all components — see §8); a full-width `HEM_MD5` breakdown
   card (singleton / ordinary / giant node counts + %, both configs — added
   because HEM_MD5 uniquely *flips* which group holds the majority of its
   nodes: giant-dominated 59.4% at 32/10, singleton-dominated 46.8% at 16/6,
   unlike every other type which just shifts gradually).
3. Key findings — static prose bullets, sourced from §3/§6b of this journal.
4. Nodes by type table — from the per-type summary paste (journal §3/§6b).
5. Component-size distribution, by nodes — `bucket_totals_{32_10,16_6}`
   arrays in the page's embedded `chartData`, SVG bar chart drawn in JS.
6. Component-size distribution, by components — `comp_lo/hi/exact_*`
   arrays in `chartData`; now fully exact for both configs, sourced from
   `idgraph3_component_size_histogram_{32_10,16_6}.csv` (see §8 — these are
   the real per-size histograms, not reconstructed).
7. Type mix by bucket (%), raw node counts by bucket, CDFs — from the
   `ws_*`/`wos_*`/type-mix-table pastes in the crashed session transcript
   (32/10 reconstructed within 0.01% from histogram + %, 16/6 exact).
8. Per-type summary, singleton/connected composition — from the
   `conn_identities`/`pct_conn`/etc. paste, same transcript.
9. Caveats — enumerates every approximation/reconstruction still in the
   report; keep this in sync whenever a "reconstructed" figure gets
   replaced with a real one (as happened for the component-count chart).

**CDF chart color/marker scheme**: the original 6 type colors had two
greens (`ID5_UID` `#4C8C6B`, `HEM_MD5` `#3E7C8C`) sitting next to each other
and were replaced using the `dataviz` skill's validated categorical palette
and `validate_palette.js`. A hard limit surfaced during this: that palette's
docs state only its first ~3 slots clear the strict `--pairs all` CVD gate
(all lines mutually visible, as in this 6-series CDF) — no selection of 6 of
its 8 hues passes cleanly in both light and dark. Final choice (best
available, light passes cleanly, dark needed a custom re-stepped violet to
clear the chroma floor): `ID5_UID`=blue, `TTD`=red, `AAID`=aqua,
`HARDWARE_IDFA`=yellow, `HEM_MD5`=violet, `ST`=green — defined as
`--series-*` CSS custom properties (light/dark/`[data-theme]`, same pattern
as the rest of the page's tokens) and referenced via `var()` directly in SVG
`stroke`/`fill` attributes. Residual CVD risk is compensated with a second,
color-independent channel: each type also gets a distinct marker shape
(circle/square/triangle/diamond/cross/star), drawn at 8 fixed bucket indices
per line and mirrored in the legend icons — this is the generally-applicable
fix when a chart needs more simultaneous categorical series than a validated
palette can cleanly separate on color alone.

**If rebuilding from scratch**: the three CSVs in this directory
(`idgraph3_component_size_histogram_32_10.csv`,
`idgraph3_component_size_histogram_16_6.csv`,
`idgraph3_top5_components_by_type.csv`) plus the per-type summary numbers in
§6b of this journal are sufficient to regenerate every number in the report
without needing the original Databricks pastes again.

## 10. Affinity crosswalk matching (32/10 + 16/6, DCR refresh 20261008)

Code lives in `IDGraph_CC_Analysis_Databricks.py`, "Affinity crosswalk
matching" section. One deliverable table, `affinity_enhanced_components`
(`{CC_OUTPUT_PATH}/affinity_enhanced_components`): exact replica of `result`
(all 6 types, same row count) plus `afs_individual_ids` (`array<string>` --
a node can map to more than one AFS id, gathered via `collect_set` rather
than silently fanning out the join) and `has_afs_id` (bool). Only
`HEM_MD5`/`HARDWARE_ANDROID_AD_ID`/`HARDWARE_IDFA` are joined against the
crosswalk (`all_id_to_afs_id`) -- it has no entries for `ID5_UID`/`TTD`/`ST`,
so those always come out with an empty array, never joined.

**Node-level match rates, first real run**:

| type | n_nodes | n_with_afs_id | pct |
|---|---:|---:|---:|
| HEM_MD5 | 453,949,154 | 89,884,356 | 19.80% |
| HARDWARE_IDFA | 727,086,362 | 48,713,684 | 6.70% |
| HARDWARE_ANDROID_AD_ID | 758,637,201 | 46,698,298 | 6.16% |
| TTD / ID5_UID / ST | (their totals) | 0 | 0% |

**Component-level targetability by size bucket**: three tables,
`component_targetability_{any,hem,maid}` (`any` = targetable via any
eligible type; `hem` = via `HEM_MD5`; `maid` = via `HARDWARE_ANDROID_AD_ID`
or `HARDWARE_IDFA`), saved as `idgraph3_component_targetability_{any,hem,
maid}.csv` in this directory (each sums to exactly 2,728,350,341 --
the known 16/6 total component count, cross-checked). Headline: **targetability
rises steadily with component size** -- 3.99% of singletons (`any`) vs.
>90% by the 65-128 bucket, up to 100% for the giant component. Internal
consistency holds exactly where it must: at size 1, `any = hem + maid`
precisely (a singleton can't be targetable via both at once); at every
larger bucket `any <= hem + maid`, with the gap being components targetable
via both simultaneously.

**The size-16 `id5` anomaly shows up a 4th time, in this new metric**:
`pct_targetable` (all three of any/hem/maid) breaks its otherwise smooth
rise exactly at size 16 (e.g. `any`: 36.42% at 15 -> **34.68%** at 16 ->
40.43% at 17), then recovers. This can't be a `MAX_FANOUT=16`-boundary
artifact specifically -- the same anomaly already showed up at size 16 in
the 32/10 run (`MAX_FANOUT=32`), so its location at 16 doesn't depend on
what `MAX_FANOUT` actually is. **However, the obvious mechanism (more
`ID5_UID` at size 16 crowding out the 3 eligible types) does not cleanly
explain the shape**: the eligible-type share (AAID+IDFA+HEM_MD5) declines
*monotonically* across 15->16->17 (39.84% -> 36.10% -> 33.90% per the
existing type-mix table), while targetability dips at 16 and *recovers* at
17 -- a monotonic composition shift can't produce a dip-then-recovery. Open:
whether size-16 components specifically have a higher rate of zero eligible-
type nodes at all (a distributional effect, not just an average-share
effect) would need a direct query against `component_affinity_flags`
to confirm -- not yet run.

**Also noted, smaller sample**: `pct_targetable` dips slightly at 513-1024
relative to 257-512/129-256 in all three tables (`any`: 99.22% -> 96.94%,
only ~3 of 98 components) -- plausibly connected to the known extreme-TTD
outlier components in that exact bucket (`idgraph3_top5_components_by_type.csv`
-- the size-865/617 components that are 77.7%/100% TTD, a type with zero
affinity coverage), but the sample is too small (98 components) to
distinguish from noise.

**Done**: the before/after component-size comparison is built --
https://claude.ai/code/artifact/2d73e95c-7e05-4e7e-b764-d3b87bd462f0
("How much of the graph is actually targetable?"), canonical source saved as
`idgraph3_affinity_targetability_report.html` in this directory. Headline:
only **4.80%** of all 2,728,350,341 components are targetable at all (`any`
definition); targetability rises from 3.99% at singletons to 100% for the
giant, but singletons are 88.6% of all components so they dominate the
absolute volume -- 2,321,821,874 of the 2,597,331,361 untargetable
components (89.4%) are singletons. Raw per-bucket numbers for all three
definitions (any/hem/maid) are in
`idgraph3_component_targetability_{any,hem,maid}.csv`. `hem` vs `maid`
trade the lead twice across the size range (maid leads at singletons, hem
leads at sizes 2-11, maid leads again from 12 through 257-512, hem edges
back ahead at the small-sample 513-1024 bucket) -- see the artifact for the
full per-bucket table.

**32/10 run added, 2026-10-25 -- the artifact above now compares both
configs.** Raw tables saved as
`idgraph3_component_targetability_{any,hem,maid}_32_10.csv` (each verified
to sum to exactly 1,478,773,504, the known 32/10 total component count).
Headline: **16/6 is more targetable than 32/10 at every single size
bucket**, not just in aggregate (4.80% vs 4.04% overall `any`; singletons
3.99% vs 2.96%) -- tightening the threshold config doesn't just reshape the
graph (the Threshold Comparison Report's subject), it directly improves how
much of it is reachable for affinity targeting.

**The 513-1024 TTD-outlier connection is now confirmed, not just
plausible.** At 32/10, the 513-1024 bucket is **0.00% targetable** under
all three definitions (0 of 6 components) and 257-512 craters to 13.33%
(`any`) -- vs. 96.94%/99.22% at 16/6. This is exactly the size range (and
exactly the config) where `idgraph3_top5_components_by_type.csv` already
identified specific near-giant components that are 100% TTD (size 617) or
TTD+ID5_UID only (size 782, no eligible-type nodes at all) -- structurally
incapable of matching the crosswalk regardless of match rate, since
`TTD`/`ID5_UID` have zero affinity coverage. It's also the same 257-512/
513-1024 range §3 Finding 7 already flagged as a TTD-dominance pathology at
32/10 that's "completely gone" at 16/6 -- three independent analyses
(type-mix pathology, top-5-components type breakdown, and now targetability)
now point at the same mechanism from three different angles.

**The size-16 `id5` anomaly holds the same shape under 32/10 too**
(`any`: 32.30% at 15 -> 29.06% at 16 -> 35.98% at 17), reinforcing it's a
property of the underlying `id5` data, not specific to either threshold
config -- consistent with everywhere else this anomaly has shown up.

## 11. MAX_FANOUT singleton sweep (2026-10-27)

`IDGraph_Fanout_Sweep_Databricks.py` predicts the singleton count for every
MAX_FANOUT at once, with no CC run: a node is non-singleton at fanout F iff
its smallest grouping-key group with `n_distinct >= 2` (across id5/tapad/liid)
is <= F. STAR_THRESHOLD is irrelevant (star and clique both connect every
member). Inputs: `{via}_filtered_base` + `{via}_fanout` from
`IDGraph5/build_output` (identical to IDGraph4's), `node_types` from
`IDGraph3/build_output`. First run hit Spark's "shuffle map stage with
indeterminate output" abort even at `shuffle.partitions=10000`; fixed by
staging each via_type's join separately before the final groupBy.

**Validated exactly**: predicted F=32 -> 1,228,969,090 and F=16 ->
2,418,307,483 singletons, matching both CC runs to the node. Raw output saved
as `idgraph_fanout_sweep_by_type.csv` (20 F values, per-type %) and
`idgraph_fanout_sweep_full.csv` (every F 2..1024 + uncapped).

**Findings:**
- **Singletons are almost entirely a MAX_FANOUT artifact.** Only 70,987,514
  nodes (1.44%) are unlinkable at any fanout. Of the singletons, 94% at 32
  and 97% at 16 are fanout-stranded.
- **Natural group sizes are large.** 94% of nodes are singletons even at
  F=2, and the median node's smallest group is ~16 (singleton rate crosses
  50% between F=15 and 16). Half of all nodes belong only to groups of 16+.
- **No knee below ~64.** The curve falls smoothly (25.0% at 32, 7.6% at 64,
  3.3% at 96, 2.1% at 128, 1.5% at 256); there's no singleton-based natural
  cutoff, so F has to be chosen against the giant-component side.
- **Per type**: ID5_UID links most easily (85.9% singleton at F=2 vs
  95-99% for others) but has the highest baseline (3.50%, ~55M of the 71M).
  HARDWARE_IDFA sits in the biggest groups (99.4% at F=2, 38.3% at 32).
  ST's baseline is ~0.01%.
- **Known histogram anomalies reappear as spikes in newly-linked nodes per
  F** (increment vs. mean of neighbors): F=16 (+4.9%, the id5 n=16 anomaly,
  5th independent appearance), F=32 (+6.6%, id5's natural ceiling), F=38
  (+2.9%, liid zone), and F=53 (+20%, followed by a sustained higher level
  through ~60 -- a step, i.e. a distinct population of groups starting at
  size 53; matches the liid 52-55 zone).

**Crosswalk HEM size (2026-10-29)**, `all_id_to_afs_id` refresh 20261008,
`Type=hem, Subtype=md5`: 1,734,351,089 rows, **211,954,481 distinct HEMs**,
88,228,090 distinct AFS individuals. So the overlap is 89,884,356 HEMs =
19.80% of ours (453.9M) and **42.4% of Affinity's**. ~8.2 rows per HEM
(heavy row duplication -- always countDistinct on this table); ~2.40 HEMs
per AFS individual on average.

**Crosswalk schema** (`all_id_to_afs_id`): `INDID, AFS_INDID, AFS_HHID,
AFS_INDIVIDUAL_ID, ID, Vendor, Type, Subtype`. Sample row: `INDID == ID`
(the HEM itself), `Vendor = liveintent`. `Vendor` is the provenance column
needed to test liid self-agreement; `AFS_HHID` is a household id, which
allows separating "same household, different person" from unrelated merges.
Meaning of `AFS_INDID` vs `AFS_INDIVIDUAL_ID` (we use the latter) not yet
confirmed.

## 12. Learning edge quality from Affinity labels (plan + Steps 0-1, 2026-10-30)

**Ground rule (user decision)**: the Affinity crosswalk is out-of-sample data.
It may be used to learn settings and to evaluate graphs, **never** to add
edges, merge nodes, or otherwise build the graph.

**Goal**: learn which of our links are trustworthy -- by source (via_type),
type pair, group size, and chaining -- turn that into build settings, and
prove a new graph is better on held-out labels.

### What is being tested
Every grouping key (one id5/tapad/liid value) claims all its members are one
person. For every pair of Affinity-matched nodes (HEM_MD5 / IDFA / AAID)
sharing a key, check whether Affinity agrees:

| Affinity says | label |
|---|---|
| same AFS individual (their `AFS_INDIVIDUAL_ID` sets overlap) | `agree` |
| different, both nodes' AFS individuals have >= 2 crosswalk IDs ("multi") | `strong_disagree` |
| different, at least one side's AFS individual has 1 crosswalk ID ("single") | `weak_disagree` |

Rationale for weak: a single-ID AFS individual may be one Affinity never
linked to anything, so its "different person" may mean "don't know". This is
an assumption -- tested by reporting `agree_rate_strong` (agree / (agree +
strong)) next to `agree_rate_all` (agree / all labeled).

TTD/ID5_UID/ST are never labeled directly (no crosswalk coverage). Key-level
quality learned on labeled members is assumed to carry over to a key's
unlabeled members; Step 2 tests TTD/ID5 as bridges directly.

### Data: nothing was lost to the star layout
`{via}_filtered_base` + `{via}_fanout` hold full key membership for every
key, including groups above MAX_FANOUT -- the star only changed which pairs
became edges. `edges` is useless here (via_type collapsed into a count).
`{via}_pairs`/`via_keys` are limited by star + cap. So all pairs are rebuilt
from filtered_base, independent of MAX_FANOUT/STAR_THRESHOLD: one run serves
every config.

### Steps
- **Step 0 (built)** -- node labels (`afs_ids`, `afs_class` single/multi,
  `split`); split by `xxhash64(SPLIT_SALT, AFS_INDIVIDUAL_ID) % 100 <
  TUNE_PCT` (70/30), so one person never lands in both; a node with several
  AFS ids takes its smallest one's split; pairs only within one split.
  Coverage check: AFS individuals by number of OUR nodes (only those with
  >= 2 produce `agree` pairs). Sanity: matched HEM 89,884,356 / IDFA
  48,713,684 / AAID 46,698,298.
- **Step 1 (built)** -- labeled pairs per via_type within keys of size
  2..1024 (`MAX_PAIR_GROUP_SIZE`); collapsed to one row per (via_type, pair)
  at its smallest group size; corroboration = which via_types link the pair
  (`via_set`, e.g. `liid+tapad`). Summaries **on the tune split only**: by
  via_type; via_type x type pair; via_type x type pair x group size; via_set
  x type pair.
- **Step 2 (not built)** -- chained pairs: matched pairs sharing no key but
  joined through one middle node (e.g. HEM -liid- TTD -tapad- IDFA), by
  source of each step, middle node type, group sizes; moderate sizes only.
  This is the giant-component mechanism and the direct TTD-bridge test.
- **Step 3 (not built)** -- score any built graph on the **holdout** split:
  recall (% same-person pairs in one component) and false-merge rate (% strong
  different-person pairs in one component), alongside singletons (fanout
  sweep) and targetability. Replaces the component-validation section briefly
  added to the analysis notebook on 2026-10-29 (removed).

### What the results feed (tuning levers)
1. Per-via_type caps instead of one MAX_FANOUT (largest size where agreement
   stays above a target; singleton cost from §11 sweep).
2. Type-pair rules (e.g. HEM-IDFA from tapad trusted to larger sizes than
   HEM-HEM); also star hub choice.
3. Edge weights = estimated agreement for (via_type, type pair, size,
   corroboration); then threshold edges before CC, or weighted community
   detection (Leiden) inside the giant.
4. Chain limits from Step 2 (e.g. no merges bridged through TTD) -- the
   long-pending TTD-specific fix.
5. Every candidate graph checked with Step 3 on holdout before adoption.

### Deferred
- Household (`AFS_HHID`): 3-way agree / same household / different household.
- liid self-agreement: Affinity's HEM links may come from LiveIntent
  (crosswalk `Vendor` column, e.g. `liveintent`), inflating liid. Check by
  re-scoring liid against non-liveintent crosswalk rows only. Main analysis
  doesn't need `Vendor`: our via_type comes from filtered_base.
- `AFS_INDID` vs `AFS_INDIVIDUAL_ID` meaning unconfirmed; we use the latter.

### Notebook: `IDGraph_Edge_Labels_Databricks.py`
Reads `{GRAPH_ROOT}/build_output/{via}_filtered_base|_fanout` (GRAPH_ROOT =
IDGraph5 by default; IDGraph4 identical), `IDGraph3/build_output/node_types`,
crosswalk refresh 20261008. Writes everything under
`{GRAPH_ROOT}/edge_labels/`: `cw_nodes`, `node_labels`, `node_label_summary`,
`afs_graph_coverage`, `labeled_members_{via}`, `labeled_pairs_{via}`,
`pairs_by_via`, `pair_corroboration`, `agreement_by_via_type_pair_size`,
`agreement_by_corroboration`. Every join is inside `@stage_dataframe`, each
via_type staged separately (lesson from the §11 indeterminate-stage abort),
so a crash resumes from the last finished stage. Standard Spark config block
at the top (shuffle.partitions 20000, AQE + coalesce + skew join, Delta
optimizeWrite). Verified end-to-end on toy data with local Spark
(2026-10-30); not yet run on Databricks.
**Never change `SPLIT_SALT`/`TUNE_PCT` after first results are seen.**

**Crosswalk working copy (2026-10-30)**: both notebooks that read the
crosswalk (`IDGraph_CC_Analysis_Databricks.py`, `IDGraph_Edge_Labels_Databricks.py`)
now read the user's copy `s3://data-science-research/ravi/afs_crosswalk_20261008`.
The prod/original path
(`s3://data-science-research/affinity_matching/DCR/refresh/{AFFINITY_RDATE}/crosswalk/all_id_to_afs_id`)
is kept commented directly below in each, to switch back for prod. Results
recorded above (§10 match rates, targetability) were produced from the
original path.

## 13. Edge-label results, Step 1, tune split (2026-10-30)

First Databricks run of `IDGraph_Edge_Labels_Databricks.py` (IDGraph5
build_output; group size = smallest shared key's n_distinct). Raw tables:
`results/idgraph_edge_labels_by_via_type_pair_size_tune.csv`,
`results/idgraph_edge_labels_corroboration_tune.csv` (per-via and
per-type-pair totals are sums of the size table; they match the printout).
"agree %" below = agree / (agree + strong_disagree). It is a lower bound on
precision (Affinity misses links too); compare cells relative to each other.

**No id5 rows at all.** id5 produced no labeled pairs. Not yet explained:
check `labeled_members_id5` / `labeled_pairs_id5` counts.

| via | pairs | agree % |
|---|---|---|
| liid | 893M | 2.2 |
| tapad | 84M | 42.1 |

**liid is good at small sizes and noise at large ones.** 97% of liid pairs
come from keys of size 49-128, where agreement is <1-7%. At size <=16:
HEM-IDFA ~62%, AAID-HEM ~53%, AAID-AAID 37-57%, IDFA-IDFA 33-38%,
AAID-IDFA ~23%. Steep drop from 17 onwards (HEM-IDFA 52 -> 39 -> 22 -> 7%
across 17-24 / 25-32 / 33-48 / 49-64). liid never produces HEM-HEM pairs
(one HEM per liid).

**tapad decays slowly, cliff at 129.** HEM-HEM strongest (77% at size 2-4,
still 42% at 65-128). IDFA-IDFA ~40-44% flat from 13 to 128. AAID-IDFA
(cross-OS) weakest, ~21% at every size. All type pairs collapse at 129+.

Cumulative share by cap (pairs kept / agrees kept / agree % of kept):

| cap | liid | tapad |
|---|---|---|
| 16 | 0.4% / 6% / 40.6 | 32% / 39% / 52.4 |
| 32 | 2.9% / 30% / 24.0 | 69% / 75% / 46.4 |
| 64 | 58% / 82% / 3.2 | 95% / 97% / 43.1 |
| 128 | 97% / 99% / 2.3 | ~100% / 100% / 42.1 |

**Corroboration is the strongest signal.** Pairs linked by both liid and
tapad: 60-75% agree across all type pairs (AAID-AAID 72.8, IDFA-IDFA 74.9,
HEM-IDFA 70.3), vs liid-only 1-12% and tapad-only 18-61%. Volume is small
(~2.9M pairs).

**Answers to the earlier questions:**
- HEM-IDFA vs HEM-HEM: depends on via. In tapad HEM-HEM (61%) beats
  HEM-IDFA (31%). In liid, HEM-IDFA is the best pair; there is no HEM-HEM.
- HEM(liid) vs HEM(tapad), same size: liid HEM-IDFA at <=16 is ~62% vs
  tapad 34-54%; liid AAID-HEM ~53% vs tapad 37-56%. Comparable or better
  for liid at small sizes; much worse at large sizes.
- Caveat: liid agreement may be inflated by LiveIntent-sourced crosswalk
  rows (Vendor check still deferred).

**Implications (candidate levers, to verify with Step 3 holdout):**
1. Per-via caps instead of one MAX_FANOUT: liid ~16 (maybe 24), tapad
   ~64-128. IDGraph5's global 16 is right for liid but throws away ~60% of
   tapad's agreeing pairs; raising tapad's cap should cut singletons at little
   precision cost (§11: median node's smallest group ~16).
2. Down-weight or drop tapad AAID-IDFA (cross-OS, ~21%: household/shared?).
3. Corroborated (liid+tapad) pairs deserve the highest weight.

## 14. Component quality vs Affinity: design for notebooks A + B (agreed 2026-11-04)

Simpler, component-level follow-up to §12-13 (pairs explain *why*; this
scores *outcomes*). **Notebook A built 2026-11-04** (`python-databricks/IDGraph/IDGraph_Component_Quality_Databricks.py`),
verified on a toy graph with local Spark, not yet run on Databricks.
Inputs: `IDGraph5/build_output/{via}_filtered_base|_fanout` (cap-independent;
identical in IDGraph4), `{GRAPH_ROOT}/cc_output/result`,
`IDGraph5/edge_labels/node_labels`. Config `MAX_FANOUT` is a per-source dict
matching the scored build. Outputs by dependency:
- `s3://data-science-research/ravi/IDGraph_common/component_quality/` --
  `node_key_sizes_{via}` (distinct node, group size, denylisted) and
  `node_via_groups` (one row per node: per source, sorted non-denylisted group
  sizes + deny flag). Depends only on filtered_base + DENYLIST: reused by every
  graph. (Was three per-source tables `node_via_groups_{via}` before 2026-11-05.)
- `{GRAPH_ROOT}/component_quality/graph/` -- `node_sources` (caps applied:
  source_set, raw_source_set, singleton_reasons, dropped sizes), `nodes`,
  `component_structure`, `component_tokens`, `singletons`. Shared by tune/holdout.
- `{GRAPH_ROOT}/component_quality/{SCORE_SPLIT}/` -- `matched_nodes`,
  `component_afs`, `person_spread`, `component_matches`, `component_summary`,
  `breakdown_*`, `person_split_summary`.
No pairs tables are read: "linked by source v" = has a non-denylisted key of
size 2..cap, which is how the build makes pairs; two consistency checks
(expected 0) catch a cap/denylist mismatch.
**Notebook B built 2026-11-04** (`python-databricks/IDGraph/IDGraph_Component_Quality_Models_Databricks.py`),
verified end-to-end on a synthetic graph (4k components + 4k singletons, planted
signals recovered: liid tokens ~35% over-merged vs tapad ~16%; tapad-dropped
singletons ~40% incomplete vs alone ~10%); not yet run on Databricks. Needs A run
on BOTH splits. Outputs under `{GRAPH_ROOT}/component_quality/models/`: features,
labels_{split}_{target}, all_tokens, lookup_rates_*, nb_token_counts_*,
nb_token_rates_*, nb_scores_*, model_inputs_*, train_rows_*, fitted_{model}_{target}
(saved Spark ML pipelines), scores_{target} (p_lookup, p_lr, p_nb_sum, p_nb_mean
for every component), eval_hist_{target}. Models: lookup (4 fallback levels,
LOOKUP_MIN_CELL=100), nb_sum / nb_mean (token log-odds sum / node-weighted mean,
each calibrated by a 2-input LR with log2 size), lr (size, source shares, ID-type
shares, group sizes, singleton reasons; trained on LR_TRAIN_FRACTION=0.1 sample).
Evaluation: holdout AUC overall + within size strata, calibration by 10% band.
Singleton tokens: `singleton[<reasons>]:<type>` + `dropped_size=<bucket>:DROPPED_SIZE`.

**Caveat found in testing -- over-merge depends on split size**: class 2 needs two
different people from the same split, so holdout (30% of people) sees fewer
over-merges than tune (70%): synthetic 21% vs 9% of judgeable components. AUC is
comparable across splits; over-merge probabilities/calibration are not (read as
"visible with 70% of people"). Incomplete is unaffected (a person's IDs are all in
one split). Compare graphs only on the same split. Every join staged; standard config block;
Affinity used only to label/evaluate, never to split or merge a specific
component (§ Affinity = labels only).

### Definitions (agreed)
- **Class** per component (singletons included): join its nodes to the
  crosswalk, count distinct `AFS_INDIVIDUAL_ID`s. **0** = none matched,
  **1** = exactly one, **2** = more than one. Unmatched nodes (TTD, cookies)
  don't count against a match. A node mapping to 2 AFS ids just yields 2 -> class 2.
- **Over-merged** (component flag) = class 2.
- **Incomplete** (component flag) = some AFS person in this component also has
  IDs in another component.
- **Judgeable** = >= 2 matched IDs (class 2 was possible).
- **% over-merged** = over-merged / (class 1 + class 2) components; also an
  ID-weighted version.
- **% people split** = AFS people whose matched IDs fall in 2+ of our
  components / AFS people with 2+ IDs in our graph. Headline under-merge
  number; the incomplete flag carries it into per-component breakdowns.
- Percentages are flags counted over a group of components (whole graph or a
  breakdown cell); per component there are only flags.

### Notebook A -- foundation (`IDGraph_Component_Quality_Databricks.py`)
Inputs: GRAPH_ROOT (IDGraph5 default, any build) + its MAX_FANOUT; build
`via_keys`, `{via}_filtered_base`, `{via}_fanout`, `cc_output/result`;
`node_labels` from edge labels (graph-independent).
`SCORE_SPLIT = "tune"`: only AFS people in that split count as matches (others
treated as unmatched); `"holdout"` writes a separate output dir for final scoring.

Per component: class, over_merged, incomplete, judgeable, size, n matched IDs,
n AFS people, sources (via_types whose links built it), ID types (HEM only /
MAID only / HEM+MAID / neither; MAID = IDFA or AAID), largest group size per
source.

Per node token, stored as counts per component: **token = source set x ID
type** (e.g. `liid+tapad:HEM`, `tapad:TTD`), source set = sources whose links
include that node *in this component*. One token per node (no double counting
across sources), all ID types.

Singletons: source set from raw source data (`{via}_filtered_base`) + why
alone per source: alone in group / dropped by cap (+ dropped group size) /
denylisted. Every node comes from some source, so singletons always have one.

Per AFS person (with 2+ IDs in our graph): together vs split.

Tables: breakdowns by size, sources, ID types, sources x size (class shares,
% over-merged, % incomplete); singletons by source x reason; headline
% over-merged (component- and ID-weighted) and % people split.

### Notebook B -- models (`IDGraph_Component_Quality_Models_Databricks.py`)
Reads A's outputs so several models are compared on one foundation.
Two binary targets:
- over-merged: trains on judgeable components only when
  `OVERMERGE_TRAIN_JUDGEABLE_ONLY = True` (default; a component with 1 matched
  ID can never be class 2 and would teach "less Affinity data = good").
- incomplete: components with >= 1 matched ID (mainly singletons).

Models:
1. Lookup baseline: cell rate by sources x ID types x size bucket, thin cells
   fall back to coarser.
2. Bayesian naive Bayes: token rate =
   `(own over + PRIOR_STRENGTH * type_rate) / (own total + PRIOR_STRENGTH)`,
   type_rate = pooled empirical rate of the token's ID type (dominated by the
   biggest source automatically); unknown type -> global rate.
   `PRIOR_STRENGTH = 100`; optional beta-binomial fit. A token never seen
   (e.g. `id5+liid+tapad:AAID` = 0) sits at its type rate until data arrives.
   "most reliable source" mode dropped -- the prior covers it.
   Anti-saturation (a 500-node component would otherwise go to 0%/100%):
   token shares + size as a separate input, then calibration.
3. Logistic regression: log(size), source shares, ID-type shares, largest group
   size per source, singleton reason.
Evaluation: train tune, test holdout (A's holdout output): AUC, calibration
by 10% band, lift over the lookup baseline. Outputs: P(over-merged) and
P(incomplete) for every component, token rate table, model comparison.
TTD's effect IS learnable (TTD nodes sit in judged components) but scores for
TTD-only components are extrapolation.

### Use
- Compare graphs: run A on IDGraph4 / IDGraph5 / per-source-cap build; compare
  headline numbers.
- Break up clusters: what predicts high P(over-merged) -> stricter rules.
- Re-link singletons: high P(incomplete) + "dropped by cap" reasons -> which
  groups to re-add (e.g. tapad 17-64).
- Rules use only our own data; confirmed on holdout.

**2026-11-04 first Databricks runs of notebook A -- two fixes:**
1. `staging_df.check_if_dataframe_exists` returned True for missing paths on
   Spark Connect (job cluster 18.x, DATA_SECURITY_MODE_AUTO): reads are lazy, so
   every stage was skipped. Fixed by touching `.schema` (bf4fe2a).
2. 8 x rd-fleet.xlarge (~150GB local disk each, elastic disk off) ran out of
   local disk at `node_sources` (shuffle + dbio disk cache). Added
   `in_slice` / `stage_sliced` to staging_df.py: heavy steps run in N_SLICES
   passes by node/component hash, each slice staged at `{path}/slice=<i>`.
   Config `SLICE_HEAVY_STEPS = True`, `N_SLICES = 8` in A and B; disk cache
   disabled in both. Sliced in A: node_sources, nodes, component_structure,
   component_tokens, matched_nodes, component_summary. In B: features,
   nb_token_counts (+ total), nb_scores, model_inputs, train_rows, eval_hist
   (+ total); lookup_rates now built from train_rows. Sliced vs unsliced
   identical on synthetic data. Job: A(tune) -> A(holdout, widget
   SCORE_SPLIT=holdout) -> B.

**2026-11-05 one node_id shuffle instead of two:** the common step used to group
by node once per source (3 tables), then `node_sources` unioned them and grouped
by node again -- a full 4.9B-row shuffle repeated for every graph. Now the common
step unions the three `base x fanout` joins and groups by node once
(`node_via_groups`, wide: `group_sizes_{via}`, `any_denylisted_{via}`; sliced),
and `node_sources` applies the caps row by row with no shuffle (not sliced).
Old vs new identical on synthetic data (node_sources row for row, all A+B
outputs). Delete `IDGraph_common/.../node_via_groups_{via}` (unused) and
`IDGraph5/component_quality/graph/node_sources` (partial slices from the failed
run) before rerunning.

Same day, after review of the joins: `component_tokens` is now the only group-by
over all nodes (by component+token, also carrying component_size, type_group,
unlinked, max_group_size_{via}); `component_structure` rolls that up by
component -- one 4.9B-row shuffle instead of two. Extra token columns are
ignored by B (it selects component/token/n_nodes). `SLICE_HEAVY_STEPS` now
defaults to False in A and B: run with elastic disk on the job cluster (slicing
re-read and re-shuffled `fanout` in every slice). Old vs new identical on
synthetic data, sliced and unsliced (graph tables row for row, all printed A+B
outputs). Still open: replace `filtered_base x fanout` by a count over key if
`n_distinct` == filtered_base rows per key (check on Databricks first); broadcast
hints for matched_nodes / component_summary if the Spark UI shows sort-merge
joins with a small side.

**2026-11-09 common step split in two.** Runs: FetchFailed twice at the merged
common step (lost executors on 8 x xlarge; moved workers to on-demand, shuffle
retry confs, elastic disk), then a sliced run of it was killed after 4+ hours --
each slice re-read and re-shuffled the full `fanout` (~1B keys per source for
id5/tapad); only `base` was cut to 1/N. Now: `node_key_sizes_{via}` (per source,
unsliced: filtered_base x fanout -> distinct node_id, size, is_deny), then
`node_via_groups` (union of those narrow tables, group by node; sliced only if
SLICE_HEAVY_STEPS, and slices re-read only the narrow tables). Count-per-key
instead of the fanout join was rejected: equivalent by construction (fanout =
countDistinct(node_id) per key over the same non-null base rows that
filtered_base dedups), but a window over the denylisted tapad key (millions of
nodes) can't be split by AQE, whereas the skew join can. Identical outputs on
synthetic data, sliced and unsliced.

**2026-11-09 per-ID-type visibility in A.** TTD/ID5_UID/ST were only visible as
"neither/other" in A's tables (B sees them through tokens). Added per component
`n_type_{T}` for ID_TYPES = HEM, IDFA, AAID, TTD, ID5_UID, ST and `type_set`
(sorted types present, like `sources`); new breakdowns `by_type_set`,
`by_type_set_size`, and `breakdown_has_type_size` (with vs without each type, by
size -- one explode pass). TTD itself never matches Affinity: its effect is
learned only from components that also hold matched HEM/MAID nodes; TTD-only
components and TTD singletons are always class 0 (prediction only), and the
with/without comparison is associative, not causal. No extra shuffle;
existing outputs unchanged on synthetic data.

Also added `breakdown_source_group_size`: non-singletons by each linking source's
`max_group_size_{via}` bucket (GROUP_SIZE_BOUNDS 2..128) x component size, plus a
printed version collapsed over size -- the per-source cap question straight from
observed labels. The `_size` fields are per node (largest in-cap group that
linked it / smallest dropped group), maxed per component -- not per node type.

**2026-11-09 SAMPLE_PCT switch (A and B).** Widget, default 100; one job-level
parameter sets it for all three tasks. Keeps components with
pmod(xxhash64("sample", component), 100) < SAMPLE_PCT (salted so it doesn't
align with in_slice). Not sampled (shared with the full run): common tables,
node_sources, and matched_nodes..component_matches (`incomplete` needs all of a
person's components -- sampling them would undercount it). Sampled outputs
(nodes, tokens, structure, singletons, component_summary, breakdowns, B models)
go to `{GRAPH_ROOT}/component_quality_sample<pct>/`. The common step still runs
in full on the first run (cheap to reuse; sampling it needs a full shuffle anyway).
100% identical to before; 30% sample ran end to end on synthetic data.

## 2026-11-09: first component-quality run on IDGraph5 (15% sample)
- The full job ran end to end with SAMPLE_PCT=15. Tables and findings are in
  `results/idgraph5_component_quality_sample15_2026-11-09.md`.
- Main issue: class 2 is mostly label noise. 44% of matched singletons are a single
  node that maps to 2+ AFS persons (59% of MAID singletons).
- The giant component (697M nodes) holds 91% of matched-component IDs and dominates
  the node-weighted NB token rates.
- B's overall over_merged AUC of 0.88 is inflated by judgeable singletons, which are
  all positive. Within size strata, AUC is 0.47-0.74.
- Next: (a) count only single-person nodes when computing n_afs, and report
  multi-person nodes separately; (b) weight NB counts by component, or exclude the
  giant; (c) report B's AUC excluding singletons and the giant.

## 2026-11-10: label and model fixes after the 15% run
- **A, labels:** only single-person nodes (one AFS id) count toward the class,
  `incomplete` and `person_spread`. Nodes mapping to 2+ AFS people are counted
  (`n_multi_afs`, `pct_multi_afs_nodes`) but ignored as labels.
  - `judgeable` = 2+ single-person nodes, so singletons can no longer be class 2.
  - Components matched only through multi-person nodes are class 0
    (`n_multi_afs_only`).
  - The new tables are `*_single_afs` under SPLIT_PATH. The old component_afs /
    person_spread / component_matches folders can be deleted.
- **A, headline:** adds % over-merged (IDs) excluding giant components
  (>= GIANT_MIN_SIZE = 100,001) and the share of multi-person matched nodes.
- **B, NB:** token counts are per component (each labelled component counts once
  per token), no longer per node. The giant can't swamp token rates any more.
- **B, AUC:** adds a "2+" row (all non-singletons).
- Synthetic check: with no multi-person nodes, A's output is identical and B's
  lookup/LR are identical (only NB moves). With 30% multi-person nodes injected,
  the runs complete and there are no over-merged singletons.

## 2026-11-10 (later): what the corrected labels say
- After the split correction (observed odds = true odds x split share), tune and
  holdout agree: about 38% of judgeable 2-node components and 63% of all judgeable
  components hold 2+ AFS people. A lot of this is probably household linking, so
  the target needs a decision: person-level or household-level identity?
- tapad is the only source whose over-merge rate rises with its largest group
  size at fixed component size, so the cap evidence is for tapad at about 6-8.
  liid and id5 are flat up to 16.
- TTD / ID5_UID / ST don't raise over-merge at fixed size; they grow components.
- Notebook A now prints only the key tables. by_type_set, by_type_set_size and the
  singleton breakdown stay on S3.
- Correction: tapad's group-size effect is clear only for 5-8-node components and
  absent from 17 nodes up. Sources look similar at a fixed size on the judgeable
  base. Size is the signal, so prefer rules that limit component growth (the giant
  split) over a tapad cap alone. Report: `reports/idgraph5_component_quality_report.html`.

## 15. Healthy components, the link-class ladder and the purity model (2026-11-12 to 11-17)

Goal question: which node type + source make healthy components (neither over- nor under-merged),
judged by Affinity. Affinity is used for labels and evaluation only. Shared write-up (Claude doc):
https://claude.ai/artifact/1PwFmSBdb7x7VSeTE4H7Vu. Numbers: `results/idgraph5_component_quality_sample15_2026-11-09.md`.

**Findings (15% sample of IDGraph5)**
- Per link: pairs seen in 2+ sources are the same Affinity person far more often (liid+tapad
  74.6% tune vs tapad 58.7%, liid 54.7%; +26..43 points within a type pair over tapad-only).
  Weakest single-source class: AAID-IDFA (35-36%).
- Per component (notebook A token/pair tables): at a fixed size, healthy lift 0.78-1.13 only;
  contents add little beyond size. Notebook B (node + two-source pair counts, healthy target):
  holdout AUC 0.59-0.67, no better than size.
- Dropped singletons (A, new cell): of 4.68M incomplete ones, 56% have their Affinity person in a
  component holding the rest of their oversized group, 34% in the one with most co-members.

**Link-class ladder** (`python-databricks/IDGraph/IDGraph_Ladder_Databricks.py`, output
`s3://.../IDGraph5_ladder/sample15/`). V1 = 2+ source links; V2 += single-source classes with a
pair-level same-person rate >= 60% (tapad HEM-HEM, liid HEM-IDFA, tapad IDFA-IDFA); V3 += 50-60%
(liid IDFA-IDFA, liid AAID-HEM); V4 += the other 6 rated classes; V5 = everything (today). Components
recomputed inside the sampled components (dropping links only splits); V5 reproduces A exactly.
- Scale: nodes in multi-node components V1 3%, V2 17%, V4 30%, V5 100%.
- Compared at the same number of labelled nodes (2), % pure tune/holdout: V1 70/82, V2 61/78,
  V3 60/77, V4 53/71, V5 50/67. By component size the order looked reversed: detection bias
  (no TTD/ID5/ST links -> more labelled nodes per component of a given size).
- V2 = best balance so far; whole graph (est.): 30% of today's multi-node components, 1.49B more
  unlinked nodes.

**Purity model** (`IDGraph_Ladder_Purity_Databricks.py`; write-up `reports/ladder_purity_model.md`).
Naive Bayes using only notebook A's tune rates at the component's size bucket: size prior,
component-level link-class rates (pair table), node-token rates (token table), lift fallback for
thin cells. Links as the sources provided them: n - 1 links per component, best-rated first; a pair
from 2 sources = one link. Scores p_raw, p_pure (size-calibrated), p_best, p_worst.
- Run 2026-11-17: mean p_pure V1 .675, V2 .641, V3 .638, V4 .606, V5 .611; holdout AUC .64; no
  component above 0.70 -> mostly the size prior. Holdout calibration ~0.15 low (split effect).
- Caveats: rates from today's graph (V5) applied to V1-V4; the ladder used pair-level rates, the
  model component-level rates (different measures, documented).

**Open / next**
- Incomplete (reattach) model for unlinked nodes: designed, set aside (node-to-component
  candidates from oversized keys).
- Split V5 into TTD / ID5_UID / ST steps (later).
- Possibly rebuild the ladder on component-level link scores.
- Person vs household question for "over-merged" (unresolved).

## 16. Quality vs scale on fixed denominators (2026-12-01)

**Terms (renamed 2026-12-01):** *homogeneous* (was pure) = one Affinity person among the labelled nodes;
*exact* (was healthy) = homogeneous and holding all that person's labelled nodes; *mixed* (was over-merged) =
2+ Affinity persons; *fragmented* (was split / incomplete) = a person spread over 2+ components; *unverifiable*
(was can't tell) = fewer than 2 labelled nodes. Scores: P(homogeneous) (stored as `p_pure`), P(exact).


Purity notebook sections 5-6 (commits 4ef3fd9, 35d7d25, fdb6a53, 91bbe1b). Numbers: last section of
`results/idgraph5_component_quality_sample15_2026-11-09.md`.
- **Definitions.**
  - Homogeneous = component with exactly 2 labelled nodes, one Affinity person.
  - Exact = homogeneous and complete: no person in it has nodes elsewhere.
  - Both count components, so the denominator changes by version.
  - For the trade-off we fixed the denominator: 154,630 tune / 66,112 holdout Affinity persons with 2+ labelled nodes, all components in the sample.
  - Per person: assembled (one component, no one else), merged (shares a component), split (neither).
  - Pairwise precision / recall over labelled nodes, evaluation only.
- **Result (tune).**

  | | V2 | V4 | V5 |
  |---|---|---|---|
  | assembled | 62.5 | 68.2 | 65.9 |
  | merged | 16.0 | 23.7 | 28.2 |
  | split | 21.5 | 8.1 | 6.0 |
  | F1 | 60.3 | 63.8 | 59.7 |

  - Holdout is higher but has the same order.
  - V4 beats V5 on every people measure except fragmented. V2 vs V4 = mixing vs fragmenting.
  - V1 links almost no one: 0.1% assembled.
  - Per component, V2 is still best (exact 18.5 vs 15.2 for V4).
- **Score filter rejected.** Top of V5 by p_pure at V2's coverage: purer components, but 4.8% of people assembled vs 62.5% for V2. Dissolving components splits people.
  - p_pure is a flag, not a filter: AUC 0.64 for homogeneous, 0.56 for exact.
- **Caveat.** The population needs every component in the 15% sample, which understates split.
- **Next (superseded below).** The people view is kept as backup.

**Decision unit = components (2026-12-01, commit 1f319e5).**
- The user cares about components. A mixed component (2+ Affinity persons) costs more than a homogeneous one gains.
- Denominator = V5's 46.5M multi-node components.
- Tune, % of V5 components:

  | | homogeneous | mixed | mixed share |
  |---|---|---|---|
  | V2 | 0.71 | 0.47 | 40% |
  | V4 | 0.81 | 0.80 | 50% |
  | V5 | 0.78 | 0.92 | 54% |

  - V2 keeps 91% of V5's homogeneous components and 51% of its mixed ones.
  - Exact share agrees: V2 17.7, V5 12.9.
- **AUC.** Holdout AUC of p_pure on 2+ labelled nodes: 0.56 to 0.66 by version (0.64 overall); exact 0.57.
- **Top of V5 at V2's quality.** It keeps 85% of components and 55% of nodes, but 99.4% of it can't be judged (mostly TTD / ID5_UID / ST).
- **Recommendation.** V2, whose quality is verified. A scored V5 offers more scale only on unverifiable components.
- **Next.** Split V5 into TTD / ID5_UID / ST steps to see which unlabelled class carries that scale.

**Rebase + sweep (2026-12-01).** Judged / homogeneous / mixed are now % of V5's judged components (V5 = 100).
Tune: V2 69.5 judged, 41.7 homogeneous, 27.8 mixed (net +13.9); V4 95.3 / 48.0 / 47.2 (+0.8); V5 100 / 46.0 / 54.0 (-8.1).
The "top 85%" is the crossing point, the last score cut-off (0.534) where V5 is as clean as V2. A full cut-off sweep
plus crossings (as clean as V2; max net) was added to the notebook; numbers follow from the next run.

## 17. V5 cut by P(homogeneous) vs V2, on a component-level split (2026-12-02)

**Question.** As the graph tightens from V5 to V1, components are lost and quality is gained. Does keeping only the top of V5 by P(homogeneous) give more expected homogeneous components than V2?

**Method.**
- Components are split in half by V5 component (hash of `fit-eval-v1` + component id); V1–V4 inherit the half.
- Link and node rates and both calibrations are fit on the fit half. Every number below is on the eval half (23.26M V5 components).
- Expected homogeneous = sum of P(homogeneous) over every component, labelled or not. Expected mixed = sum of (1 − P).

**Calibration on the eval half (judged = 2+ labelled nodes).**

| | predicted homogeneous | actual homogeneous | AUC |
|---|---|---|---|
| V2 | 0.527 | 0.511 | 0.615 |
| V4 | 0.457 | 0.415 | 0.618 |
| V5 | 0.385 | 0.377 | 0.647 |
| all, 2 labelled | 0.479 | 0.479 | 0.618 |
| all, 3+ labelled | 0.426 | 0.356 | 0.662 |

Summing P is fair at 2 labelled nodes. At 3+ it runs about 0.07 high, so expected homogeneous for larger components is a little optimistic.

**Decision table (eval half; counts in millions).**

| option | cut | comps (% V5) | comps | E[homogeneous] | E[mixed] | mean P | x V2 (E[homogeneous]) |
|---|---|---|---|---|---|---|---|
| V2 whole | – | 30.2 | 7.01 | 3.93 | 3.09 | 0.560 | 1.00 |
| **V5, same mean P as V2** | **0.464** | **82.1** | **19.09** | **10.69** | **8.40** | **0.560** | **2.72** |
| V5, same E[mixed] as V2 | 0.592 | 34.3 | 7.97 | 4.89 | 3.08 | 0.613 | 1.24 |
| V5, max value c=1 | 0.500 | 69.6 | 16.20 | 9.29 | 6.91 | 0.573 | 2.37 |
| V5 whole | – | 100 | 23.26 | 12.32 | 10.94 | 0.530 | 3.14 |

**Reading.**
- At V2's mean P, V5 keeps 82% of its components and gives 2.7x V2's expected homogeneous components. Expected mixed also rises 2.7x, because the homogeneous-to-mixed ratio is held at V2's.
  - On the 153K kept components that Affinity can judge, 52.5% are homogeneous (V2: 51.1%).
- With no more expected mixed than V2 (cut 0.592), V5 still gives 1.24x V2's expected homogeneous, from 1.14x the components.
- Value = E[homogeneous] − c × E[mixed]:
  - c = 1: best cut 0.50; value 2.38M vs V2's 0.84M.
  - c = 2 or 3: every option is negative, V2 included. The top P is about 0.62, below the break-even of c/(1+c) = 0.67 or 0.75.
- Caveat: about 99% of V5 components have fewer than 2 labelled nodes (mostly TTD / ID5_UID / ST). Their P is the model's extrapolation from labelled components of the same size and link classes.

**Where V5 beats V2 on both counts.** V5 has more expected homogeneous components *and* fewer expected mixed ones than V2 only for cut-offs 0.593 to 0.614.
- The best of these is 0.593: 7.97M components, 4.89M expected homogeneous, 3.08M expected mixed.
- Every component it keeps is a pair (2.00 nodes per component), so the gain over V2 comes from V5's highest-scoring pairs.

| version (whole, eval) | comps (M) | E[homogeneous] | E[mixed] | mean P | value c=1 |
|---|---|---|---|---|---|
| V1 | 1.60 | 0.95 | 0.65 | 0.595 | 0.30 |
| V2 | 7.01 | 3.93 | 3.09 | 0.560 | 0.84 |
| V3 | 7.03 | 3.91 | 3.11 | 0.557 | 0.80 |
| V4 | 8.69 | 4.56 | 4.13 | 0.525 | 0.43 |
| V5 | 23.26 | 12.32 | 10.94 | 0.530 | 1.37 |

c = how many homogeneous components one mixed component wipes out. A component is worth keeping only if P > c/(1+c).

## 18. What the IDGraph5 giant is made of (giant diagnostic, no rules, 2026-12-11)

Notebook: `python-databricks/IDGraph/IDGraph_Giant_Diagnostic_Databricks.py` (sections 2-4, `RULES = {}`).
Key = a source's person ID (id5 `individual_id5`, tapad `individual_id_tapad`, liid `liid`); nodes sharing one are linked. Key size = nodes in that key (capped at 16 in IDGraph5).

**The giant.** One component of 697.2M nodes = 14.2% of the graph's 4,914M nodes.

**Node types: giant vs the rest of the linked graph.**

| type | giant % | rest % |
|---|---|---|
| TTD | 35.9 | 16.4 |
| ID5_UID | 30.1 | 53.6 |
| HEM_MD5 | 11.1 | 9.1 |
| HARDWARE_ANDROID_AD_ID | 10.5 | 11.5 |
| HARDWARE_IDFA | 8.3 | 8.1 |
| ST | 4.1 | 1.3 |

- TTD is 2.2x its share elsewhere, ST 3x; ID5_UID is under-represented.

**No hubs within id5 or tapad.** Every id5 node and every tapad node is in exactly one key of that source. So the giant forms by chaining across sources: a node in an id5 key and a tapad key joins those two groups, another node joins that tapad key to a liid key, and so on.

**liid is the main glue.**
- 27% of the giant's liid nodes are in 2+ liid keys (rest: 15%). 2 keys: 62.7M, 3 keys: 12.1M.
- The top 20 hubs are all MAIDs (IDFA / Android ad ID) in 7-9 liid keys each.
- 57-70% of liid keys of every size are in the giant (id5 7-31%, tapad 8-38%). Even 2-node liid keys: 45.5%.
- liid keys with 9+ nodes of one type: 74% in the giant.

**Key size matters for id5 and tapad.** Share of keys in the giant rises with size: id5 7.1% (2 nodes) to 30.7% (13+); tapad 8.3% to 37.7%.

**HEMs matter little.** id5 keys have no HEMs; liid keys at most 1. Only tapad varies: 18.5% of 0-HEM keys are in the giant vs 32.3% of 4-8-HEM keys.

**Mixed-type id5 keys.** id5 keys with 2 node types: 37.6% in the giant; with 1 type: 4.7%. In the giant, 75.5% of id5 keys have 2 types (rest: 20.1%).

**Most nodes of one type per key.** Keys in the giant skew to more same-type nodes: tapad 5-8 of one type = 38.3% of giant keys vs 28.1% of the rest; liid 32.4% vs 22.3%.

### The 32/10 giant vs the 16/6 giant (section 6, 2026-12-11)

The 32/10 (IDGraph4) giant had 2,326.6M linked nodes. 697M of them are still in the 16/6 giant ("core", 30%); 1,629M fell off when the cap went from 32 to 16 (70%). Memberships counted at the 32 cap.

**Who fell off, by type:** IDFA 82%, Android ad ID 78%, HEM 71%, ID5_UID 68%, ST 63%, TTD 63%. The tighter cap shed MAIDs most; TTD and ST stuck to the giant.

**The keys that bridged core and fell-off ("spans both").** All have 17+ nodes, i.e. exactly the keys the 16 cap removed. Compared with keys wholly in the core:
- Many nodes of one type: 9+ of one type in 100% of id5 bridges, 87% of liid, 60% of tapad (core-only keys: 7%, 16%, 4%).
- liid bridges: 88% hold 1 HEM (core-only: 33%).
- tapad bridges: 42% hold 4-8 HEMs (core-only: 16%).

**liid nodes in 2+ liid keys:** 43% of core liid nodes vs 20% of fell-off ones. Multi-key liid nodes sit in the part of the giant that survived the tighter cap.

**Reading.** The keys that held the bigger giant together were large keys with many nodes of one type, and for tapad many HEMs. That supports the same-type and HEM rules below. The liid multi-key nodes are concentrated in what is left, which supports the liid node rule.

### The stats behind the four kept rules (giant diagnostic sections 3-4, run of 2026-12-21)

Each row: keys (or nodes) with that count, as % of the source's keys in the giant and in the rest, and the share of those keys that are in the giant. A rule is where that share climbs well above the source's baseline (share of all its keys in the giant: id5 13.8%, tapad 23.9%, liid 58.4%).

**HEM < 4 per key** (tapad only; id5 keys have no HEMs, liid keys at most 1)

| tapad HEMs in key | % of giant keys | % of rest keys | % of these keys in giant |
|---|---|---|---|
| 0 | 35.6 | 49.2 | 18.5 |
| 1 | 19.8 | 17.1 | 26.7 |
| 2 | 16.1 | 13.6 | 27.1 |
| 3 | 12.1 | 9.2 | 29.2 |
| 4-8 | 16.2 | 10.7 | 32.3 |
| 9+ | 0.2 | 0.1 | 33.9 |

**ST < 2 per key**

| ST in key | tapad: % giant keys | tapad: % rest | tapad: % in giant | liid: % giant keys | liid: % rest | liid: % in giant |
|---|---|---|---|---|---|---|
| 0 | 78.7 | 92.8 | 21.1 | 62.1 | 64.3 | 57.5 |
| 1 | 18.6 | 6.5 | 47.4 | 26.0 | 27.3 | 57.2 |
| 2 | 2.5 | 0.6 | 55.5 | 7.7 | 5.7 | 65.5 |
| 3 | 0.3 | 0.1 | 57.9 | 2.7 | 1.6 | 70.2 |
| 4+ | 0.0 | 0.0 | 49.7 | 1.5 | 1.0 | 67.7 |

**id5 key: TTD < 2** (for liid, 2+ TTD is normal: 92% of its giant keys and 87% of the rest)

| id5 TTD in key | % of giant keys | % of rest keys | % of these keys in giant |
|---|---|---|---|
| 0 | 24.5 | 79.9 | 4.7 |
| 1 | 50.0 | 14.9 | 35.0 |
| 2 | 16.7 | 3.6 | 42.9 |
| 3 | 5.3 | 1.0 | 46.8 |
| 4+ | 3.5 | 0.7 | 45.7 |

**liid node in < 2 keys** (id5 and tapad nodes are always in exactly 1 key of their source)

| liid keys per node | giant nodes (M) | % of giant's liid nodes | rest nodes (M) | % of rest's liid nodes |
|---|---|---|---|---|
| 1 | 203.4 | 73.1 | 148.1 | 84.7 |
| 2 | 62.7 | 22.5 | 24.1 | 13.8 |
| 3 | 12.1 | 4.4 | 2.6 | 1.5 |
| 4+ | 0.01 | 0.0 | 0.0 | 0.0 |

Then the cost table (each condition alone; below) kept these four and dropped the rest.

### Rules for the combined run (agreed 2026-12-11)

Each rule drops links: a dropped key no longer joins its nodes. A node becomes a singleton only if all its links are dropped. All rules are applied together in **one** connected-components run on the giant (`RULES = {"all rules": ...}`, conditions in `CONDITIONS`).

| # | rule | what it drops | why (from the findings above) |
|---|---|---|---|
| 1 | any type < 4 per key | keys with 4+ nodes of one type | giant keys skew to more same-type nodes (tapad 5-8 of one type: 38% of giant keys vs 28% of the rest); in section 6, 60-100% of the keys that bridged the 32/10 giant's core and fell-off part had 9+ nodes of one type (core-only keys: 4-16%) |
| 2 | HEM < 4 per key | keys with 4+ hashed emails | tapad keys with 4-8 HEMs are 32% in the giant vs 19% with none; 42% of tapad bridges in section 6 had 4-8 HEMs (core-only: 16%). Only affects tapad (id5 has no HEMs, liid at most 1) |
| 3 | key size: tapad < 8, id5 < 12 | tapad keys of 8+ nodes, id5 keys of 12+ | bigger keys are more often in the giant (id5 7% -> 31%, tapad 8% -> 38%). liid left at the build cap of 16: its keys are 57-70% in the giant at every size |
| 4 | liid node in < 2 keys | all liid links of a node in 2+ liid keys | id5 and tapad nodes are always in 1 key; 27% of the giant's liid nodes are in 2+ liid keys (rest: 15%); every top-20 hub is a MAID in 7-9 liid keys; 43% of the 32/10 core's liid nodes vs 20% of the fell-off part. Strict on purpose: no partial keep |
| 5 | TTD < 4 per key | keys with 4+ TTD nodes | liid keys with 4+ TTD: 69% in the giant vs 45-56% with 1-3. Little effect on tapad (4+ no worse than 2-3) |
| 6 | ST < 2 per key | keys with 2+ ST nodes | tapad keys with 2+ ST: 55-58% in the giant vs 47% with 1 and 21% with none (tapad baseline 24%); liid 2-3 ST: 66-70% vs 57% |
| 7 | id5 key: TTD < 2 | id5 keys with 2+ TTD nodes | TTD is the second type in mixed id5 keys (confirmed: 1-type keys = 0-TTD keys). id5 keys with 0 TTD: 4.7% in the giant, 1: 35%, 2+: 43-47% (id5 baseline 14%). Drops 25% of the giant's id5 keys and 5% of the rest |

**Per-type counts per key (section 3, giant vs rest).** Baseline share of keys in the giant: id5 14%, liid 58%, tapad 24%.
- TTD and ST: having any is what marks a key; the big jump is 0 -> 1 (tapad TTD 9% -> 29%, tapad ST 21% -> 47%, id5 TTD 4.7% -> 35%). More beyond 1 adds less.
- IDFA and Android ad ID (AAID): no signal. Keys with 0, 1, 2 or 4+ of either are in the giant at the same rate (liid ~58%, tapad 19-27%).

**Dropped: IDFA < 2 and AAID < 2 per key.** No giant-vs-rest difference by count, yet they would cut 20-25% of all tapad keys, inside and outside the giant.

**Changed: ST < 3 -> ST < 2.** Keys with 3+ ST are 0.3% of the giant's tapad keys, so < 3 did almost nothing.

**Dropped: "node in all 3 sources drops liid".** Proposed from reasoning only (a node in all three sources joins three groups). Not backed by data: the diagnostic never compared giant vs rest by sources per node, and a node confirmed by three sources is arguably better validated, not worse.

**What to watch in the result.** `largest_M` / `n_giants` (is the giant gone), `ordinary_comps_M` (it should break into normal components) and `left_alone_pct` (singletons; rule 4 can strand nodes with no id5 or tapad link: about 75M giant nodes are in 2+ liid keys). `rest_keys_hit_pct` = keys outside the giant the rules would also cut.

**Next.** Run the combined rule; if it kills the giant without many singletons, test which rules can be dropped.

### Result: all 7 rules together (2026-12-14)

One connected-components run on the giant (697.2M nodes) with all 7 rules applied. Converged in 8 rounds.

| largest component | components of 100K+ | ordinary components (2+ nodes) | giant nodes left alone | keys outside the giant hit |
|---|---|---|---|---|
| < 50K nodes | 0 | 31.8M (~117M nodes, ~3.7 each) | 83.2% (~580M) | 42.3% |

**Reading.** The giant is gone, but the rules together are far too strict: most giant nodes lose every link and end up alone (fragmentation), and 42% of keys outside the giant would lose at least one membership. Likely drivers: "any type < 4" (drops ~61% of the giant's tapad keys, ~39% of its id5 keys) and "tapad < 8" (~55% of its tapad keys). Next: a per-condition cost table (each condition alone: keys hit, giant nodes losing all links, keys hit outside the giant), then loosen or drop the worst and rerun.

**Size distribution (all 7 rules).** Largest component left: 36 nodes.

| component size | components | giant nodes | % of giant |
|---|---|---|---|
| 1 (alone) | 580.3M | 580.3M | 83.2 |
| 2 | 10.3M | 20.6M | 3.0 |
| 3 | 9.2M | 27.7M | 4.0 |
| 4 | 4.7M | 18.6M | 2.7 |
| 5-9 | 7.2M | 45.0M | 6.5 |
| 10-99 | 0.4M | 5.0M | 0.7 |

**Each condition on its own** (no connected components; "lose all" = certainly left alone, a floor on the singleton share).

| condition | giant keys hit | giant nodes lose all links | keys hit outside the giant |
|---|---|---|---|
| any type < 4 | 54.9% | 72.3% | 36.7% |
| key size: tapad < 8, id5 < 12 | 20.2% | 34.4% | 13.7% |
| TTD < 4 | 29.0% | 31.5% | 6.8% |
| HEM < 4 | 4.9% | 8.5% | 3.4% |
| liid node in < 2 keys | 38.9% | 7.7% | 5.1% |
| ST < 2 | 5.8% | 6.6% | 1.0% |
| id5 key: TTD < 2 | 7.3% | 6.5% | 3.1% |
| all together | 74.9% | 82.2% | 42.3% |

**Reading.** "Any type < 4" alone does most of the damage: keys with 4+ nodes of one type are common everywhere (giant vs rest was only 38% vs 28% for tapad), so it cuts normal people too. Size caps and TTD < 4 come next. The targeted rules (HEM, liid node, ST, id5 TTD) each strand under 10% and hit at most 5% outside the giant.

**Next run (2026-12-16): one rule set, one connected-components run.**
- **targeted + size caps:** HEM < 4, liid node in < 2 keys, ST < 2, id5 key: TTD < 2, tapad < 8, id5 < 12.
- "Any type < 4" and "TTD < 4" removed (their cost rows above are the record). Added to the cost table only: "liid MAID in < 2 keys" (the liid node rule for MAIDs only) and "tapad key: TTD < 3" (34% of the giant's tapad keys vs 17% outside). No generic TTD row: see below.

**Result: targeted + size caps (run 2026-12-16).** Connected components settled in 12 rounds. The giant is gone: every piece is under 100 nodes. Where the giant's 697M nodes went:

| Component size | Share of giant nodes |
|---|---|
| alone (1) | 57.2% (398M) |
| 2-4 | 10.5% |
| 5-9 | 15.0% |
| 10-99 | 17.3% |

Better than all 7 rules (83% alone) but still too many nodes left with no link. Cost-table rows from this run: "liid MAID in < 2 keys" hits only 2.1% of the giant's keys (vs 38.9% for all liid nodes), so most liid nodes in 2+ liid keys are not MAIDs; keep the general rule. "tapad key: TTD < 3" strands 16% of the giant's nodes; leave it out. The size caps strand the most of the five (34%).

**Next run (2026-12-17): "targeted" (HEM < 4, liid node in < 2 keys, ST < 2, id5 key: TTD < 2) without the size caps.** The giant broke into pieces far below 100K, so there is room to loosen: does it still break without the caps, with fewer nodes left alone?

**Result: targeted (run 2026-12-17).** 18 rounds. The giant still breaks without the size caps, and strands about half as many nodes.

| Rule set | Largest | Pieces 100K+ | Giant nodes left alone | New components (2+ nodes) | Keys outside the giant hit |
|---|---|---|---|---|---|
| **targeted** | **334** | 0 | **31.6%** (220M) | 45.8M | **12.1%** |
| targeted + size caps | 98 | 0 | 57.2% (398M) | 50.7M | 22.7% |

Where the giant's nodes go under "targeted": alone 31.6%, 2-4 6.5%, 5-9 11.6%, 10-99 49.8%, 100-334 0.6%. **Decision: "targeted" is the rule set; the size caps only add cost.** Open question: are the 10-99 node pieces (half the giant) real people or still mixed? Size can't tell. Next: section 5b profiles them (person IDs per source, node type mix: a piece with 2+ person IDs of one source joins people that source kept apart), then the labels (graph eval notebook) judge exact / mixed / fragmented. The 10 largest components are all labelled k:key:id5:...: the label is the smallest key name and "id5" sorts first, so it says nothing about id5.

**Inside the "targeted" pieces (section 5b, run 2026-12-18).** "Bridged" = the piece has 2+ person IDs of one source, e.g. id5 person A and id5 person B joined because a tapad person ID holds nodes of both: id5 kept them apart, tapad or liid joined them.

| Size | Components | ~Share of giant nodes | 2+ id5 IDs | 2+ tapad IDs | 2+ liid IDs |
|---|---|---|---|---|---|
| 2-4 | 16.1M | 6.5% | 0% | 0% | 0% |
| 5-9 | 11.9M | 11.6% | 1% | 1% | 0.3% |
| 10-19 | 11.8M | ~24% | 12% | 9% | 2% |
| 20-49 | 5.4M | ~23% | 52% | 68% | 19% |
| 50-99 | 0.55M | ~5% | 92% | 100% | 67% |
| 100+ | 33K | 0.6% | 100% | 100% | 95% |

Under 20 nodes a piece is almost always one person ID per source (the shape of one person); from 20 up most pieces chain several person IDs of one source. The largest (334 nodes) chains 21 id5 + 22 tapad + 11 liid person IDs. Small pieces are TTD-heavy (60% of nodes); big ones ID5_UID (39%) and MAIDs (25%). Bridging alone does not prove mixing: id5 can split one real person into two person IDs, and then the bridge is right.

**Next: section 5c** judges the pieces with Affinity labels (exact / fragmented / mixed / both, same definitions as the graph eval), split into bridged vs not bridged by size, against IDGraph5 components outside the giant of the same size as the baseline. Done in the diagnostic, not the graph eval notebook: the eval needs the whole graph rewritten as one node table plus new link files; 5c needs only the labelled nodes' components. If bridged pieces are mixed, the next rule targets the bridge nodes; if they are exact, the bridges fix id5/tapad splits and "targeted" stands.

**Result: section 5c, Affinity labels on the "targeted" pieces (run 2026-12-18).** Judged = 2+ labelled nodes (a labelled node = matched by Affinity to exactly one person, the same in tune and holdout). One person (exact + fragmented) / 2+ persons (mixed + both), % of judged pieces:

| Size | Giant, bridged | Giant, not bridged | Rest of IDGraph5 (baseline) |
|---|---|---|---|
| 2-4 | 67 / 33 (55 pieces) | 55 / 45 | 57 / 43 |
| 5-9 | 48 / 52 | 46 / 54 | 46 / 54 |
| 10-19 | 37 / 63 | 37 / 63 | 38 / 62 |
| 20-49 | 23 / 77 | 27 / 73 | 28 / 72 |
| 50-99 | 10 / 90 | - | 11 / 89 |
| 100+ | 4 / 96 | - | 3 / 97 |

Full states (exact / fragmented / mixed / both), e.g. 20-49: bridged 5.9 / 17.0 / 4.1 / 73.0, not bridged 5.8 / 20.7 / 3.1 / 70.4, rest 7.6 / 20.1 / 5.0 / 67.3.

**Reading.** At every size the giant's pieces match components that were never in the giant, bridged or not. So "targeted" does not make worse pieces, and the bridges are not the problem: no rule on bridge nodes. Quality falls with size everywhere (50+ nodes: ~90% "both" in the rest of the graph too), so big components are a whole-graph question, not a giant leftover. ~2M of the 45.8M pieces are judged; the baseline is judged the same way.

**Decision (2026-12-18): "targeted" (HEM < 4, liid node in < 2 keys, ST < 2, id5 key: TTD < 2) is the giant fix.** Cost: 31.6% of the giant's nodes left alone; 12.1% of keys outside the giant hit if applied to the whole graph. Open: apply it in the full build (outside the giant too), and what to do about 20+ node components in general.

**Next (2026-12-18): score the "targeted" pieces with the purity (states) model before the full build.** 5c judges only pieces with 2+ labelled nodes (~2M of 45.8M); the states model gives every piece P(exact / fragmented / mixed / both) from its links and nodes. Steps: (1) run IDGraph_Graph_Eval_Databricks.py on IDGraph5 (defaults) -- fits the states model and scores the IDGraph5 sample (the baseline); (2) section 5d of the diagnostic scores a 15% sample of the pieces (same sample hash as the eval) with that model. Features as in the eval: links = pairs of nodes sharing a kept key, each pair once with all its sources; node tokens; log2 size. Output: expected states by size, pieces vs IDGraph5, with the actual states of the judged pieces next to them as a check.

**Result: purity (states) model on the "targeted" pieces (runs 2026-12-21).**

Graph eval on IDGraph5 (first run; fits the states model): check on judged eval-half components, predicted / actual: exact 10.5 / 10.6, fragmented 27.2 / 27.2, mixed 4.7 / 4.7, both 57.5 / 57.6; calibration bands line up (e.g. P(both) 0.50-0.55 -> 52.7% actual). Full graph, 310.1M components of 2+ nodes: exact 45.2M (14.6%), fragmented 139.0M (44.8%), mixed 10.4M (3.4%), both 115.5M (37.2%).

Section 5d, expected state (model, every sampled piece), exact / fragmented / mixed / both, %:

| Size | targeted pieces | IDGraph5 (eval baseline) |
|---|---|---|
| 2-4 | 16.1 / 47.3 / 3.3 / 33.3 | 16.1 / 48.4 / 3.2 / 32.3 |
| 5-9 | 13.6 / 41.9 / 3.7 / 40.8 | 13.3 / 42.6 / 3.6 / 40.6 |
| 10-19 | 11.2 / 36.2 / 3.9 / 48.8 | 10.9 / 36.5 / 3.8 / 48.8 |
| 20-49 | 8.4 / 27.3 / 4.0 / 60.3 | 8.3 / 27.1 / 4.3 / 60.2 |
| 50-99 | 4.3 / 13.6 / 3.6 / 78.5 | 3.8 / 11.7 / 4.4 / 80.1 |
| 100+ | 1.5 / 4.2 / 2.5 / 91.9 | 0.9 / 2.7 / 3.3 / 93.1 |

All 45.8M pieces: exact 6.0M (13.1%), fragmented 18.4M (40.2%), mixed 1.7M (3.6%), both 19.7M (43.0%); more "both" than IDGraph5 overall only because the pieces are bigger on average. The 220M nodes left alone are not scored. Labels (judged pieces) show one small gap the model does not: 20-49 nodes one person 23% vs 28% baseline.

**Conclusion: the pieces are as good as IDGraph5 at every size. Go ahead with the full build using "targeted".**

**Full build: IDGraph5_targeted (2026-12-21).** New notebook `IDGraph_Build_Targeted_Databricks.py`, not the build notebook (its committed config is the old IDGraph3 32/10, not the 16/6 that made IDGraph5). It reads IDGraph5's per-source filtered_base and fanout (keys of 2-16 nodes, minus the denylist), applies the four "targeted" rules to every membership on the whole graph (key stats counted before any drop), and runs connected components on the kept keys as in the diagnostic (no edges table, no GraphFrames). Outputs under `s3://data-science-research/ravi/IDGraph5_targeted/`: build_output/via_keys (kept memberships), cc_output/result (delta: id, type, component, component_size; every node of node_types, singletons included), a before/after table by component size, and eval_pairs/sample15/pairs_<source> for the graph eval. Toy-checked against a plain union-find of the kept memberships (identical components, sizes and eval pairs). The graph eval notebook now picks NODES_PATH and LINK_PATHS from GRAPH_NAME (IDGraph5 or IDGraph5_targeted). Next: run the build, then the graph eval with GRAPH_NAME = IDGraph5_targeted and MODEL_PATH = IDGraph5's states_model, and compare with IDGraph5 (45.2M exact / 139.0M fragmented / 10.4M mixed / 115.5M both).

**Result: IDGraph5_targeted built and evaluated (2026-12-21).** Build: CC converged in 18 rounds; the giant is gone and the 10 largest components (334, 329, 328, ...) are exactly the diagnostic's, so the two notebooks agree.

Memberships the rules drop, and keys that lose at least one, by source:

| Source | Memberships (M) | Dropped | Keys hit |
|---|---|---|---|
| id5 | 1,043 | 15.8% | 8.0% |
| tapad | 1,235 | 19.1% | 13.2% |
| liid | 569 | 50.4% | 78.0% |

liid takes the hit through "liid node in < 2 keys": most liid keys hold at least one node that is also in another liid key.

Components by size, % of all 4.9B nodes:

| Size | IDGraph5 | IDGraph5_targeted |
|---|---|---|
| alone | 49.2% (2,418M) | 58.9% (2,894M) |
| 2-4 | 10.1% | 11.3% |
| 5-9 | 9.5% | 10.7% |
| 10-19 | 10.0% | 12.2% |
| 20-49 | 5.2% | 6.0% |
| 50-99 | 1.3% | 0.9% |
| 100-999 | 0.5% | 0.08% |
| giant (100K+) | 14.2% | 0 |

Components of 2+ nodes 310M -> 350M. Nodes left alone +476M: ~220M from the giant (as the diagnostic showed), ~256M from components outside it.

Graph eval, IDGraph5's states model on both graphs (one scale). Expected states, components of 2 .. 100K nodes (IDGraph5's numbers exclude the giant):

| | IDGraph5 | IDGraph5_targeted | Change |
|---|---|---|---|
| exact | 45.2M (14.6%) | 51.0M (14.6%) | +5.8M |
| fragmented | 139.0M (44.8%) | 157.5M (45.0%) | +18.5M |
| mixed | 10.4M (3.4%) | 11.6M (3.3%) | +1.2M |
| both | 115.5M (37.2%) | 129.8M (37.1%) | +14.3M |
| all | 310.1M | 350.0M | +39.9M |

Actual states, judged components (labels, not the model), exact / fragmented / mixed / both: IDGraph5 10.6 / 27.2 / 4.7 / 57.6; IDGraph5_targeted 10.5 / 29.7 / 3.8 / 56.0. The model's check on IDGraph5_targeted: predicted 10.9 / 30.6 / 4.1 / 54.4 vs actual 10.5 / 29.7 / 3.8 / 56.0.

**Reading.** Same quality mix as IDGraph5, now covering the 697M nodes that were the giant (45.8M ordinary-quality pieces), and slightly less mixing (mixed 4.7 -> 3.8, both 57.6 -> 56.0). The cost is fragmentation: fragmented 27.2 -> 29.7, because 476M more nodes are alone. Outside the giant the trade is about even: subtracting the giant pieces' 5d scores (approximate: different samples), the rules removed ~5M "both" components there, exact unchanged, for ~256M more nodes alone.

**Option: rules on the giant only.** Built and evaluated 2026-12-28; see the next subsection.

### IDGraph5_targeted_giant: the rules on the giant only (2026-12-28)

**What.** `IDGraph_Build_Targeted_Databricks.py` with `SCOPE = "giant"` (pushed 6e0c173) -> `s3://data-science-research/ravi/IDGraph5_targeted_giant/`. The four rules judge only memberships of nodes in IDGraph5's giant; every other membership is kept. A key's nodes are all in one IDGraph5 component, so a key is wholly in the giant or wholly outside it. Memberships and key / node stats are shared with IDGraph5_targeted. Toy-checked against a plain-Python reference for both scopes.

**Why.** IDGraph5_targeted's rules also cut keys outside the giant, leaving ~256M more nodes alone there. The giant was the problem; this keeps the rest of IDGraph5 as built.

**Build.** Connected components converged in 25 rounds.

| source | memberships dropped | person IDs hit (giant only) | person IDs hit (everywhere) |
|---|---|---|---|
| id5 | 7.2% | 3.5% | 8.0% |
| tapad | 7.0% | 4.5% | 13.2% |
| liid | 36.4% | 55.0% | 78.0% |

- Largest component 865 nodes; no 100K+ components.
- Nodes alone 49.2% -> 53.7% (+220M, all from the giant; everywhere: 58.9%, +476M).
- Components of 2+ nodes 310.1M -> 355.8M (+45.7M = the diagnostic's 45.8M giant pieces). Outside the giant, IDGraph5 is unchanged.

**Graph eval** (IDGraph5's states model; check on judged components: predicted 10.2 / 26.8 / 4.6 / 58.4 vs actual 10.0 / 26.2 / 4.5 / 59.2). Expected states, multi-node components below 100K nodes:

| graph | comps | exact | fragmented | mixed | both | nodes alone |
|---|---|---|---|---|---|---|
| IDGraph5 | 310.1M | 45.2M | 139.0M | 10.4M | 115.5M | 49.2% |
| IDGraph5_targeted (everywhere) | 350.0M | 51.0M | 157.5M | 11.6M | 129.8M | 58.9% |
| IDGraph5_targeted_giant | 355.8M | 51.2M | 157.4M | 12.1M | 135.1M | 53.7% |

Actual states, judged components (exact / fragmented / mixed / both): IDGraph5 10.6 / 27.2 / 4.7 / 57.6; everywhere 10.5 / 29.7 / 3.8 / 56.0; giant only 10.0 / 26.2 / 4.5 / 59.2.

**Reading.**
- Giant only = IDGraph5 with the giant replaced by 45.8M pieces; its state mix stays IDGraph5's.
- Rules everywhere vs giant only, by the model: same expected exact (51.0 vs 51.2M) and fragmented, ~5.8M fewer expected over-merged components (mixed 0.5M + both 5.3M), for 256M more lone nodes and 5.8M fewer components. So the cuts outside the giant mostly remove over-merged components; whether that is worth 256M lone nodes depends on the cost of a mixed component vs a lost link.

**Decision (recommended).** Giant only as the giant fix: it solves the problem set out (the 697M-node giant) without touching the rest of the graph. Mixing outside the giant is a separate, whole-graph question.

### Next idea: rules from link-class rates, and what happens to dropped nodes (discussed 2026-12-28, not built)

**Where the current rules came from.** None of the four rules came from the weighting (purity / states) models. They came from structure: giant vs rest shares of keys by HEM / ST / TTD counts and by keys per liid node, then a cost table. Affinity and the states model were used only afterwards, to check the pieces (5c, 5d) and the graphs.

**Link-class rates as rules.** "Edge weights" = the ladder's same-person rate per link class (source + node type pair), learned on Affinity pairs: 2+ sources 74.6%, tapad HEM-HEM >= 60%, AAID-IDFA 35-36%. The build works on keys (memberships), so the rates must act on memberships:
- Drop a membership when every link the node makes inside the key is in a class rated below a cut-off.
- Protect corroborated links: never drop a membership whose link another source also gives.
- Or score a key from its node-type mix. Not from all pairs in the key: that is nC2 expansion (links count as provided).

Learning class rates from Affinity is "learning the graph", as the ladder did; Affinity never adds or keeps a specific link.

**Worked example (made-up rates).** tapad key T1 = {HEM_a, HEM_b, IDFA_c, AAID_d}. Rates: HEM-HEM 0.62, HEM-IDFA 0.55, HEM-AAID 0.40, IDFA-AAID 0.35. Rule: drop a node if all its links in the key are below 0.45.
- AAID_d: 0.40, 0.40, 0.35, so it is dropped from T1. HEM_a, HEM_b and IDFA_c each have a link of at least 0.55 and stay.
- Rates are judged on the original key, before any drop (like the current rules), so order does not matter.
- Dropping removes one membership, not the node. T1 still links a, b, c. Where d ends up depends on its other kept keys:

| case | d's other keys | result | eval effect |
|---|---|---|---|
| 1 | liid key L7 = {d, c} | same component (T1 was one of two routes) | none |
| 2 | id5 key I3 = {d, x, y}, x and y in another component | d moves to x and y's component; if T1 was d's only bridge, one component splits in two | can fix a merge |
| 3 | none | d is alone | new fragmentation if d's Affinity person is in T1's component; else a mix removed |

These cases can be counted before any build: for each dropped membership, does the node keep another key, and does it lead to the same component?

**Blending with the structural rules.**
1. Structural rules on the giant only (IDGraph5_targeted_giant). They target hubs and bridges, which class rates cannot see: a MAID in 9 liid keys can have well-rated links in each key and still glue 9 people together.
2. Class-rate rules on the whole graph, as a separate layer for mixing outside the giant, scored with the same graph eval against IDGraph5_targeted_giant. The bar to beat is the rules-everywhere run: ~5.8M fewer expected over-merged components for 256M more lone nodes. If a class-rate rule does better, it replaces the structural rules outside the giant; the two sets do not overlap.

First step: a cost table (diagnostic style) for a few cut-offs: memberships and components outside the giant hit, and counts of cases 1-3.

**Caveats.**
- Coverage: about three quarters of the giant-only graph's links involve TTD, ID5_UID or ST nodes, which Affinity rarely labels, so they have no reliable rate. Yet TTD and ST are what marked the giant's keys.
- Scale cost: the ladder showed dropping weak classes costs scale fast (V2 kept 30% of components), and component contents add little beyond size (AUC ~0.6).
- Expect many case 3s: tapad and liid AAID / IDFA nodes are often in one key only.
- "Every link the node makes inside the key" judges pairs inside a key. The rule must use them only to decide one membership, never count them as evidence.

**Reattach (designed, set aside; section 15).** Could rescue case-3 nodes. Affinity is used only to learn, never to place a node:
1. Candidates come from the graph: a lone node can only rejoin a component it had a link to (d's candidate = the component T1's other nodes ended up in). No candidate, stays alone.
2. A model decides, on features known without Affinity: source, node type, link classes to the candidate's nodes, key size, candidate component size.
3. Affinity labels train and test that model; it then runs on every node, labelled or not.

Not allowed: attaching a node because Affinity says its person is in that component (no Affinity match as a feature, no "attach every labelled node" shortcut). The figure "of 4.68M dropped singletons, 56% have their Affinity person in the component holding the rest of their group" is an evaluation measurement that motivates reattach, not part of it.

Risk: a node dropped for weak link classes is judged by a model built on the same classes, so reattach may just undo the drop. Test it on the eval; do not assume it helps.

**Why no generic TTD rule.** From the keys-by-TTD table. Giant hit = share of that source's giant keys the rule cuts; outside hit = the same for keys outside the giant; ratio = giant hit / outside hit.

| Rule | id5 (giant / outside / ratio) | tapad | liid | all sources |
|---|---|---|---|---|
| TTD < 2 | 25.5 / 5.2 / 4.9 | 56.2 / 29.6 / 1.9 | 92.4 / 86.6 / 1.1 | 62.6 / 20.9 / 3.0 |
| TTD < 3 | 8.8 / 1.6 / 5.4 | 33.7 / 17.1 / 2.0 | 69.5 / 50.9 / 1.4 | 41.6 / 11.3 / 3.7 |
| TTD < 4 | 3.5 / 0.7 / 5.3 | 19.2 / 10.2 / 1.9 | 53.3 / 33.0 / 1.6 | 29.0 / 6.8 / 4.2 |

Normal TTD per key differs by source: outside the giant 80% of id5 keys have 0 TTD, liid keys typically have 2. So one threshold either cuts most liid keys (TTD < 3 hits 42% of the giant's keys, more than TTD < 4, which already stranded 32% of the giant's nodes) or misses id5. The all-sources ratio looks fine only because liid keys are both TTD-heavy and mostly in the giant; within liid the ratio is 1.1-1.6. Only id5 has a strong signal (ratio ~5), so the rule stays id5-only.

**How connected components runs here.** GraphFrames killed the driver on the giant (even with a 96 GB driver, even on keys only). The notebook now runs its own: connected components on the kept keys only (nodes in 2+ kept keys link them), by min-label propagation with pointer jumping, each round saved to S3 so a restart resumes. Same components as the node + key graph (checked on toy data).

## 19. One quality model: the states model (decided 2026-12-28)

**Decision.** The graph eval's states model (`IDGraph_Graph_Eval_Databricks.py`) is the only component-quality model. It predicts exact / fragmented / mixed / both, which covers the older targets: one person = exact + fragmented, over-merged = mixed + both, incomplete = fragmented + both.

**Retired** (kept in the repo as history, not rerun):
- `IDGraph_Component_Quality_Models_Databricks.py` (notebook B: lookup, naive Bayes, logistic regression; holdout AUC 0.56-0.67).
- The purity model in `IDGraph_Ladder_Purity_Databricks.py` (naive Bayes P(homogeneous); AUC 0.64, calibration ~0.15 off on holdout).

- The link-class ladder (`IDGraph_Ladder_Databricks.py`, V1-V5): replaced by the rules. Its output `IDGraph5_ladder/sample15/pairs_*` stays on S3 as IDGraph5's eval links.

**Still used.** `IDGraph_Edge_Labels` (link-class same-person rates: descriptive, and the input for possible link-class rules), `IDGraph_Component_Quality` (notebook A: its `matched_nodes` are the graph eval's labels).

**Known issue, kept for now (decided 2026-12-28).** The eval's links are every pair of nodes within each key (k(k-1)/2 for a key of k nodes), not the star the build used: a 4-node key gives 6 link tokens, so big keys weigh more. This goes against "links as provided" but all three graphs were scored the same way. Options for later: one token per key (its node-type mix), pair shares instead of counts, a key-size band on link tokens (liid is good to 16 nodes, noise above).

**Coverage (eval half).** Judged components (2+ labelled nodes): IDGraph5 616,794 of 23.26M (2.65%), targeted 468,583 of 26.25M (1.79%), targeted_giant 766,770 of 26.69M (2.87%). Lone nodes and the giant are not scored; a lone node still makes its person's other component fragmented.

**Added: AUC in the graph eval.** On eval-half judged components, each state against the rest plus "2+ persons" and "spread", overall and within size bands 2 / 3-4 / 5-9 / 10-19 / 20+ (size alone predicts much, so the within-size AUC shows what links and nodes add). Output `states_auc`; numbers come with the next run.

**Gap.** The states model scores components of 2+ nodes only. A model for lone nodes (is this node's person elsewhere?), needed for reattach, would be separate; notebook B's singleton model (AUC 0.685) is the reference.

**Key band, token weights, ladder pairs replaced (code 2026-12-28, toy-checked, not yet run).**
- Is log2 size redundant? Partly: node tokens are one per node, so their counts add up to the size (and pair counts grow with it). Kept anyway: node counts only give a straight-line size effect, and log2 size lets big components level off instead of piling up evidence.
- `IDGraph_Build_Targeted`: new `SCOPE = "none"` (IDGraph5 as built, no rules, no connected components) writes IDGraph5's eval pairs to `IDGraph5_eval/eval_pairs_kb/`, so the ladder notebook is no longer needed. Every scope now writes `eval_pairs_kb/sample15/pairs_<source>` with `key_size` = nodes in the key as the source gave it (smallest if a pair shares several keys of one source); new staged `IDGraph5_targeted/build_output/key_sizes`.
- `IDGraph_Graph_Eval`: widget `KEY_BAND` (default 1). Link tokens carry the band of the pair's smallest key: k2, k3-4, k5-8, k9+ (e.g. `link tapad HEM-HEM k3-4`). Output under `IDGraph_eval/<graph>/sample15_kb/`; `KEY_BAND = 0` reads the first runs' pairs as before.
- New section 4b `token_weights`: per token, the weight for each state; importance = (largest - smallest weight across states) x the token's standard deviation on fit-half judged components; for link tokens, the implied rate = the model's P(one person) for a 2-node component made of just that link, next to the observed rate = same person / labelled pairs of that class (same / (same + different)).
- Run order: Build_Targeted SCOPE none, then all, then giant (all and giant only compute the new pairs; their builds are reused). Then Graph_Eval: IDGraph5 with empty MODEL_PATH (fits), then the two targeted graphs with MODEL_PATH = `IDGraph_eval/IDGraph5/sample15_kb/states_model`.

**Result: key-band runs (2026-12-28).** Build_Targeted SCOPE none / all / giant wrote eval pairs (sampled components: IDGraph5 277M id5 / 545M tapad / 102M liid; everywhere 261 / 617 / 135M; giant only 314 / 734 / 177M). Graph eval with KEY_BAND = 1, IDGraph5's model (217 tokens) on all three.

| graph | exact | fragmented | mixed | both | first run (exact) | check, pred. / actual exact |
|---|---|---|---|---|---|---|
| IDGraph5 | 42.7M | 140.6M | 9.9M | 116.8M | 45.2M | 10.5 / 10.6 |
| everywhere | 48.4M | 159.4M | 11.1M | 131.2M | 51.0M | 11.0 / 10.5 |
| giant only | 48.5M | 159.2M | 11.6M | 136.5M | 51.2M | 10.2 / 10.0 |

- Same ranking as the first run: giant only vs everywhere, same exact, ~5.8M more over-merged (mixed + both), for 256M fewer lone nodes. Recommendation unchanged.
- AUC (eval-half judged components): 0.58-0.67 over all sizes; within a size band 0.50-0.60 below 20 nodes (size 2: fragmented 0.50, 2+ persons 0.57), 0.57-0.70 at 20+. At a fixed size, links and nodes add little.
- Token weights: link weights are about ±0.01 per pair; the most important features are node tapad:HEM, node tapad:IDFA and log2 size. The model's implied rates are flat (49-66%) while observed pair rates spread widely and fall with key size: tapad HEM-HEM k2 66% -> k9+ 55% (model 66 -> 62), tapad HEM-IDFA k2 47% -> k9+ 31% (model 49 -> 62), liid AAID-IDFA k9+ 23% (model 64). Reason: a big component holds hundreds of pairs, so each pair gets a tiny weight. Conclusion: the states model is fine for comparing graphs (calibrated, same ranking), but it does not tell which link classes are good; that is in the pair rates.
- Databricks truncates the printed token table; the CSV cell holds the full one.

**Idea considered and dropped (2026-12-28): LINK_FEATURES.** Feed links to the states model as shares of the component's links (not counts), optionally with each component's weakest / mean pair rate, so link classes could earn real weights. Built and toy-checked, then removed before pushing: not worth the extra mode now. The finding stands: per-class link quality is read from the pair rates (slide 5 / IDGraph_Edge_Labels), the states model compares graphs.

**Graph eval labels straight from the crosswalk (code 2026-12-28, toy-checked).** `IDGraph_Graph_Eval` no longer reads `IDGraph5/component_quality/{tune,holdout}/matched_nodes`. It reads the Affinity crosswalk (`AFFINITY_CROSSWALK_PATH`, working copy `afs_crosswalk_20261008`; prod path commented below it), maps hem/md5 -> HEM_MD5, android -> AAID, ios -> IDFA as IDGraph_Edge_Labels does, and keeps a node when it matches exactly one AFS_INDIVIDUAL_ID. Saved once, shared by every graph, at `IDGraph_eval/afs_labels_20261008`. Same rule as before (matched_nodes from both splits, one person, conflicting persons dropped); on a toy crosswalk with duplicate rows, double-matched nodes and ignored row types the labels match exactly. So IDGraph_Component_Quality is no longer needed by anything in use; IDGraph_Edge_Labels stays for the link weights. Existing `node_labels` staged under `sample15_kb` are reused (same content).

## 20. Comparing a graph built elsewhere (code 2026-12-29, toy-checked)

A worker's graph (`s3://sharethis-identity-resolution/graph-data/prod-v2/pdx-ids/all-components/merged/20261009/`) is only node -> component: `id`, `component`, `id_type` (ttd, ios, android, md5, sha1, sha256, estid, id5). It also breaks the giant. New notebook `IDGraph_Compare_External` compares it with one of ours without touching the pipeline. No model: the states model needs links, and this graph has none. Labels only.

- **IDs:** md5 -> HEM_MD5, ios -> IDFA, android -> AAID and id5 -> ID5_UID are in our format. A sample check found their md5 / ios / android in the crosswalk as they are (22% / 8% / 11% of one file's nodes). estid = our ST; the coverage table shows whether the format matches. Their ttd is base64 of a 32-byte hash, while ours are raw UUIDs, so it can't match until we know their hash. Their ttd, sha1 and sha256 keep their own prefix: they shape their components but never match ours.
- **Common nodes:** labelled nodes in both graphs. Every label measure uses only these. If their table lists no lone nodes, our lone nodes are dropped too, so "elsewhere" means the same on both sides.
- **Measures:**
  - coverage per type;
  - states of judged components (2+ common labelled nodes) by size;
  - pair precision (together -> same person) and recall (same person -> together) over common labelled nodes;
  - with no labels, how many of the other graph's components each component's shared nodes fall in, and together-pairs shared.
- **Sampling:** read the whole directory. One file or a row limit cuts components and fakes fragmentation.
- **Comparisons:** compare with IDGraph5_targeted_giant (recommended) and IDGraph5_targeted. Both break the giant, so there is no point comparing with IDGraph5.
- **sha1 / sha256 left out** (2026-12-29): we have no such nodes. They're dropped from their component sizes and used only to tell whether their table lists lone nodes.
- **States model on their graph** (2026-12-29, toy-checked): IDGraph5's model is fitted on our data and only applied to theirs; their components fill X.
  - **Our links:** link counts come from our keys. Two of their nodes in the same IDGraph5 key (2..16 nodes) form a pair, with source and key band, every pair within a key as in Graph_Eval. This needs our memberships joined to a 15% sample of their components.
  - **Unknown features:** tokens the model doesn't know (their ttd, nodes we don't have) are dropped, i.e. weight 0. They still count toward size.
  - **Split:** fully mapped (every node in our graph) vs partly mapped. Each group gets expected states and predicted vs actual on judged components, so the check shows where the scores can be trusted.
  - **Side by side:** ours is shown from Graph_Eval's saved scores.
  - **Also reported** for each group and ours: the distribution of predicted P per state (quantiles, 0.1 bands, chart); AUC on judged components (six targets, overall and by size band, as Graph_Eval); calibration curves (0.05 bands, chart; bands with 30+ judged components).

**First run vs IDGraph5_targeted_giant (2026-12-29).** Read: their graph is worse by Affinity labels. It keeps a giant, and outside the giant it mixes people more and keeps fewer same-person pairs together. Do not use our model's expected counts for it.

- **Their graph:** 316.4M nodes (without sha1 / sha256), no lone nodes listed. **Largest component 168.5M nodes** (53% of their nodes), so this table does not break the giant. Ask the worker whether it comes before their giant-breaking step.
- **Their nodes found in ours:** HEM 87%, IDFA 36%, AAID 33%, ID5 19%, ST 12% (same format, mostly nodes we don't have), TTD 0% (different hash).
- **Shared labelled nodes:** 1.88M nodes, 1.75M persons. 89.9% of them are in their giant.

| on shared labelled nodes | theirs | ours (giant only) |
|---|---|---|
| judged components | 14,782 | 79,737 |
| exact / fragmented / mixed / both | 27.9 / 2.1 / 60.0 / 10.0% | 32.5 / 4.0 / 52.2 / 11.3% |
| pair precision (together -> same person) | 34.7% | 39.8% |
| pair recall (same person -> together; a pair in a giant counts as apart) | 4.8% | 27.9% |

- **By size:** ours has more exact in every size band (5-9: 41.3 vs 31.8%; 20+: 28.1 vs 15.2%).
- **Agreement (no labels):**
  - 87% of their components (outside the giant, 2+ shared nodes) span 2+ of ours, 22% span 5+;
  - 93% of ours sit in one of theirs (mostly the giant);
  - 12.9% of their together-pairs are together in ours, 11.3% the reverse.
- **States model on their graph: does not transfer.** Don't quote its expected counts (7.3M exact of 46.2M components).
  - On their judged components it predicts mixed 3.8% vs actual 48.8%, fragmented 40.9% vs 4.4%.
  - AUC 0.53 (ours 0.65). P(exact) is 0.15-0.16 for almost every component, so the model is effectively reading size only.
  - Cause: their components are held together by nodes and links we don't have. On average 2.7% of a component's nodes are in ours; only 0.18M of 46M components are fully mapped.
  - The fully mapped ones (315 judged) are off too: mixed 3.4% predicted vs 32.4% actual.
- **Not run vs IDGraph5_targeted:** it wouldn't change the read.
- **Deck:** slide 13 (now 14), "A graph built elsewhere".

**Second run: pdx_id_state vs IDGraph5_targeted_giant (run 2026-12-30).** Their later table (`.../pdx-ids/pdx-id-state/merged/`, Delta, component = `pdx_id`); dedup and one-shuffle staging (2299d9e, 070f28d) let it finish. Read: this one does break the giant, but by Affinity labels it groups people far worse than ours: its components are big and almost all hold 2+ persons. Ours keeps more nodes alone (fragmentation stays our main failure), but what it puts together is mostly right.

- **Their graph:** 18.06B nodes (without sha1 / sha256), 18.25B rows, no super nodes flagged, lone nodes listed, no node in 2+ components. **Largest component 35,416 nodes: no giant.** Types: ST 11.34B, ID5_UID 3.88B, AAID 1.12B, IDFA 0.97B, HEM 0.51B, TTD 0.25B (hashed differently, never matches).
- **Their nodes found in ours:** HEM 46.7%, IDFA 15.6%, AAID 12.0%, ID5_UID 3.8%, ST 0.5%, TTD 0%. They have more labelled HEMs than we do (100.8M vs 68.1M) and fewer labelled IDFA / AAID (13.8M / 12.9M vs 22.8M / 17.1M).
- **Shared labelled nodes:** 71.5M nodes of 34.3M persons. Lone: theirs 37.1%, ours 56.0%. Neither has a giant.

| on shared labelled nodes | theirs (pdx_id_state) | ours (giant only) |
|---|---|---|
| judged components | 5.59M (80% of them 20+ nodes) | 5.80M (37% 20+) |
| exact / fragmented / mixed / both | 1.3 / 4.4 / 3.4 / 90.8% | 13.5 / 26.0 / 6.8 / 53.7% |
| pair precision (together -> same person) | 1.0% (2.4M of 245.6M pairs) | 41.2% (4.6M of 11.1M) |
| pair recall (same person -> together, of 86.6M pairs) | 2.7% | 5.3% |

- **By size:** ours has more exact in every band: 2 nodes 25.1 vs 22.8%, 3-4 22.3 vs 13.6%, 5-9 18.2 vs 4.8%, 10-19 14.2 vs 3.9%, 20+ 8.1 vs 0.5%. Their 2-node components are more often fragmented (55.7 vs 41.1%).
- **Agreement (no labels, components with 2+ nodes in both graphs):** 92% of their components span 2+ of ours, 33% span 5+; 91% of ours span 2+ of theirs, 15% span 5+. Their together-pairs: 43.4B, of which 0.3% are together in ours; 15.4% of our 0.74B together-pairs are together in theirs.
- **States model on their graph: still doesn't transfer.** Partly mapped (on average 1.1% of a component's nodes are in ours): exact predicted 8.4% vs actual 1.0%, both 61.5 vs 91.8%. P(exact) is 0.14-0.16 for 99.8% of components. Overall AUC 0.83 comes from size: within size bands it is 0.47-0.57 (ours 0.55-0.69). Only 6,775 judged components are fully mapped, and those are off too (both 37.2 predicted vs 51.8 actual). Don't quote its expected counts (3.15B multi-node components, 15.6% exact).
- **What it means:** breaking the giant isn't enough; their components mix persons (90.8% "both"). Our tiered build should keep precision while lowering our 56% lone.
- **Deck:** slide 14 rewritten around this run; the first run (pdx-ids 20261009, with a 168.5M giant) is kept as a note.

## 21. Next idea: a tiered build that combines link weights and the giant rules (discussed 2026-12-30, not built)

**Three levels of quality.** Each signal we have judges one of three things:

| Level | What is judged | Signals | Learned from | Used by |
|---|---|---|---|---|
| Key (user) | a source's person ID as a whole | HEM < 4, ST < 2 per key; id5 key TTD < 2 | structure (giant diagnostic, section 18) | current targeted build: a failing key loses every membership |
| Link | one pair sharing a key | link-class weight: sources x node-type pair (x key band) | Affinity pairs (IDGraph_Edge_Labels, slide 15) | tiered build: the order links are added |
| Node | one node | keys per source (the liid hub rule: in 2+ liid keys), its rank among same-type nodes in a key (trim to top 3), sources it appears in | structure | tiered build: fallback when a link has no weight or a weak one |

- **Current approach = key quality.** The targeted rules judge the key: fail one and the whole key goes. The one exception, the liid rule, already judges the node.
- **Next approach = link quality, then node quality.** A link with a weight is placed by its weight. Where the link has none (it touches TTD, ID5_UID or ST, ~3/4 of links) or a weak one, its two nodes are judged instead. Key quality only demotes: a failing key's links go to the last tier instead of being dropped.
- **Why combine.** Weights judge links but are blind to TTD, ID5_UID and ST; the structural checks see hubs and bridges (TTD and ST included) but were all-or-nothing.

**The build.** Start with every node alone; add links in tiers, strongest first. Each tier runs in passes on the previous pass's components:
1. Candidates = component pairs that a link of this tier joins (lone nodes are components of 1, so they can join in any tier).
2. Each candidate merge is checked on its own: merged size <= a cap, and the states model's P(one person) = P(exact) + P(fragmented) on the merged component >= a floor. No graph-wide metric enters a decision.
3. A component takes at most its best accepted merge per pass; others are re-scored next pass on the updated components (if AC takes E, the next candidate is ACE + B, not AC + B).
4. Repeat until a pass accepts nothing, then the next tier.

| Tier | Links | Judged by |
|---|---|---|
| 1 | given by 2+ sources (74.6%) | link |
| 2 | single source rated >= 60%: tapad HEM-HEM, liid HEM-IDFA, tapad IDFA-IDFA | link |
| 3 | rated 50-60%: liid AAID-HEM | link |
| 4 | unrated (touching TTD / ID5_UID / ST), both nodes pass the node checks (not a liid hub; within the top 3 of its type in the key) | node |
| 5 | rated < 50% (tapad AAID-IDFA); unrated with a node that fails a node check; any link in a key that fails a key rule | link / node / key |

- **Rules demote, not drop.** A failing key's links go to tier 5, so they can still join two small pieces but can't feed a big component. The HEM rule becomes a node check: in a key with 4+ HEMs, the 3 strongest HEMs keep their place, the rest drop to tier 5.
- **Key rules become node checks.** Rank nodes of one type within a key and keep the top k: HEM top 3, ST top 1, id5 TTD top 1. That covers all three key rules, so key rules are no longer needed once node checks exist. Rank without Affinity: more sources first, then fewer keys in this source, then node_id. The ranking is the weakest part; check it with labels afterwards (labels check it, never set it).
- **Ties at the cut (agreed 2026-12-30): break by a hash of node_id, keep exactly k.** Most HEMs are in 1 source and 1 key, so ties will be common. Example: h1 (3 sources), h2 (2), h3, h4 (1 source, 1 key each), h5 (1 source, 4 keys): keep h1, h2 and whichever of h3/h4 has the lower hash; the other and h5 go to tier 5. The rule's job is to cap how many HEMs a key brings into tiers 1-4, not to pick the best ones; with no evidence between tied nodes, a neutral pick is honest, and the loser is not dropped (it returns in tier 5 under the cap, floor and partial-merge greedy). Rejected: keep all tied (4+ HEMs, breaks the rule) and keep only clear winners (with mostly ties it falls back to the old key rule, keeping 0). Hash, not raw node_id, so the order doesn't follow any ID structure.
- **Not the ladder.** The ladder (section 15) added a whole class graph-wide per rung and kept every merge; V2 kept quality but only 30% of components. Here the same link can be accepted in one place and refused in another.
- **Subsumes** link-class rules outside the giant, reattaching lone nodes (lone nodes join in later tiers through their own links) and a large-component rule (the cap). Per-source caps become tier placement by key band.
- **Affinity:** weights and the states model are learned on labels; the build only looks up a link's class and scores a component's own features. Affinity never adds or keeps a specific link.
- **Cost:** a few passes per tier, each one Spark job over the tier's cross-component links (not all component pairs). Greedy, so order matters; strongest first.

**Open.**
- Where unrated links go (tier 4 vs 5): test both with the graph eval.
- The per-merge score is weak (AUC ~0.65, mostly size), so the floor may act like a size cap; a better merge score is part of the work.
- Cap and floor values: sweep on the 15% sample first.

**How one link is applied (worked example, cap 20, floor 0.5).**

*The unit is a type group, not a pair.* A key's nodes of one type form a type group (tapad key K with 3 HEMs and 2 TTDs has groups K-HEM and K-TTD). A link is one group alone (HEM-HEM inside K) or two groups of one key together (K-HEM with K-TTD). A key has at most 6 types, so at most 21 links, whatever its size; no nC2.

*Input.* Tapad key K: h1, h2, h3, h4 (HEM), t1, t2 (TTD). The old rule (HEM < 4) dropped all of K. The node check keeps the 3 strongest HEMs; h4 ranks 4th and fails. Components after tier 3 (each node is in exactly one; table node_id -> component):

| node | component (size) | how it got there |
|---|---|---|
| h1, h2, h3 | A (6) | K-HEM joined in tier 2 (tapad HEM-HEM) |
| t1 | C (4) | other keys' links |
| t2 | D (1) | alone so far |
| h4 | E (2) | other keys only; held out of K |

*Tier 4, link K-HEM with K-TTD (passing nodes only).*
1. Members of the link: h1, h2, h3, t1, t2.
2. Join each member on node_id to node -> component: h1 A, h2 A, h3 A, t1 C, t2 D.
3. Group by (key, link) and take the distinct components: {A, C, D}. This set is the candidate.
4. Check the candidate: size 6 + 4 + 1 = 11 <= 20, P(one person) 0.58 >= 0.5, so A, C, D become one component ACD (11).

Why the whole set merges: the link says all of h1..t2 are the same person, so everything they sit in joins. Through pairs: h1-t1 connects A to C, h1-t2 connects A to D, so C and D connect through A. A-C and A-D are not existing connections; they are what K's pairs would add. All 6 pairs give the same set, so the build never lists pairs.

*Tier 5, h4's membership in K comes back.* h4 is in E, the rest of K is in ACD: candidate {ACD, E}, size 13, P 0.44 < 0.5, refused. h4 stays in E. K adds 5 of its 6 nodes (old rule: 0; no rule: 6).

*Partial merge (agreed 2026-12-30).* When a candidate fails the cap or the floor, accept the largest piece that passes instead of nothing ("trim, don't drop" applied to merges). Example: A (12) holds h1-h3, C (9) holds t1, D (1) holds t2; {A, C, D} = 22 > 20.
- What can merge: the link's pairs at component level give A-C (h1-t1, h2-t1, h3-t1) and A-D (h1-t2, h2-t2, h3-t2). No C-D: TTD-TTD in K is a different link. A partial merge must be connected in this picture: {A, C} 21 fails the cap, {C, D} is not connected, {A, D} 13 is allowed.
- At node level, accepting {A, D} = accepting the pairs to t2 but not t1: t1 is left out of K's link. Like the HEM trim, but the cap decides who is left out, not the rank.
- Greedy: anchor = the component holding the most of the link's members (A, 3). Then try the others, most members first then smallest size; add one if it connects to what is in, the merged size stays <= cap and P >= floor; on a failure skip it and keep going (a later small one can still join). Example: try C -> 21 > cap, skip; try D -> 13, P 0.55, accept. Result {A, D}; C stays out, and next pass AD + C = 22 is still refused.
- Applies to the floor too: a candidate that passes the cap but fails the floor gets the same greedy.
- Spark: only failing candidates need it; each touches a few components, so the greedy runs per candidate in a grouped pandas function, scoring each step from summed counts.

**Outputs per tier.** Write node_id -> component after each tier to `{OUT}/tiered/tier_{t}/components`, and a log of every candidate (key, link, components, merged size, P, accepted / refused by cap / refused by floor). Then the graph eval can run on any tier, and refusals can be traced to the cap or the floor.

**Tie counts (code 2026-12-30, not run).** IDGraph_Giant_Diagnostic section 7 ranks the nodes each rule trims (HEMs; ST; TTD in id5 keys) and, at every k in TIE_KS = 1-5, over keys with more than k such nodes: % where the k-th and (k+1)-th tie (the hash picks), % all tied, % with no clear winner, average clear winners, average nodes sent to tier 5; giant vs rest. If ties dominate at the rules' k (HEM 3, ST 1, TTD 1), the ranking needs another signal before the build.

**Tie counts: result (Giant_Diagnostic section 7, run 2026-12-30).** At each rule's own k, the share of trimmed keys whose k-th and (k+1)-th nodes tie, giant / rest:

| rule (k) | keys trimmed, giant / rest | tie at the cut | all nodes tied | avg nodes to tier 6 |
|---|---|---|---|---|
| HEM < 4 (3), tapad | 6.45M / 13.5M | 99.3 / 99.9% | 64.8 / 91.4% | 1.9 |
| ST < 2 (1), liid | 6.58M / 3.27M | 54.9 / 72.8% | 46.0 / 68.2% | 1.6 |
| ST < 2 (1), tapad | 1.08M / 0.86M | 61.9 / 79.8% | 59.4 / 78.9% | 1.1 |
| TTD < 2 in id5 (1) | 9.57M / 12.2M | 46.3 / 73.3% | 32.9 / 68.8% | 1.6 |

- The HEM trim is a coin toss: at k = 3 almost every trimmed key ties at the cut, and the tie is there at every k (74-100%).
- Why: the second signal (keys in this source) is always 1 for tapad and id5 nodes (journal 18: no hubs inside id5 or tapad), so only the source count can separate nodes, and most HEMs are in one source. It separates more often in the giant than outside.
- The hash pick stays unbiased, so the trim still caps how many HEMs a key brings early; it just can't prefer the better ones. Decided 2026-12-30: keep the hash (revisit 4 closed). A signal like "support from other sources" (how many of the key's other nodes this node also shares a key with in another source) is already applied: two-source links skip the node checks, so a supported HEM joins the key's other nodes in tiers 1-4 whatever its rank. The rank only decides the key's one-source links, and the HEMs it decides for are the ones no other source ties to the key, so there is nothing to rank them on.

**Ready to build? Agreed so far:** tiers 1-5 and what judges each; type groups as the unit (no pairs); candidate = distinct components a link touches; cap + floor per merge; one merge per component per pass; partial merge by the greedy; node checks with top-k rank and hash tie-break; outputs per tier. **Still missing:**
1. **Tier 1 as a unit.** A link given by 2+ sources is not inside one key, so the type-group unit doesn't cover it. Proposed: for each node, its keys in different sources; group by (key in source 1, key in source 2): 2+ shared nodes = a tier-1 link over those nodes. No pairs.
2. **The full class -> tier map.** Every (source, type pair) needs a tier, including classes not on slide 15 (e.g. tapad HEM-IDFA, id5 ID5_UID-TTD). Take it from the full IDGraph_Edge_Labels table; an unrated class goes to tier 4.
3. **Scoring a candidate the way the model was trained.** The states model read tokens from eval components (links counted with nC2 within a key). A merged candidate must get the same tokens: sum of its parts plus the new link's. Write and toy-check that function before anything else.
4. **Order within a pass.** Trim first (partial merge), then resolve conflicts (each component keeps its best trimmed candidate), ties by smaller component id. Plus a pass limit per tier.
5. **The sample for the cap/floor sweep.** Sample IDGraph5 components by hash: they are closed under every link the tiered build can use, so the sample builds the same as the full graph would.
6. **What counts as better.** Against IDGraph5_targeted_giant: expected exact (count), % mixed, lone nodes, largest component, judged per tier by the graph eval.
7. **The ranking itself.** Decided 2026-12-30: build with the hash tie-break (option a) now. **Revisit when the tie counts (section 7) are in:** if ties dominate at the rules' k, add a ranking signal before trusting the trim.
8. **The notebook.** IDGraph_Build_Tiered: node checks once, then per tier candidates -> trim -> resolve -> connected components, all staged; writes tier_{t}/components and the candidate log.

Items 1, 3, 4, 5 and 6 accepted as proposed (2026-12-30). The notebook opens with a plain-language cell that walks through the process with the worked examples above (lookup -> candidate -> check, tier 5 return, partial merge, top-k with ties), so it reads on its own without the journal.

**Rate sources disagree (found 2026-12-30, blocks item 2).** Three tables give a same-person rate per link class, and they put classes in different tiers:

| class | IDGraph_Edge_Labels (tune, key 2-4 / 5-8 / 9-16) | graph eval on IDGraph5 (k2 / 3-4 / 5-8 / 9+) | slide 16 (notebook A, journal 15) |
|---|---|---|---|
| tapad HEM-HEM | 77 / 72 / 66 | 66 / 66 / 61 / 55 | 67 |
| tapad IDFA-IDFA | 31 / 34 / 40 | 43 / 44 / 48 / 54 | 62 |
| tapad HEM-IDFA | 51 / 44 / 36 | 47 / 44 / 39 / 31 | - |
| tapad AAID-HEM | 52 / 45 / 39 | 50 / 47 / 40 / 32 | - |
| tapad AAID-IDFA | 20 / 21 / 22 | 21 / 38 / 31 / 27 | 36 |
| liid HEM-IDFA | 66 / 63 / 62 | - / 56 / 55 / 56 | ~62 |
| liid AAID-HEM | 57 / 54 / 53 | - / 49 / 45 / 47 | ~53 |
| 2+ sources | 60-75 by type pair | 61-84 | 74.6 |

Differences: both use the 20261008 crosswalk. Edge_Labels scores pairs on the source keys in build_output (no graph needed) and counts "different" only for a strong disagree (both persons have 2+ crosswalk IDs); the graph eval scores pairs inside a built graph's sampled components and counts any different person.

**Rate source: IDGraph_Edge_Labels, not the graph eval (2026-12-30).** The graph eval needs a built graph, so using it would make every tiered build depend on an earlier build and its eval (circular). Edge_Labels needs only build_output and the crosswalk, the same inputs as the tiered build. Rerun it only when either changes. Its size buckets regroup into the eval's bands (k2 / 3-4 / 5-8 / 9-16, at the 16 cap); its corroboration table gives the 2+ source rate for tier 1.

**First try: no model in the build, Edge_Labels class rates, no size bands (decided 2026-12-30).**
- The weights slide is not Edge_Labels without bands: its tapad numbers (HEM-HEM 67, IDFA-IDFA 62, AAID-IDFA 36, 2+ sources 74.6) are notebook A pair rates inside IDGraph5's sampled components (journal 15), which need a built graph; only its liid numbers are Edge_Labels. The build uses Edge_Labels only: graph-free.
- Rate = agree / (agree + strong disagree), tune split, keys of 2-16 nodes (the build cap), one rate per source x type pair (no size bands).
- Cuts: tier 2 >= 60, tier 3 50-60, tier 4 40-50 together with unrated, tier 5 < 40.

| tier | classes (Edge_Labels same-person %, labelled pairs) |
|---|---|
| 1 | given by liid and tapad: 70.2 overall (AAID-HEM 59.9 to IDFA-IDFA 74.9; all sizes) |
| 2 | tapad HEM-HEM 68.7 (11.7M), liid HEM-IDFA 61.8 (0.44M) |
| 3 | liid AAID-HEM 52.9 (0.56M) |
| 4 | tapad AAID-HEM 40.5 (5.0M); every unrated class (touches TTD, ID5_UID or ST) whose nodes pass the node checks |
| 5 | liid AAID-AAID 39.3, tapad IDFA-IDFA 38.8, tapad HEM-IDFA 38.6, liid IDFA-IDFA 37.1, tapad AAID-AAID 30.8, liid AAID-IDFA 23.1, tapad AAID-IDFA 22.1; plus nodes that fail a node check |

- The per-merge check is the size cap only. The states model is dropped from the build for now: it was trained on a graph eval of IDGraph5, so using it makes a build depend on an earlier build (circular). Partial merge runs on cap failures only.
- **Revisit (1) the model:** freeze the IDGraph5-trained states model as a fixed input and add the P(one person) floor back; or score a candidate from the Edge_Labels rates of its link. Compare against the cap-only first try.
- **Revisit (2) size bands:** rates fall with key size (tapad HEM-IDFA 54% at 2 nodes, 36% at 9-16; tapad HEM-HEM 77 -> 66), so small-key links of some classes belong a tier higher. Bands = the eval's k2 / 3-4 / 5-8 / 9-16, from the same Edge_Labels table.
- **Revisit (3) the measure:** agree / (agree + any different) is 3-7 points lower for HEM classes; it would move liid AAID-HEM (48) to tier 4.
- The notebook carries these three as comments at the config and in its opening cell.

**First step (superseded 2026-12-30):** trim-to-top-3 on the giant alone. The tiered build below includes the trim, so it goes straight to IDGraph_Build_Tiered on the 15% sample.

**Deck:** slide 17 (next steps), 18 (how one link is applied), 19 (the process as agreed).

### 21a. The tiered build, as agreed (2026-12-30; supersedes the notes above where they differ)

**In one line.** Start with every node alone; add links in six tiers, strongest first; a merge happens only if the merged component stays under a total cap and, for weaker tiers, the pieces it adds are small; when a merge breaks a limit, take the part that fits.

**Words.**
- *Key*: one source's person ID (id5 `individual_id5`, tapad `individual_id_tapad`, liid `liid`); its nodes are its members.
- *Type group*: a key's nodes of one type (tapad key K's HEMs = K-HEM).
- *Link*: one type group alone (HEM-HEM inside K) or two type groups of one key (K-HEM with K-TTD); its class = source(s) x type pair. A two-source link is the nodes two keys of different sources share, split into type groups the same way; its class is e.g. liid+tapad HEM-IDFA.
- *Candidate*: the distinct components a link's nodes sit in, at the start of a pass.
- *Anchor*: the candidate's component holding the most of the link's nodes; *added pieces* = the others.

**Steps.**
1. *Memberships.* Every (source, key, node, type) with keys of 2-16 nodes, as IDGraph5 (16/6) is built; nodes in no such key stay alone, as in every build.
2. *Node checks, once.* (a) Rank: in each key, nodes of a ruled type are ranked by sources they appear in (more first), then keys in this source (fewer first), then xxhash64(node_id); keep the top k (HEM 3, ST 1, TTD in id5 keys 1). (b) liid hub: a node in 2+ liid keys fails in all its liid keys. A failing (key, node) leaves its key's single-source links and returns in tier 6. Two-source links ignore node checks (revisit 6).
3. *Links, once.* Two-source links: pairs of keys from different sources sharing 2+ nodes, split by type group. Single-source links: type groups of passing nodes. Every link is placed by its class (table below). Tier 6 adds each key whole (every link still unused).
4. *Per tier, passes on the current components* (tier t starts from tier t-1's output):
   a. Candidates: join each link's nodes to node -> component, take the distinct components; drop links whose nodes are already in one component.
   b. Check: merged size <= TOTAL_CAP, and every added piece <= ADD_LIMIT[t].
   c. Partial merge, only for candidates that fail: start from the anchor, try the added pieces most link nodes first then smallest, keep one if it is connected through the link and still passes (b); skip a failure and go on.
   d. Conflicts (changed 2026-12-30): a component *gives itself* (as an added piece) to at most one merge per pass, its best candidate (higher class rate, then more sources per node of the link, then smaller merged size, then link id); a candidate is eligible when it is the best for every piece it adds. An anchor can *receive* several eligible candidates in one pass, in priority order, while the anchor plus everything it absorbs stays <= TOTAL_CAP (it stops at the first that doesn't fit); an anchor that is itself given away this pass receives nothing. Each pass forms separate stars around anchors that never chain, and the top-priority candidate always merges. Toy: tier 5 took 7 passes instead of 17 with one merge per component.
   e. Each star -> the smallest component id in it (no connected components needed: stars never share a component).
   f. Repeat until a pass accepts nothing or MAX_PASSES; then the next tier.
5. *Outputs.* Per tier: `tier_{t}/components` (node_id -> component), `tier_{t}/candidates` (link, components, merged size, accepted / partial / refused by cap / refused by add-limit) and a summary (components by size, largest, lone nodes, merges by reason).
6. *Judge.* Graph eval on each tier and on the final graph vs IDGraph5_targeted_giant (the eval's states model is used to compare graphs, never inside the build).

**Tiers** (rates: IDGraph_Edge_Labels, strong measure, keys of 2-16 nodes). Every class is placed by its own rate, two-source classes included (agreed 2026-12-30: "two sources agree" alone is not always stronger, liid+tapad AAID-HEM is 59.9% vs tapad HEM-HEM 68.7%). Two-source links that can't be rated get their own tier, above single-source unrated links (agreement is evidence) but below every rated class (no rate).

| tier | rule | links (same person %) | added-piece limit (start, to sweep) |
|---|---|---|---|
| 1 | rated >= 70 | liid+tapad IDFA-IDFA 74.9, AAID-AAID 72.8, HEM-IDFA 70.3 | none |
| 2 | rated 60-70 | tapad HEM-HEM 68.7, liid HEM-IDFA 61.8, liid+tapad AAID-IDFA 61.0 | none |
| 3 | rated 50-60 | liid+tapad AAID-HEM 59.9, liid AAID-HEM 52.9 | 10 |
| 4 | two sources, unrated | id5+tapad, id5+liid (id5 has no labels); liid+tapad touching TTD / ID5_UID / ST | 3 |
| 5 | rated 40-50; single source unrated | tapad AAID-HEM 40.5; single-source links touching TTD / ID5_UID / ST (nodes pass the checks) | 3 |
| 6 | rated < 40; failing nodes | liid AAID-AAID 39.3, tapad IDFA-IDFA 38.8, tapad HEM-IDFA 38.6, liid IDFA-IDFA 37.1, tapad AAID-AAID 30.8, liid AAID-IDFA 23.1, tapad AAID-IDFA 22.1; each key whole | 1 |

TOTAL_CAP: start 100 for every tier, sweep {50, 100, 500} on the 15% sample (IDGraph5_targeted_giant's largest component is 865). MAX_PASSES: 20 per tier.

**Node source count vs two-source links.** The rank's first signal (sources a node appears in) is a node-level echo of the same idea, but not the same thing: a node in two sources may be linked to different nodes in each, so none of its links are two-source. It only decides which nodes survive a top-k trim; tiers come from links. Adopted 2026-12-30 for conflicts: within a tier, after the class rate, a candidate whose link's nodes appear in more sources (mean over its nodes) wins.

**Every value and where it comes from.**

| value | source / method |
|---|---|
| memberships, keys 2-16 | IDGraph_Build output `IDGraph5/build_output/{via}_filtered_base` + `{via}_fanout` (n_distinct 2..16), denylist as in the build |
| class rates (tiers 2-5) | IDGraph_Edge_Labels, `IDGraph5/edge_labels/agreement_by_via_type_pair_size` (copy: `results/idgraph_edge_labels_by_via_type_pair_size_tune.csv`): tune split, size_order <= 16, sum n_agree / (n_agree + n_strong_disagree) per via_type x type_pair. Strong disagree = both Affinity persons have 2+ crosswalk IDs. Crosswalk 20261008 |
| two-source class rates | IDGraph_Edge_Labels, `agreement_by_corroboration` (copy: `results/idgraph_edge_labels_corroboration_tune.csv`): via_set liid+tapad per type_pair, same formula, all sizes |
| cuts 70 / 60 / 50 / 40 | 60 and 50 from the ladder (journal 15); 70 splits the best two-source classes from tier 2; 40 so 40-50% classes sit with single-source unrated links, above the weakest |
| top-k (HEM 3, ST 1, id5 TTD 1) and the liid hub | the targeted rules, IDGraph_Giant_Diagnostic (journal 18 tables and cost test), as node checks |
| rank signals | computed in the build from memberships: sources per node, keys per node in the source |
| tie-break | xxhash64(node_id); tie counts: Giant_Diagnostic section 7 (pending) |
| TOTAL_CAP, ADD_LIMIT, MAX_PASSES | starting values chosen here, swept on the sample |
| sample | IDGraph5 components, pmod(xxhash64("sample", component), 100) < 15 as the graph eval: closed under every link the build uses |

**Revisit (each also a comment in the notebook).**
1. *Model:* add a P(one person) floor from a frozen IDGraph5 states model, or score candidates by their link rate; compare with cap-only.
2. *Size bands:* rates fall with key size (tapad HEM-IDFA 54% at 2 nodes, 36% at 9-16); band rates may lift small-key links a tier.
3. *Measure:* agree / (agree + any different) is 3-7 points lower for HEM classes.
4. *Ties:* if Giant_Diagnostic section 7 shows ties dominate at the rules' k, add a ranking signal.
5. *Unrated two-source links (tier 4):* placed on agreement alone; if their components come out worse than tier 5's, move them down.
6. *Two-source links and node checks:* they ignore node checks (two sources outweigh a structural flag); check the hubs they let through.

**Notebook (code 2026-12-30, toy-checked, not run).** `python-databricks/IDGraph/IDGraph_Build_Tiered_Databricks.py`. Opens with the process in plain words, the three worked examples, the tiers, where every value comes from, and the revisit list; section 1 computes the class rates from the Edge_Labels tables on S3. Every join, group-by, window and distinct is its own staged step (one shuffle each), including the summary tables. Each TOTAL_CAP / ADD_LIMIT / MAX_PASSES setting runs under its own folder `runs/<tag>`. Default scope: the 15% sample of IDGraph5 components plus the giant (`IDGraph5_tiered_sample15g`). Toy check: 500 nodes, 3 sources with two-source overlaps and an oversized key; a separate plain-Python version of the whole process gives the same component for every node and the same merges per pass, for caps 6, 12 and 30; every component stays within the cap and inside its IDGraph5 component; all four outcomes (merge, partial, refused by cap, refused by limit) occur.

**Judging a sample build (code 2026-12-30, toy-checked).** The graph eval scales a 15% sample of a graph's components to the whole graph, so a build that only covers a sample can't be compared with full graphs as is. Now:
- IDGraph_Build_Tiered section 2b writes IDGraph5's and IDGraph5_targeted_giant's links on the build's own nodes (each graph's own links, inside its own components, every component). It runs before the tiers (moved 2026-12-30), so those two evals can start while the tiers build.
- IDGraph_Graph_Eval has GRAPHS entries with a node scope: `IDGraph5_tiered_sample15g` (widget TIERED_RUN = the run's tag), `IDGraph5_on_sample15g`, `IDGraph5_targeted_giant_on_sample15g`. A scoped graph is cut to the scope's nodes before labels, spread and sampling; run with SAMPLE_PCT = 100 and read the scale as "whole scope". The scope is whole IDGraph5 components and every graph only splits them, so no component is cut; a person's spread counts only inside the scope for all three.
- Toy: three graphs judged on exactly the scope's nodes; baseline links equal a plain-Python recount; component counts match.
- Run order: Build_Tiered (sample); once its section 2b is done, Graph_Eval on the two baselines; after the build, Graph_Eval on the tiered graph; all with the IDGraph5 states model as MODEL_PATH.

**Graph_Eval: one shuffle per staged step (code 2026-12-30, toy-checked).** comp_labels, links, comp_tokens and the observed link rates were each split into staged steps of one join or group-by; the calibration, link-class, fit-token and half-count tables are staged too. A table an earlier run saved (comp_labels, links, comp_tokens) is read as is (`_reuse_or`), so existing graphs don't recompute; only the observed rates (never saved before) are built once. Toy: the split version gives the same tables as the old one (labels, links, tokens, scores, checks, calibration, AUC, token weights); rerun on old outputs builds none of the split steps.

**Deck:** slides 17-19.
