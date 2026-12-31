# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- IDGraph5_tiered: grow components tier by tier, strongest links first, every merge checked
# MAGIC
# MAGIC Design: journal section 21a; deck slides 17-19. Built from IDGraph5's memberships (16/6); no graph and no model
# MAGIC is needed to build it.
# MAGIC
# MAGIC ## The process in plain words
# MAGIC
# MAGIC **Words.**
# MAGIC - *Key*: one source's person ID (id5 `individual_id5`, tapad `individual_id_tapad`, liid `liid`). Its nodes are
# MAGIC   its members. Only keys of 2-16 nodes are used, as in IDGraph5.
# MAGIC - *Type group*: a key's nodes of one type. Tapad key K with 3 HEMs and 2 TTDs has groups K-HEM and K-TTD.
# MAGIC - *Link*: one type group alone (HEM-HEM inside K) or two type groups of one key (K-HEM with K-TTD). Its *class*
# MAGIC   = source x type pair, e.g. `tapad HEM-HEM`. A key has at most 6 types, so at most 21 links, whatever its size:
# MAGIC   pairs of nodes are never listed.
# MAGIC - *Two-source link*: the nodes that a key of one source and a key of another source share (2+ of them), split
# MAGIC   into type groups the same way. Class e.g. `liid+tapad HEM-IDFA`.
# MAGIC - *Candidate*: the distinct components a link's nodes are in at the start of a pass. It can join more than 2.
# MAGIC - *Anchor*: the candidate's component holding the most of the link's nodes; the others are *added pieces*.
# MAGIC
# MAGIC **Steps.**
# MAGIC 1. *Memberships*: every (source, key, node, type) of keys with 2-16 nodes. Every node starts alone.
# MAGIC 2. *Node checks, once*. The targeted rules become node checks: in each key keep the top k of a ruled type (HEM 3,
# MAGIC    ST 1, TTD in id5 keys 1), ranked by sources the node is in (more first), then keys it is in within this source
# MAGIC    (fewer first), then a hash of node_id (ties). A liid hub (in 2+ liid keys) fails in all its liid keys. A failing
# MAGIC    node leaves its key's one-source links and comes back in tier 6. Two-source links ignore the checks.
# MAGIC 3. *Links, once*, each placed in a tier by its class's same-person rate (table below). Tier 6 adds every key whole.
# MAGIC 4. *Each tier, in passes, on the current components*:
# MAGIC    a. candidates: each link's nodes -> their components -> the distinct set;
# MAGIC    b. check: merged size <= TOTAL_CAP and every added piece <= the tier's ADD_LIMIT;
# MAGIC    c. a candidate that fails gets a *partial merge*: from the anchor, try the other pieces (most link nodes first,
# MAGIC       then smallest), keep one if it is connected through the link and the check still passes, skip a failure
# MAGIC       and go on;
# MAGIC    d. conflicts: a component *gives itself* (as an added piece) to at most one merge per pass, its best
# MAGIC       candidate (higher class rate, then more sources per node of the link, then smaller merged size, then link
# MAGIC       id); a candidate is eligible when it is the best for every piece it adds. An anchor can *receive* several
# MAGIC       eligible candidates in one pass, in priority order, while everything it absorbs stays within TOTAL_CAP;
# MAGIC       an anchor that is itself given away this pass receives nothing. So each pass forms separate stars around
# MAGIC       anchors that never chain, and the top-priority candidate always merges;
# MAGIC    e. merge, repeat until a pass merges nothing (or MAX_PASSES), then the next tier.
# MAGIC 5. *Outputs*: node -> component after each tier, every pass's candidates with their outcome, and the final
# MAGIC    `cc_output/result` + eval pairs for `IDGraph_Graph_Eval_Databricks.py`.
# MAGIC
# MAGIC **Example 1: one link, one candidate** (made-up sizes; total cap 20, tier-5 limit 3, tier-6 limit 1). Tapad key K:
# MAGIC h1-h4 (HEM), t1, t2 (TTD). h4 ranks 4th of K's HEMs, so it fails the node check. Tier 5 link = K-HEM with K-TTD,
# MAGIC passing nodes only.
# MAGIC ```
# MAGIC after tier 4:   h1 h2 h3 -> A (6)   t1 -> C (3)   t2 -> D (1)   h4 -> E (2)
# MAGIC link members    h1 h2 h3 t1 t2
# MAGIC join node_id    A  A  A  C  D
# MAGIC candidate       {A, C, D}; anchor A (3 of the link's nodes)
# MAGIC check           6 + 3 + 1 = 10 <= 20; added C (3), D (1) <= 3   -> merge, ACD (10)
# MAGIC ```
# MAGIC The link says h1..t2 are one person, so everything they sit in joins: h1-t1 joins A to C, h1-t2 joins A to D.
# MAGIC Tier 6 (K whole): h4 is in E (2). Candidate {ACD, E}, anchor ACD, added E = 2 > 1: refused. K adds 5 of its 6
# MAGIC nodes (the old key rule: 0).
# MAGIC
# MAGIC **Example 2: partial merge.** Same link, A (12) holds h1-h3, C (9) holds t1, D (1) holds t2. {A, C, D} = 22 > 20
# MAGIC and C > 3. K's pairs at component level are A-C and A-D (no C-D: TTD-TTD is another link). {A, C} breaks the cap
# MAGIC and the limit, {C, D} is not connected, {A, D} = 13 passes: A and D merge, t1 is left out of this link.
# MAGIC
# MAGIC **Example 3: top k with a tie.** Tapad key with 5 HEMs: h1 (3 sources), h2 (2), h3 and h4 (1 source, 1 tapad key
# MAGIC each), h5 (1 source, 4 tapad keys). Keep h1, h2 and whichever of h3 / h4 has the lower hash; the other and h5 come
# MAGIC back in tier 6. The rule caps how many HEMs a key brings in early; it does not pick the best.
# MAGIC
# MAGIC **Tiers** (rates computed in section 1 from IDGraph_Edge_Labels; limits = starting values, to sweep):
# MAGIC
# MAGIC | tier | rule | links | added-piece limit |
# MAGIC |---|---|---|---|
# MAGIC | 1 | rated >= 70% | liid+tapad IDFA-IDFA, AAID-AAID, HEM-IDFA | none |
# MAGIC | 2 | rated 60-70% | tapad HEM-HEM, liid HEM-IDFA, liid+tapad AAID-IDFA | none |
# MAGIC | 3 | rated 50-60% | liid+tapad AAID-HEM, liid AAID-HEM | 10 |
# MAGIC | 4 | two sources, unrated | id5+tapad, id5+liid; liid+tapad touching TTD / ID5_UID / ST | 3 |
# MAGIC | 5 | rated 40-50%; one source, unrated | tapad AAID-HEM; one-source links touching TTD / ID5_UID / ST | 3 |
# MAGIC | 6 | rated < 40%; failing nodes | every key whole (covers the 7 classes under 40% and the failing nodes) | 1 |
# MAGIC
# MAGIC **Where every value comes from.**
# MAGIC
# MAGIC | value | source / method |
# MAGIC |---|---|
# MAGIC | memberships | IDGraph_Build output `IDGraph5/build_output/{via}_filtered_base` + `{via}_fanout` (n_distinct 2..16), minus DENYLIST; staged once by IDGraph_Build_Targeted at `IDGraph5_targeted/build_output/memberships_{via}` (recomputed here if missing) |
# MAGIC | one-source class rates | IDGraph_Edge_Labels `IDGraph5/edge_labels/agreement_by_via_type_pair_size`: tune split, size_order <= 16, sum(n_agree) / sum(n_agree + n_strong_disagree) per via_type x type_pair. Strong disagree = both Affinity persons have 2+ crosswalk IDs. Crosswalk 20261008. Copy: `IDGraph-local/results/idgraph_edge_labels_by_via_type_pair_size_tune.csv` |
# MAGIC | two-source class rates | IDGraph_Edge_Labels `IDGraph5/edge_labels/agreement_by_corroboration`: via_set with "+", same formula, all sizes. Copy: `results/idgraph_edge_labels_corroboration_tune.csv` |
# MAGIC | cuts 70 / 60 / 50 / 40 | 60 and 50 from the ladder (journal 15); 70 splits the best two-source classes from tier 2; 40 so 40-50% classes sit with one-source unrated links |
# MAGIC | top k, liid hub | the targeted rules (IDGraph_Giant_Diagnostic, journal 18), as node checks |
# MAGIC | rank signals | computed here from the memberships |
# MAGIC | TOTAL_CAP, ADD_LIMIT, MAX_PASSES | starting values chosen 2026-12-30, to sweep on the sample |
# MAGIC | sample | IDGraph5 components with the graph eval's hash, pmod(xxhash64("sample", component), 100) < SAMPLE_PCT, plus the giant: closed under every link the build uses |
# MAGIC
# MAGIC **Revisit** (journal 21a):
# MAGIC 1. *Quality floor*: dropped for the first try (the states model needs an evaluated graph, so using it in the build
# MAGIC    would be circular). Later: a frozen IDGraph5 states model, or score a candidate by its link's rate.
# MAGIC 2. *Size bands*: rates fall with key size (tapad HEM-IDFA 54% at 2 nodes, 36% at 9-16); band rates may lift
# MAGIC    small-key links a tier.
# MAGIC 3. *Measure*: agree / (agree + any different) is 3-7 points lower for HEM classes.
# MAGIC 4. *Ties*: IDGraph_Giant_Diagnostic section 7 counts ties at the cut; if they dominate, add a ranking signal.
# MAGIC 5. *Tier 4*: unrated two-source links are placed on agreement alone; move them down if their components come
# MAGIC    out worse than tier 5's.
# MAGIC 6. *Two-source links skip node checks*: check the hubs they let through.
# MAGIC 7. *Greedy order*: merges are decided in priority order within a pass and tier by tier, so a different order
# MAGIC    could give different components; the pass log shows how many passes each tier needed.

# COMMAND ----------

# Spark settings used for every IDGraph Databricks notebook.
spark.conf.set("spark.sql.shuffle.partitions", "20000")
spark.conf.set("spark.databricks.optimizer.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
spark.conf.set("spark.databricks.delta.optimizeWrite.enabled", "true")

# COMMAND ----------

# MAGIC %md ## Imports -- `stage_dataframe` from `python-databricks/staging_df.py`

# COMMAND ----------

import os
import sys

# In a Databricks Git folder the working directory is this notebook's folder;
# staging_df.py lives one level up, in python-databricks/.
sys.path.append(os.path.abspath(".."))

from pyspark.sql import Window, functions as F, types as T
from staging_df import _path_exists, stage_dataframe

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import pandas as pd

SOURCE_ROOT = "s3://data-science-research/ravi/IDGraph5"
SOURCE_BUILD_PATH = f"{SOURCE_ROOT}/build_output"
SOURCE_RESULT_PATH = f"{SOURCE_ROOT}/cc_output/result"  # delta: id, type, component, component_size
# Memberships staged by IDGraph_Build_Targeted (same function below; computed here if missing).
SHARED_BUILD_PATH = "s3://data-science-research/ravi/IDGraph5_targeted/build_output"
# Class rates: IDGraph_Edge_Labels run on IDGraph5's build_output (tune split, crosswalk 20261008).
EDGE_LABELS_PATH = f"{SOURCE_ROOT}/edge_labels"
# The graph to compare with in section 6, and its kept memberships (IDGraph_Build_Targeted, SCOPE "giant").
BASELINE_RESULT_PATH = "s3://data-science-research/ravi/IDGraph5_targeted_giant/cc_output/result"
BASELINE_VIA_KEYS_PATH = "s3://data-science-research/ravi/IDGraph5_targeted_giant/build_output/via_keys"

# "sample" = IDGraph5 components picked by the graph eval's hash (SAMPLE_PCT) plus, if INCLUDE_GIANT, the giant (the
# hard case the tiers must handle); "all" = the whole graph. IDGraph5's components are closed under every link this
# build uses (it only drops or delays IDGraph5's links), so a sample builds exactly as it would inside the full graph.
SCOPE = "sample"
SAMPLE_PCT = 15
INCLUDE_GIANT = True
GRAPH_ROOT = ("s3://data-science-research/ravi/IDGraph5_tiered" if SCOPE == "all"
              else f"s3://data-science-research/ravi/IDGraph5_tiered_sample{SAMPLE_PCT}{'g' if INCLUDE_GIANT else ''}")
BUILD_OUTPUT_PATH = f"{GRAPH_ROOT}/build_output"

# Must match the build of SOURCE_ROOT (IDGraph5 = 16/6).
MAX_FANOUT = 16
VIA_KEY_COLS = [("id5", "individual_id5"), ("tapad", "individual_id_tapad"), ("liid", "liid")]
DENYLIST = {
    "tapad": {
        "No8xjSC1%2BF8tmUR6x2oK%2BwN5kOn4r6EQMogME9KNx4Ef6i2iPbTIaEY8POYimlBf",
    },
}
GIANT_MIN_SIZE = 100_001

# Node checks: the targeted rules (IDGraph_Giant_Diagnostic, journal 18) as "keep the top k of this type in a key".
# (rule name, which memberships it ranks, k). Ties at the cut fall to xxhash64(node_id); IDGraph_Giant_Diagnostic
# section 7 counts how often (revisit 4).
TOP_K = [
    ("HEM < 4 per key", F.col("tc") == "HEM", 3),
    ("ST < 2 per key", F.col("tc") == "ST", 1),
    ("id5 key: TTD < 2", (F.col("source") == "id5") & (F.col("tc") == "TTD"), 1),
]
# liid node in < 2 keys: a node in 2+ liid keys fails in all of them.
LIID_HUB_KEYS = 2

# Tier cuts on a class's same-person rate (%): 60 / 50 from the ladder (journal 15), 70 and 40 added 2026-12-30.
# Two-source classes without a rate -> tier 4, one-source without a rate -> tier 5; rated < 40 -> only in tier 6
# (every key whole). Rates measured as agree / (agree + strong disagree), keys <= 16, no size bands (revisits 2, 3).
CUTS = [(70, 1), (60, 2), (50, 3), (40, 5)]
UNRATED_TWO_SOURCE_TIER = 4
UNRATED_ONE_SOURCE_TIER = 5
N_TIERS = 6

# The per-merge check (journal 21a; starting values, to sweep: TOTAL_CAP 50 / 100 / 500). No quality floor in this
# first try: the states model needs an evaluated graph, which would make the build circular (revisit 1).
TOTAL_CAP = 100
# Largest piece a merge in this tier may add to its anchor; None = no limit.
ADD_LIMIT = {1: None, 2: None, 3: 10, 4: 3, 5: 3, 6: 1}
MAX_PASSES = 30
# Every run of the tiers lives under its own folder, so a sweep never reuses another setting's stages.
RUN_TAG = f"cap{TOTAL_CAP}_lim" + "-".join("x" if ADD_LIMIT[t] is None else str(ADD_LIMIT[t]) for t in range(1, N_TIERS + 1)) + f"_p{MAX_PASSES}"
RUN_PATH = f"{GRAPH_ROOT}/runs/{RUN_TAG}"
RESULT_PATH = f"{RUN_PATH}/cc_output/result"
# Eval pairs: the graph eval samples components with this pct. A sample build is already a sample: write all.
EVAL_SAMPLE_PCT = 100 if SCOPE == "sample" else 15

_inputs = [SOURCE_RESULT_PATH, BASELINE_RESULT_PATH, BASELINE_VIA_KEYS_PATH,
           f"{EDGE_LABELS_PATH}/agreement_by_via_type_pair_size",
           f"{EDGE_LABELS_PATH}/agreement_by_corroboration"] + [
    f"{SOURCE_BUILD_PATH}/{v}_{t}" for v, _ in VIA_KEY_COLS for t in ("filtered_base", "fanout")]
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
print(f"{SOURCE_ROOT} tiered, scope {SCOPE} -> {RUN_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------


def _read(path):
    return spark.read.parquet(path).drop("slice")


def _union(parts):
    m = parts[0]
    for p in parts[1:]:
        m = m.unionByName(p)
    return m


def _bucket(col, edges):
    # edges = lower bounds, e.g. [1, 2, 3, 4, 8, 16] -> "1", "2", "3", "4-7", "8-15", "16+".
    expr = None
    for lo, hi in zip(edges, edges[1:] + [None]):
        label = f"{lo}+" if hi is None else (str(lo) if hi == lo + 1 else f"{lo}-{hi - 1}")
        cond = F.col(col) >= lo if hi is None else F.col(col) < hi
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def _by_bucket(pdf, cols):
    # Sort bucket labels ("2", "5-6", "13+") by their lower bound.
    key = lambda c: c.str.extract(r"(\d+)")[0].astype(int) if c.name == cols[-1] else c
    return pdf.sort_values(cols, key=key)


def _show(pdf, title):
    print(f"=== {title} ===")
    print(pdf.to_string(index=False))
    print()


# Node type -> the type names of IDGraph_Edge_Labels' type pairs.
_TC = (F.when(F.col("type").startswith("HEM_"), F.lit("HEM")).when(F.col("type") == "HARDWARE_IDFA", F.lit("IDFA"))
       .when(F.col("type") == "HARDWARE_ANDROID_AD_ID", F.lit("AAID")).otherwise(F.col("type")))

# COMMAND ----------

# MAGIC %md ## 1. Class rates and tiers, from IDGraph_Edge_Labels
# MAGIC Rate = agree / (agree + strong disagree) on the tune split; one-source classes over keys of 2-16 nodes, two-source
# MAGIC classes over all sizes. Expected (journal 21a, 2026-12-30): tapad HEM-HEM 68.7, liid HEM-IDFA 61.8, liid AAID-HEM
# MAGIC 52.9, tapad AAID-HEM 40.5; liid+tapad IDFA-IDFA 74.9, AAID-AAID 72.8, HEM-IDFA 70.3, AAID-IDFA 61.0, AAID-HEM 59.9.

# COMMAND ----------

@stage_dataframe(write_format="parquet")
def rates_one_fn(size_df, spark=None, write_path=None):
    return size_df.filter(F.col("size_order") <= MAX_FANOUT).groupBy("via_type", "type_pair").agg(
        F.sum("n_agree").alias("n_agree"), F.sum("n_strong_disagree").alias("n_strong_disagree"))


@stage_dataframe(write_format="parquet")
def rates_two_fn(corr_df, spark=None, write_path=None):
    return corr_df.filter(F.col("via_set").contains("+")).groupBy("via_set", "type_pair").agg(
        F.sum("n_agree").alias("n_agree"), F.sum("n_strong_disagree").alias("n_strong_disagree"))


_one = rates_one_fn(_read(f"{EDGE_LABELS_PATH}/agreement_by_via_type_pair_size"), spark=spark,
                    write_path=f"{GRAPH_ROOT}/class_rates/one_source").toPandas()
_one["cls"] = _one["via_type"] + " " + _one["type_pair"]
_two = rates_two_fn(_read(f"{EDGE_LABELS_PATH}/agreement_by_corroboration"), spark=spark,
                    write_path=f"{GRAPH_ROOT}/class_rates/two_source").toPandas()
_two["cls"] = _two["via_set"] + " " + _two["type_pair"]
class_rates = pd.concat([_one, _two])[["cls", "n_agree", "n_strong_disagree"]]
class_rates["labelled_pairs"] = class_rates["n_agree"] + class_rates["n_strong_disagree"]
class_rates["rate"] = (100 * class_rates["n_agree"] / class_rates["labelled_pairs"]).round(1)


def _tier_of(rate):
    for cut, tier in CUTS:
        if rate >= cut:
            return tier
    return 0  # rated < 40: only in tier 6 (every key whole)


class_rates["tier"] = class_rates["rate"].map(_tier_of)
class_rates = class_rates.sort_values(["tier", "rate"], ascending=[True, False])
_show(class_rates.assign(tier=class_rates["tier"].replace(0, N_TIERS))[["cls", "rate", "labelled_pairs", "tier"]],
      "class rates (IDGraph_Edge_Labels, strong measure) and their tier; unlisted classes: two-source -> tier "
      f"{UNRATED_TWO_SOURCE_TIER}, one-source -> tier {UNRATED_ONE_SOURCE_TIER}")
_kv = lambda col: [x for c, v in zip(class_rates["cls"], class_rates[col]) for x in (F.lit(c), F.lit(v))]
CLASS_TIER = F.create_map(*_kv("tier"))
CLASS_RATE = F.create_map(*_kv("rate"))

# COMMAND ----------

# MAGIC %md ## 2. Memberships in scope, and the node checks

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def memberships_one_fn(via_label, key_col, spark=None, write_path=None):
    # Keys of 2 .. MAX_FANOUT nodes, minus DENYLIST: the keys IDGraph5 linked (as IDGraph_Build_Targeted).
    base = _read(f"{SOURCE_BUILD_PATH}/{via_label}_filtered_base").select("node_id", "type", F.col(key_col).alias("key"))
    deny = DENYLIST.get(via_label, set())
    if deny:
        base = base.filter(~F.col("key").isin(list(deny)))
    keys = _read(f"{SOURCE_BUILD_PATH}/{via_label}_fanout").select(F.col(key_col).alias("key"), "n_distinct").filter(
        (F.col("n_distinct") >= 2) & (F.col("n_distinct") <= MAX_FANOUT))
    return base.join(keys, on="key").select(F.lit(via_label).alias("source"), F.col("key").cast("string"), "node_id",
                                            "type")


@stage_dataframe(write_format="parquet")
def scope_nodes_fn(result_df, spark=None, write_path=None):
    # Every node of the IDGraph5 components in scope (lone nodes too: they are in the result table).
    if SCOPE == "all":
        return result_df.select(F.col("id").alias("node_id"), "type")
    picked = F.pmod(F.xxhash64(F.lit("sample"), F.col("component")), F.lit(100)) < F.lit(SAMPLE_PCT)
    if INCLUDE_GIANT:
        picked = picked | (F.col("component_size") >= GIANT_MIN_SIZE)
    return result_df.filter(picked).select(F.col("id").alias("node_id"), "type")


@stage_dataframe(write_format="parquet")
def memberships_fn(parts, scope_df, spark=None, write_path=None):
    # A key's nodes are all in one IDGraph5 component, so whole keys are in or out.
    return _union(parts).join(scope_df.select("node_id"), on="node_id").withColumn("tc", _TC).drop("type")


@stage_dataframe(write_format="parquet")
def node_sources_fn(memb_df, spark=None, write_path=None):
    # Rank signal 1, and the conflict tie-break: sources the node is in (1-3).
    return memb_df.groupBy("node_id").agg(F.countDistinct("source").alias("ns"))


@stage_dataframe(write_format="parquet")
def node_keys_fn(memb_df, spark=None, write_path=None):
    # Rank signal 2 and the liid hub check: keys the node is in within one source.
    return memb_df.groupBy("source", "node_id").agg(F.count("*").alias("node_keys"))


@stage_dataframe(write_format="parquet")
def memb_ns_fn(memb_df, node_sources, spark=None, write_path=None):
    return memb_df.join(node_sources, on="node_id")


@stage_dataframe(write_format="parquet")
def memb_signals_fn(memb_ns_df, node_keys, spark=None, write_path=None):
    return memb_ns_df.join(node_keys, on=["source", "node_id"])


@stage_dataframe(write_format="parquet", partitionby=["passed"])
def node_checks_fn(signals_df, spark=None, write_path=None):
    # Rank inside (source, key, type): more sources, fewer keys in this source, then the hash (ties).
    w = Window.partitionBy("source", "key", "tc").orderBy(F.desc("ns"), F.asc("node_keys"), F.xxhash64("node_id"))
    m = signals_df.withColumn("rank", F.row_number().over(w))
    passed = ~((F.col("source") == "liid") & (F.col("node_keys") >= LIID_HUB_KEYS))
    for _, cond, k in TOP_K:
        passed = passed & ~(cond & (F.col("rank") > k))
    return m.select("source", "key", "node_id", "tc", "ns", "node_keys", "rank", passed.alias("passed"))


_parts = [memberships_one_fn(v, k, spark=spark, write_path=f"{SHARED_BUILD_PATH}/memberships_{v}") for v, k in VIA_KEY_COLS]
source_result = spark.read.format("delta").load(SOURCE_RESULT_PATH)
scope_nodes = scope_nodes_fn(source_result, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/scope_nodes")
memberships = memberships_fn(_parts, scope_nodes, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/memberships")
node_sources = node_sources_fn(memberships, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/node_sources")
node_keys = node_keys_fn(memberships, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/node_keys")
_memb_ns = memb_ns_fn(memberships, node_sources, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/memb_ns")
_signals = memb_signals_fn(_memb_ns, node_keys, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/memb_signals")
# The passed= partition folders read back as the strings "true"/"false"; cast back to boolean.
checked = node_checks_fn(_signals, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/node_checks").withColumn(
    "passed", F.col("passed").cast("boolean"))

# COMMAND ----------

@stage_dataframe(write_format="parquet")
def check_summary_fn(checked_df, spark=None, write_path=None):
    return checked_df.groupBy("source", "tc").agg(F.count("*").alias("memberships"),
                                                  F.sum((~F.col("passed")).cast("long")).alias("failed"))


_nc = check_summary_fn(checked, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/check_summary").toPandas()
_show(_nc.assign(failed_pct=100 * _nc["failed"] / _nc["memberships"], memberships_M=_nc["memberships"] / 1e6)
      .sort_values(["source", "tc"])[["source", "tc", "memberships_M", "failed_pct"]].round(2),
      "memberships failing a node check (they wait for tier 6), by source and type")

# COMMAND ----------

# MAGIC %md ## 2b. Links of IDGraph5 and IDGraph5_targeted_giant on the same nodes (sample builds only)
# MAGIC Written before the tiers so the graph eval of the two baselines (GRAPHS entries ending in `_on_<scope>`) can run
# MAGIC while the tiers build. Each graph's own links: IDGraph5 = every membership, targeted_giant = the memberships its
# MAGIC rules kept; per source, every pair of nodes sharing a key and in the same component of that graph (2 ..
# MAGIC GIANT_MIN_SIZE-1 nodes, sampled by the eval's hash at EVAL_SAMPLE_PCT; a sample build writes every component),
# MAGIC with `key_size` = the key's nodes as the source gave it (the smallest if the pair shares several keys of the
# MAGIC source). They depend on the scope only, not on the run, so they live under `GRAPH_ROOT/compare/<graph>/`. The
# MAGIC same helpers write this build's own pairs in section 7.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def key_sizes_fn(parts, spark=None, write_path=None):
    return _union(parts).groupBy("source", "key").agg(F.count("*").alias("key_size"))


@stage_dataframe(write_format="parquet")
def eval_comp_fn(memb_df, result_df, spark=None, write_path=None):
    comp = result_df.filter((F.col("component_size") >= 2) & (F.col("component_size") < GIANT_MIN_SIZE) & (
        F.pmod(F.xxhash64(F.lit("sample"), F.col("component")), F.lit(100)) < F.lit(EVAL_SAMPLE_PCT))).select(
        F.col("id").alias("node_id"), "component")
    return memb_df.select("source", "key", "node_id").join(comp, on="node_id")


@stage_dataframe(write_format="parquet")
def eval_members_fn(eval_comp_df, key_sizes_df, spark=None, write_path=None):
    return eval_comp_df.join(key_sizes_df, on=["source", "key"])


@stage_dataframe(write_format="parquet")
def eval_pairs_raw_fn(members_df, via_label, spark=None, write_path=None):
    m = members_df.filter(F.col("source") == via_label)
    a = m.select("key", "component", "key_size", F.col("node_id").alias("node_a"))
    b = m.select("key", "component", F.col("node_id").alias("node_b"))
    return a.join(b, on=["key", "component"]).filter(F.col("node_a") < F.col("node_b")).select("node_a", "node_b", "key_size")


@stage_dataframe(write_format="parquet")
def eval_pairs_fn(raw_df, spark=None, write_path=None):
    return raw_df.groupBy("node_a", "node_b").agg(F.min("key_size").alias("key_size"))


key_sizes = key_sizes_fn(_parts, spark=spark, write_path=f"{SHARED_BUILD_PATH}/key_sizes")


@stage_dataframe(write_format="parquet")
def baseline_memb_fn(via_keys_df, scope_df, spark=None, write_path=None):
    return via_keys_df.select("node_id", F.col("via_type").alias("source"), F.col("via_key").alias("key")).join(
        scope_df.select("node_id"), on="node_id")


if SCOPE == "sample":
    _bases = {"IDGraph5": (memberships, source_result),
              "IDGraph5_targeted_giant": (baseline_memb_fn(_read(BASELINE_VIA_KEYS_PATH), scope_nodes, spark=spark,
                                                           write_path=f"{GRAPH_ROOT}/compare/IDGraph5_targeted_giant/memberships"),
                                          spark.read.format("delta").load(BASELINE_RESULT_PATH))}
    for _g, (_m, _r) in _bases.items():
        _br = f"{GRAPH_ROOT}/compare/{_g}/eval_pairs_kb/sample{EVAL_SAMPLE_PCT}"
        _bm = eval_members_fn(eval_comp_fn(_m, _r, spark=spark, write_path=f"{_br}/comp"), key_sizes, spark=spark,
                              write_path=f"{_br}/members")
        for _v, _ in VIA_KEY_COLS:
            _bp = eval_pairs_fn(eval_pairs_raw_fn(_bm, _v, spark=spark, write_path=f"{_br}/pairs_raw_{_v}"),
                                spark=spark, write_path=f"{_br}/pairs_{_v}")
            print(f"{_g} on this scope, {_v}: {_bp.count():,} pairs -> {_br}/pairs_{_v}")

# COMMAND ----------

# MAGIC %md ## 3. Links, each placed in a tier
# MAGIC Groups: one-source = a key's passing nodes; two-source = the nodes two keys of different sources share (2+,
# MAGIC every node, checks ignored). Inside a group, a link = one type group alone (2+ nodes) or two type groups. Members
# MAGIC carry `side`: a / b = which of the link's two type groups the node is in, ab = a one-type link or a whole key
# MAGIC (every member connects to every other). Tier 6 = every key whole.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def two_source_raw_fn(memb_df, spark=None, write_path=None):
    # Per node, each pair of its keys from different sources (a node is in at most 1 id5 and 1 tapad key, a few liid).
    a = memb_df.select("node_id", "tc", "ns", F.col("source").alias("sa"), F.col("key").alias("ka"))
    b = memb_df.select("node_id", F.col("source").alias("sb"), F.col("key").alias("kb"))
    return a.join(b, on="node_id").filter(F.col("sa") < F.col("sb")).select(
        F.concat_ws("+", "sa", "sb").alias("gsrc"), F.concat_ws("|", "ka", "kb").alias("gkey"), "node_id", "tc", "ns")


@stage_dataframe(write_format="parquet")
def two_source_groups_fn(raw_df, spark=None, write_path=None):
    # Keep the key pairs that share 2+ nodes.
    w = Window.partitionBy("gsrc", "gkey")
    return raw_df.withColumn("shared", F.count("*").over(w)).filter(F.col("shared") >= 2).drop("shared")


@stage_dataframe(write_format="parquet")
def groups_fn(checked_df, two_df, spark=None, write_path=None):
    # One-source groups (a key's passing nodes) and two-source groups, one table (read by two steps below).
    one = checked_df.filter(F.col("passed")).select(F.col("source").alias("gsrc"), F.col("key").alias("gkey"),
                                                    "node_id", "tc", "ns")
    return one.unionByName(two_df)


@stage_dataframe(write_format="parquet")
def type_groups_fn(groups_df, spark=None, write_path=None):
    return groups_df.groupBy("gsrc", "gkey", "tc").agg(F.count("*").alias("n"))


@stage_dataframe(write_format="parquet")
def link_defs_fn(type_groups_df, spark=None, write_path=None):
    # Pairs of type groups in one group (a <= b; a one-type link needs 2+ nodes); class, tier and rate per link.
    a = type_groups_df.select("gsrc", "gkey", F.col("tc").alias("ta"), F.col("n").alias("na"))
    b = type_groups_df.select("gsrc", "gkey", F.col("tc").alias("tb"))
    d = a.join(b, on=["gsrc", "gkey"]).filter((F.col("ta") < F.col("tb")) | ((F.col("ta") == F.col("tb")) & (F.col("na") >= 2)))
    cls = F.concat_ws(" ", "gsrc", F.concat_ws("-", "ta", "tb"))
    unrated = F.when(F.col("gsrc").contains("+"), F.lit(UNRATED_TWO_SOURCE_TIER)).otherwise(F.lit(UNRATED_ONE_SOURCE_TIER))
    tier = F.coalesce(F.element_at(CLASS_TIER, cls), unrated)
    return d.select("gsrc", "gkey", "ta", "tb", cls.alias("cls"), tier.alias("tier"),
                    F.element_at(CLASS_RATE, cls).cast("double").alias("rate")).filter(F.col("tier") > 0)


@stage_dataframe(write_format="parquet")
def link_members_fn(defs_df, groups_df, spark=None, write_path=None):
    # Each link's two sides (one if a one-type link) joined to the group's nodes of that type.
    link_id = F.concat_ws("|", F.col("tier").cast("string"), "cls", "gkey")
    sides = defs_df.select(link_id.alias("link"), "tier", "rate", "gsrc", "gkey", F.explode(
        F.when(F.col("ta") == F.col("tb"), F.array(F.struct(F.col("ta").alias("tc"), F.lit("ab").alias("side"))))
        .otherwise(F.array(F.struct(F.col("ta").alias("tc"), F.lit("a").alias("side")),
                           F.struct(F.col("tb").alias("tc"), F.lit("b").alias("side"))))).alias("s")
    ).select("link", "tier", "rate", "gsrc", "gkey", "s.tc", "s.side")
    return sides.join(groups_df, on=["gsrc", "gkey", "tc"]).select("tier", "link", "rate", "node_id", "ns", "side")


@stage_dataframe(write_format="parquet", partitionby=["tier"])
def links_fn(members_df, checked_df, spark=None, write_path=None):
    # Tiers 1-5 from the link members; tier 6 = every key whole (all memberships, checks or not).
    whole = checked_df.select(F.lit(N_TIERS).alias("tier"),
                              F.concat_ws("|", F.lit(str(N_TIERS)), F.lit("key"), "source", "key").alias("link"),
                              F.lit(None).cast("double").alias("rate"), "node_id", "ns", F.lit("ab").alias("side"))
    return members_df.unionByName(whole)


_two_raw = two_source_raw_fn(_memb_ns, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/two_source_raw")
_two = two_source_groups_fn(_two_raw, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/two_source_groups")
_groups_df = groups_fn(checked, _two, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/groups")
_tg = type_groups_fn(_groups_df, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/type_groups")
link_defs = link_defs_fn(_tg, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/link_defs")
_lm = link_members_fn(link_defs, _groups_df, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/link_members")
links = links_fn(_lm, checked, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/links").withColumn("tier", F.col("tier").cast("int"))

# COMMAND ----------

@stage_dataframe(write_format="parquet")
def link_summary_fn(defs_df, spark=None, write_path=None):
    return defs_df.groupBy("tier", "cls").agg(F.count("*").alias("links"), F.max("rate").alias("rate"))


_lc = link_summary_fn(link_defs, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/link_summary").toPandas()
_show(_lc.assign(links_M=_lc["links"] / 1e6).sort_values(["tier", "links"], ascending=[True, False])
      [["tier", "cls", "rate", "links_M"]].round(3), "links by tier and class (tiers 1-5; tier 6 = every key whole)")

# COMMAND ----------

# MAGIC %md ## 4. The tiers, in passes
# MAGIC Components are named by the smallest node_id in them; `node_comp` and `sizes` hold only nodes / components that
# MAGIC are no longer alone (a missing node is its own component of size 1). Per pass (each step staged, so a restart
# MAGIC resumes at the last finished step):
# MAGIC 1. `cc`: per (link, component): link nodes in it (m), their sources, which sides (a / b) it holds;
# MAGIC 2. `cands`: per link, its components with sizes; links touching 2+ components only;
# MAGIC 3. `checked`: full merge if total <= TOTAL_CAP and every added piece <= ADD_LIMIT, else the partial greedy;
# MAGIC 4. `roles`: each component's best candidate; `eligible`: candidates that are best for every piece they add;
# MAGIC    `givers`: those pieces; `ok_anchor`: eligible candidates whose anchor is not given away; `accepted`: per anchor,
# MAGIC    in priority order while the anchor plus everything added stays <= TOTAL_CAP; `map`: each anchor's star ->
# MAGIC    the smallest component id in it (stars never share a component, so no chains);
# MAGIC 5. `sizes`, `cum` (component -> merged component, for the tier) updated; the next pass starts from `cc`.

# COMMAND ----------

_NO_LIMIT = 1 << 40
_CAND = T.StructType([T.StructField("acc", T.ArrayType(T.StringType())), T.StructField("status", T.StringType()),
                      T.StructField("merged", T.LongType()), T.StructField("anchor_size", T.LongType())])


@F.udf(_CAND)
def _greedy(arr, cap, limit):
    # Partial merge for a candidate that failed the full check: from the anchor (most link nodes, then largest),
    # add pieces most link nodes first then smallest, if connected through the link (a piece holding only side-a nodes
    # needs a side-b holder already in, and the reverse) and still within cap and limit; skip failures, sweep again.
    # acc starts with the anchor.
    items = [(r["comp"], r["m"], r["size"], r["ha"], r["hb"]) for r in arr]
    anchor = sorted(items, key=lambda x: (-x[1], -x[2], x[0]))[0]
    rest = sorted([x for x in items if x[0] != anchor[0]], key=lambda x: (-x[1], x[2], x[0]))
    acc, total, has_a, has_b = [anchor[0]], anchor[2], anchor[3], anchor[4]
    added = True
    while added:
        added = False
        for c, _, size, ha, hb in rest:
            if c in acc:
                continue
            if ((ha and has_b) or (hb and has_a)) and total + size <= cap and size <= limit:
                acc.append(c)
                total += size
                has_a, has_b = has_a or ha, has_b or hb
                added = True
    if len(acc) >= 2:
        return (acc, "partial", total, anchor[2])
    return (acc, "refused_cap" if sum(x[2] for x in items) > cap else "refused_limit", total, anchor[2])


@stage_dataframe(write_format="parquet")
def tier_cc0_fn(links_t, node_comp, spark=None, write_path=None):
    nc = node_comp.select("node_id", F.col("comp").alias("c"))
    return links_t.join(nc, on="node_id", how="left").select("link", "rate", "ns", "side", F.coalesce("c", "node_id").alias("comp"))


@stage_dataframe(write_format="parquet")
def tier_cc_fn(cc0, spark=None, write_path=None):
    return cc0.groupBy("link", "comp").agg(
        F.count("*").alias("m"), F.sum("ns").alias("sum_ns"), F.max("rate").alias("rate"),
        F.max(F.col("side").isin("a", "ab")).alias("ha"), F.max(F.col("side").isin("b", "ab")).alias("hb"))


@stage_dataframe(write_format="parquet")
def pass_sized_fn(cc, sizes, spark=None, write_path=None):
    return cc.join(sizes, on="comp", how="left").withColumn("size", F.coalesce("size", F.lit(1)).cast("long"))


@stage_dataframe(write_format="parquet")
def pass_cands_fn(sized, spark=None, write_path=None):
    # Sorted so the first element is the anchor: most link nodes, then largest, then smallest id.
    return sized.groupBy("link").agg(
        F.count("*").alias("n"), F.sum("size").alias("total"), F.max("rate").alias("rate"),
        (F.sum("sum_ns") / F.sum("m")).alias("mean_ns"),
        F.sort_array(F.collect_list(F.struct((-F.col("m")).alias("nm"), (-F.col("size")).alias("nsz"), "comp", "m",
                                             "size", "ha", "hb"))).alias("arr")
    ).filter(F.col("n") >= 2)


@stage_dataframe(write_format="parquet")
def pass_checked_fn(cands, cap, limit, spark=None, write_path=None):
    # Full merges in Spark; only the candidates that fail go through the Python greedy (a UDF inside a when() would
    # run on every row). acc starts with the anchor.
    max_added = F.expr("array_max(transform(slice(arr, 2, cast(n as int)), x -> x.size))")
    c = cands.withColumn("full", (F.col("total") <= cap) & (max_added <= limit))
    cols = ["link", "n", "total", "rate", "mean_ns"]
    full = c.filter(F.col("full")).select(*cols, F.expr("transform(arr, x -> x.comp)").alias("acc"),
                                          F.lit("merge").alias("status"), F.col("total").alias("merged"),
                                          F.col("arr")[0]["size"].alias("anchor_size"))
    part = c.filter(~F.col("full")).withColumn("o", _greedy("arr", F.lit(cap), F.lit(limit))).select(
        *cols, "o.acc", "o.status", "o.merged", "o.anchor_size")
    return full.unionByName(part)


@stage_dataframe(write_format="parquet")
def pass_stats_fn(checked_df, spark=None, write_path=None):
    return checked_df.groupBy("status").agg(F.count("*").alias("n"))


# Priority of a candidate: higher class rate, more sources per node of the link, smaller merged size, link id.
_PRIO = [F.desc_nulls_last("rate"), F.desc("mean_ns"), F.asc("merged"), F.asc("link")]


@stage_dataframe(write_format="parquet")
def pass_roles_fn(checked_df, spark=None, write_path=None):
    # One row per (merging candidate, component): role anchor (first in acc) or added; best = this is the component's
    # top-priority candidate.
    w = Window.partitionBy("comp").orderBy(*_PRIO)
    return (checked_df.filter(F.col("status").isin("merge", "partial"))
            .select("link", "rate", "mean_ns", "merged", F.posexplode("acc").alias("pos", "comp"))
            .withColumn("role", F.when(F.col("pos") == 0, "anchor").otherwise("added"))
            .withColumn("best", (F.row_number().over(w) == 1).cast("int")).drop("pos"))


@stage_dataframe(write_format="parquet")
def pass_eligible_fn(roles_df, spark=None, write_path=None):
    # A candidate is eligible when it is the best for every piece it adds (a piece gives itself to one merge only).
    return roles_df.filter(F.col("role") == "added").groupBy("link").agg(F.min("best").alias("b")).filter(
        F.col("b") == 1).select("link")


@stage_dataframe(write_format="parquet")
def pass_givers_fn(roles_df, eligible_df, spark=None, write_path=None):
    # Components given away this pass: the added pieces of eligible candidates.
    return roles_df.filter(F.col("role") == "added").join(eligible_df, on="link", how="left_semi").select("comp")


@stage_dataframe(write_format="parquet")
def pass_ok_fn(checked_df, eligible_df, spark=None, write_path=None):
    return checked_df.join(eligible_df, on="link", how="left_semi").withColumn("anchor", F.col("acc")[0])


@stage_dataframe(write_format="parquet")
def pass_ok_anchor_fn(ok_df, givers_df, spark=None, write_path=None):
    # An anchor that is itself given away this pass receives nothing (no chains).
    return ok_df.join(givers_df.select(F.col("comp").alias("anchor")), on="anchor", how="left_anti")


@stage_dataframe(write_format="parquet")
def pass_accept_fn(ok_df, cap, spark=None, write_path=None):
    # An anchor takes its eligible candidates in priority order while all it absorbs stays within the cap.
    w = Window.partitionBy("anchor").orderBy(*_PRIO).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    return ok_df.withColumn("cum_added", F.sum(F.col("merged") - F.col("anchor_size")).over(w)).filter(
        F.col("anchor_size") + F.col("cum_added") <= cap)


@stage_dataframe(write_format="parquet")
def pass_map_fn(accepted_df, spark=None, write_path=None):
    # comp -> new (the smallest id of the anchor's star; identity rows kept).
    g = accepted_df.select("anchor", F.explode("acc").alias("comp")).groupBy("anchor").agg(
        F.min("comp").alias("new"), F.collect_set("comp").alias("comps"))
    return g.select(F.explode("comps").alias("comp"), "new")


@stage_dataframe(write_format="parquet")
def pass_new_sizes_fn(map_df, sizes, spark=None, write_path=None):
    return map_df.join(sizes, on="comp", how="left").select("new", F.coalesce("size", F.lit(1)).cast("long").alias("size"))


@stage_dataframe(write_format="parquet")
def pass_new_sizes_g_fn(new_sizes, spark=None, write_path=None):
    return new_sizes.groupBy(F.col("new").alias("comp")).agg(F.sum("size").alias("size"))


@stage_dataframe(write_format="parquet")
def pass_sizes_fn(sizes, map_df, new_sizes_g, spark=None, write_path=None):
    return sizes.join(map_df.select("comp"), on="comp", how="left_anti").unionByName(new_sizes_g)


@stage_dataframe(write_format="parquet")
def pass_cum_a_fn(cum, map_df, spark=None, write_path=None):
    m = map_df.select(F.col("comp").alias("cur"), "new")
    return cum.join(m, on="cur", how="left").select("old", F.coalesce("new", "cur").alias("cur"))


@stage_dataframe(write_format="parquet")
def pass_cum_fn(cum_a, cum_prev, map_df, spark=None, write_path=None):
    # Components merged for the first time this tier (not yet in cum), minus the identity rows.
    fresh = map_df.filter(F.col("comp") != F.col("new")).join(cum_prev.select(F.col("old").alias("comp")), on="comp",
                                                              how="left_anti")
    return cum_a.unionByName(fresh.select(F.col("comp").alias("old"), F.col("new").alias("cur")))


@stage_dataframe(write_format="parquet")
def pass_live_fn(sized, cands, spark=None, write_path=None):
    # Links still touching 2+ components carry on to the next pass.
    return sized.join(cands.select("link"), on="link", how="left_semi").drop("size")


@stage_dataframe(write_format="parquet")
def pass_remap_fn(live, map_df, spark=None, write_path=None):
    m = map_df.select(F.col("comp").alias("c0"), "new")
    return live.join(m, live["comp"] == m["c0"], how="left").select(
        "link", F.coalesce("new", "comp").alias("comp"), "m", "sum_ns", "rate", "ha", "hb")


@stage_dataframe(write_format="parquet")
def pass_regroup_fn(remapped, spark=None, write_path=None):
    return remapped.groupBy("link", "comp").agg(F.sum("m").alias("m"), F.sum("sum_ns").alias("sum_ns"),
                                                F.max("rate").alias("rate"), F.max("ha").alias("ha"),
                                                F.max("hb").alias("hb"))


@stage_dataframe(write_format="parquet")
def tier_node_comp_a_fn(node_comp, cum, spark=None, write_path=None):
    return node_comp.join(cum.select(F.col("old").alias("comp"), "cur"), on="comp", how="left").select(
        "node_id", F.coalesce("cur", "comp").alias("comp"))


@stage_dataframe(write_format="parquet")
def tier_node_comp_fn(nc_a, node_comp_prev, cum, spark=None, write_path=None):
    # Nodes that were alone and merged this tier: their own id is a merged component id.
    fresh = cum.join(node_comp_prev.select(F.col("node_id").alias("old")), on="old", how="left_anti")
    return nc_a.unionByName(fresh.select(F.col("old").alias("node_id"), F.col("cur").alias("comp")))


@stage_dataframe(write_format="parquet")
def empty_fn(schema, spark=None, write_path=None):
    return spark.createDataFrame([], schema)


node_comp = empty_fn("node_id string, comp string", spark=spark, write_path=f"{RUN_PATH}/tier_0/node_comp")
sizes = empty_fn("comp string, size long", spark=spark, write_path=f"{RUN_PATH}/tier_0/sizes")
pass_log = []
for t in range(1, N_TIERS + 1):
    tp = f"{RUN_PATH}/tier_{t}"
    limit = _NO_LIMIT if ADD_LIMIT[t] is None else ADD_LIMIT[t]
    cc = tier_cc_fn(tier_cc0_fn(links.filter(F.col("tier") == t), node_comp, spark=spark, write_path=f"{tp}/cc0"),
                    spark=spark, write_path=f"{tp}/pass_01/cc")
    cum = empty_fn("old string, cur string", spark=spark, write_path=f"{tp}/pass_00/cum")
    for p in range(1, MAX_PASSES + 1):
        pp = f"{tp}/pass_{p:02d}"
        sized = pass_sized_fn(cc, sizes, spark=spark, write_path=f"{pp}/sized")
        cands = pass_cands_fn(sized, spark=spark, write_path=f"{pp}/cands")
        chk = pass_checked_fn(cands, TOTAL_CAP, limit, spark=spark, write_path=f"{pp}/checked")
        roles = pass_roles_fn(chk, spark=spark, write_path=f"{pp}/roles")
        elig = pass_eligible_fn(roles, spark=spark, write_path=f"{pp}/eligible")
        givers = pass_givers_fn(roles, elig, spark=spark, write_path=f"{pp}/givers")
        ok = pass_ok_anchor_fn(pass_ok_fn(chk, elig, spark=spark, write_path=f"{pp}/ok"), givers, spark=spark,
                               write_path=f"{pp}/ok_anchor")
        acc = pass_accept_fn(ok, TOTAL_CAP, spark=spark, write_path=f"{pp}/accepted")
        mp = pass_map_fn(acc, spark=spark, write_path=f"{pp}/map")
        _st = {r["status"]: r["n"] for r in pass_stats_fn(chk, spark=spark, write_path=f"{pp}/stats").collect()}
        _n_map = mp.count()
        _anchors = mp.filter(F.col("comp") == F.col("new")).count()
        pass_log.append({"tier": t, "pass": p, "candidates": sum(_st.values()), **_st, "links_merged": acc.count(),
                         "stars": _anchors, "components_merged": _n_map})
        print(f"  tier {t} pass {p}: {sum(_st.values()):,} candidates {_st}, {_anchors:,} merged components formed")
        if _n_map == 0:
            break
        ns = pass_new_sizes_g_fn(pass_new_sizes_fn(mp, sizes, spark=spark, write_path=f"{pp}/new_sizes"),
                                 spark=spark, write_path=f"{pp}/new_sizes_g")
        sizes = pass_sizes_fn(sizes, mp, ns, spark=spark, write_path=f"{pp}/sizes")
        cum = pass_cum_fn(pass_cum_a_fn(cum, mp, spark=spark, write_path=f"{pp}/cum_a"), cum, mp, spark=spark,
                          write_path=f"{pp}/cum")
        live = pass_live_fn(sized, cands, spark=spark, write_path=f"{pp}/live")
        cc = pass_regroup_fn(pass_remap_fn(live, mp, spark=spark, write_path=f"{pp}/remap"), spark=spark,
                             write_path=f"{tp}/pass_{p + 1:02d}/cc")
    else:
        print(f"  tier {t}: MAX_PASSES ({MAX_PASSES}) reached with merges still possible")
    nc_a = tier_node_comp_a_fn(node_comp, cum, spark=spark, write_path=f"{tp}/node_comp_a")
    node_comp = tier_node_comp_fn(nc_a, node_comp, cum, spark=spark, write_path=f"{tp}/node_comp")
pass_log = pd.DataFrame(pass_log).fillna(0)

# COMMAND ----------

# MAGIC %md ## 5. What each tier did

# COMMAND ----------

_show(pass_log, "every pass: candidates by outcome (merge / partial / refused_cap / refused_limit); links merged, "
               "stars formed (an anchor and what it absorbed), components merged")
n_linked = node_sources.count()  # one row per node in a key of 2-16


@stage_dataframe(write_format="parquet")
def tier_sizes_fn(node_comp_df, spark=None, write_path=None):
    # node_comp holds every node but the one each component is named after: size = rows + 1.
    return node_comp_df.groupBy("comp").agg((F.count("*") + 1).alias("size"))


def _tier_summary(t):
    s = tier_sizes_fn(_read(f"{RUN_PATH}/tier_{t}/node_comp"), spark=spark, write_path=f"{RUN_PATH}/tier_{t}/sizes_check")
    r = s.agg(F.count("*").alias("components_2plus"), F.sum("size").alias("nodes_in_2plus"),
              F.max("size").alias("largest")).first()
    return {"tier": t, "components_2plus": r["components_2plus"], "nodes_in_2plus": r["nodes_in_2plus"] or 0,
            "linked_nodes_alone": n_linked - (r["nodes_in_2plus"] or 0), "largest": r["largest"]}


tier_summary = pd.DataFrame([_tier_summary(t) for t in range(1, N_TIERS + 1)])
_show(tier_summary, f"after each tier ({n_linked:,} nodes in a key of 2-16): components of 2+, largest, linked nodes still alone")

# COMMAND ----------

# MAGIC %md ## 6. The result table, and sizes vs IDGraph5 and IDGraph5_targeted_giant on the same nodes

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def final_nodes_fn(scope_df, node_comp_df, spark=None, write_path=None):
    return scope_df.join(node_comp_df, on="node_id", how="left").select(
        F.col("node_id").alias("id"), "type", F.coalesce("comp", "node_id").alias("component"))


@stage_dataframe(write_format="parquet")
def final_sizes_fn(nodes_df, spark=None, write_path=None):
    return nodes_df.groupBy("component").agg(F.count("*").alias("component_size"))


@stage_dataframe(write_format="delta")
def result_fn(nodes_df, sizes_df, spark=None, write_path=None):
    return nodes_df.join(sizes_df, on="component").select("id", "type", "component", "component_size")


@stage_dataframe(write_format="parquet")
def scoped_result_fn(result_df, scope_df, spark=None, write_path=None):
    # Another graph's components restricted to this build's nodes (whole components: both are built on IDGraph5's).
    return result_df.join(scope_df.select(F.col("node_id").alias("id")), on="id").select("component", "component_size")


@stage_dataframe(write_format="parquet")
def comp_sizes_fn(scoped_df, spark=None, write_path=None):
    return scoped_df.groupBy("component").agg(F.max("component_size").alias("component_size"))


_fn = final_nodes_fn(scope_nodes, node_comp, spark=spark, write_path=f"{RUN_PATH}/cc_output/nodes")
_fs = final_sizes_fn(_fn, spark=spark, write_path=f"{RUN_PATH}/cc_output/component_sizes")
result = result_fn(_fn, _fs, spark=spark, write_path=RESULT_PATH)

_edges = [1, 2, 3, 4, 5, 10, 20, 50, 100, 1000, 10000, GIANT_MIN_SIZE]


@stage_dataframe(write_format="parquet")
def size_table_fn(sizes_df, spark=None, write_path=None):
    return sizes_df.groupBy(_bucket("component_size", _edges).alias("size")).agg(
        F.count("*").alias("components"), F.sum("component_size").alias("nodes"))


def _size_table(sizes_df, graph):
    t = size_table_fn(sizes_df, spark=spark, write_path=f"{RUN_PATH}/compare/size_table_{graph}").toPandas()
    return t.assign(graph=graph, components_M=t["components"] / 1e6, nodes_M=t["nodes"] / 1e6,
                    nodes_pct=100 * t["nodes"] / t["nodes"].sum())


_cmp = [("IDGraph5", SOURCE_RESULT_PATH), ("IDGraph5_targeted_giant", BASELINE_RESULT_PATH)]
_sz = {g: comp_sizes_fn(scoped_result_fn(spark.read.format("delta").load(p), scope_nodes, spark=spark,
                                         write_path=f"{GRAPH_ROOT}/compare/{g}_scoped"),
                        spark=spark, write_path=f"{GRAPH_ROOT}/compare/{g}_sizes") for g, p in _cmp}
_sz["tiered"] = _fs
size_compare = pd.concat([_size_table(s, g) for g, s in _sz.items()]).pipe(_by_bucket, ["graph", "size"])[
    ["graph", "size", "components_M", "nodes_M", "nodes_pct"]]
_show(size_compare.round(4), f"components by size on the same nodes ({SCOPE}); nodes_pct = % of the scope's nodes")
_show(_fs.orderBy(F.desc("component_size")).limit(10).toPandas(), "tiered: 10 largest components")

# COMMAND ----------

# MAGIC %md ## 7. Links for the graph eval
# MAGIC As IDGraph_Build_Targeted: per source, every pair of nodes sharing a key and ending in the same component
# MAGIC (2 .. GIANT_MIN_SIZE-1 nodes, sampled by the eval's hash at EVAL_SAMPLE_PCT), with `key_size` = the key's nodes
# MAGIC as the source gave it (the smallest if the pair shares several keys of the source). A sample build writes every
# MAGIC component (EVAL_SAMPLE_PCT = 100): it is already a sample.

# COMMAND ----------


_eval_root = f"{RUN_PATH}/eval_pairs_kb/sample{EVAL_SAMPLE_PCT}"
_ec = eval_comp_fn(memberships, result, spark=spark, write_path=f"{_eval_root}/comp")
_em = eval_members_fn(_ec, key_sizes, spark=spark, write_path=f"{_eval_root}/members")
eval_pairs = {v: eval_pairs_fn(eval_pairs_raw_fn(_em, v, spark=spark, write_path=f"{_eval_root}/pairs_raw_{v}"),
                               spark=spark, write_path=f"{_eval_root}/pairs_{v}") for v, _ in VIA_KEY_COLS}
for _v, _p in eval_pairs.items():
    print(f"{_v}: {_p.count():,} pairs -> {_eval_root}/pairs_{_v}")

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

for _name, _df in [("class_rates", class_rates), ("pass_log", pass_log), ("tier_summary", tier_summary),
                   ("size_compare", size_compare)]:
    print(f"--- {_name} ---")
    print(_df.to_csv(index=False))

# COMMAND ----------

# MAGIC %md ## Next: graph eval
# MAGIC Judge the result with `IDGraph_Graph_Eval_Databricks.py`, MODEL_PATH = the IDGraph5 states model (comparison
# MAGIC only, never in the build). A sample build: SAMPLE_PCT = 100 and three runs on the same nodes, GRAPH_NAME =
# MAGIC `IDGraph5_tiered_sample15g` (widget TIERED_RUN = this RUN_TAG), `IDGraph5_on_sample15g` and
# MAGIC `IDGraph5_targeted_giant_on_sample15g`. Per-tier components are in `tier_<t>/node_comp`.
