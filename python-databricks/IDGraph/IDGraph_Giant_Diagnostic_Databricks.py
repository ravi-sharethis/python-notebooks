# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- giant component diagnostic: what holds it together, and which rule breaks it
# MAGIC
# MAGIC The graph = every source key with 2 .. MAX_FANOUT nodes (minus DENYLIST); star or clique, every member of a
# MAGIC key ends up connected, so components are exactly those of the node-key membership graph. The giant =
# MAGIC components of GIANT_MIN_SIZE+ nodes in `cc_output/result`.
# MAGIC
# MAGIC 1. **The giant**: components, nodes, type mix.
# MAGIC 2. **Its keys vs the rest of the graph**: by source, group size, most nodes of one type in the key, HEMs in the key.
# MAGIC 3. **Its nodes vs the rest**: keys per node per source (high = a hub that can stitch many keys together),
# MAGIC    and the top hubs.
# MAGIC 4. **Rules**: each rule drops memberships, then connected components are re-run on the giant only
# MAGIC    (on its keys, by min-label propagation, each round saved). Per rule: largest component left, nodes still in giant-size components, nodes left
# MAGIC    alone, and the share of keys the rule would drop outside the giant (its cost on the rest of the graph,
# MAGIC    to be judged later with `IDGraph_Graph_Eval_Databricks.py` on a rebuild).
# MAGIC
# MAGIC 5. **Compare with the 32/10 giant** (if OLD_RESULT_PATH is set): 16/6 keeps a subset of 32/10's links, so
# MAGIC    the 16/6 giant sits inside the 32/10 giant. Split the 32/10 giant into the core still in the 16/6 giant and
# MAGIC    the part that fell off; their keys (at the 32 cap: core only / fell off only / spanning both) and hubs.
# MAGIC 6. **Ties at the cut** (TIE_CUTS): each key rule as a node check keeps the top k nodes of its type in the key,
# MAGIC    ranked by sources the node is in (more first), then its keys in this source (fewer first). How often the
# MAGIC    k-th and (k+1)-th nodes tie, so the pick falls to the hash tie-break (journal section 21).
# MAGIC
# MAGIC Rule "as built" must give back the giant exactly (check). Affinity is not used here.
# MAGIC
# MAGIC **Setup**: no GraphFrames needed (it killed the driver on the giant even run on keys only).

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

import functools
import hashlib
import os
import sys

# In a Databricks Git folder the working directory is this notebook's folder;
# staging_df.py lives one level up, in python-databricks/.
sys.path.append(os.path.abspath(".."))

from pyspark.sql import functions as F
from staging_df import _path_exists, stage_dataframe

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import pandas as pd

GRAPH_ROOT = "s3://data-science-research/ravi/IDGraph5"
BUILD_OUTPUT_PATH = f"{GRAPH_ROOT}/build_output"
RESULT_PATH = f"{GRAPH_ROOT}/cc_output/result"  # delta: id, component, component_size
OUT_PATH = f"{GRAPH_ROOT}/giant_diagnostic"

# Must match the build of GRAPH_ROOT (IDGraph5 = 16/6).
MAX_FANOUT = 16
VIA_KEY_COLS = [("id5", "individual_id5"), ("tapad", "individual_id_tapad"), ("liid", "liid")]
DENYLIST = {
    "tapad": {
        "No8xjSC1%2BF8tmUR6x2oK%2BwN5kOn4r6EQMogME9KNx4Ef6i2iPbTIaEY8POYimlBf",
    },
}
GIANT_MIN_SIZE = 100_001
# Connected components (section 5): stop after this many rounds if labels still change (then it raises).
MAX_CC_ROUNDS = 60
TOP_HUBS = 20
# The looser build to compare with (IDGraph4 = 32/10); "" skips section 6.
OLD_RESULT_PATH = "s3://data-science-research/ravi/IDGraph4/cc_output/result"
OLD_MAX_FANOUT = 32
# Affinity matches (labels only, never used to link), for section 5c; [] skips it. Same sets as the graph eval.
LABEL_PATHS = [
    f"{GRAPH_ROOT}/component_quality/tune/matched_nodes",
    f"{GRAPH_ROOT}/component_quality/holdout/matched_nodes",
]
# Section 5d: the states model of the graph eval notebook run on IDGraph5 (states_model + states_model_vocab), and
# that run's per-component scores as the baseline. Section 5d is skipped until the model exists.
EVAL_ROOT = "s3://data-science-research/ravi/IDGraph_eval/IDGraph5/sample15"
EVAL_SAMPLE_PCT = 15  # must match EVAL_ROOT: the same pieces-sample hash as the eval

# Node types counted per key (section 3 tables, and the conditions below): column n_<name> = nodes of these types
# in the key. IDFA / AAID are counted for the tables only: their counts show no giant-vs-rest difference.
COUNT_TYPES = {"TTD": ["TTD"], "ST": ["ST"], "IDFA": ["HARDWARE_IDFA"], "AAID": ["HARDWARE_ANDROID_AD_ID"]}
# Each condition keeps the memberships where it is true (columns: see memberships_fn, plus n_<name>). Every
# condition gets a row in the cost table (each on its own, no connected components). RULES are what gets run: each
# combines conditions by name and costs one connected-components run on the giant.
CONDITIONS = {
    "HEM < 4 per key": F.col("n_hem") < 4,
    # liid uncapped beyond MAX_FANOUT: liid keys of every size are equally often in the giant.
    "key size: tapad < 8, id5 < 12": (
        ((F.col("source") == "tapad") & (F.col("n_distinct") < 8))
        | ((F.col("source") == "id5") & (F.col("n_distinct") < 12))
        | (F.col("source") == "liid")
    ),
    # id5 and tapad nodes are always in 1 key, so this only bites liid: a node in 2+ liid keys loses all of them.
    "liid node in < 2 keys": (F.col("source") != "liid") | (F.col("node_keys") < 2),
    # The same, for MAIDs only (the top hubs are all MAIDs in 7-9 liid keys). Cost table only for now.
    "liid MAID in < 2 keys": (F.col("source") != "liid") | (F.col("node_keys") < 2)
                             | ~F.col("type").isin("HARDWARE_IDFA", "HARDWARE_ANDROID_AD_ID"),
    "ST < 2 per key": F.col("n_ST") < 2,
    # id5 only: TTD < 2 hits 25% of the giant's id5 keys vs 5% outside. For liid, 2+ TTD is normal (hits 92% vs 87%).
    "id5 key: TTD < 2": (F.col("source") != "id5") | (F.col("n_TTD") < 2),
    # tapad's TTD signal is weak (34% of giant keys vs 17% outside). Cost table only for now.
    "tapad key: TTD < 3": (F.col("source") != "tapad") | (F.col("n_TTD") < 3),
}
# Removed after the 2026-12-14 cost table: "any type < 4" and "TTD < 4 per key". Alone they leave 72% / 32% of the
# giant's nodes with no link, and hit 37% / 7% of keys outside the giant (all 7 together: 83% of the giant's nodes
# left alone, largest piece 36 nodes). No generic TTD condition: 2+ TTD is normal for liid keys (journal sec 18).
_TARGETED = ["HEM < 4 per key", "liid node in < 2 keys", "ST < 2 per key", "id5 key: TTD < 2"]
# "targeted + size caps" (2026-12-16): giant gone (every piece < 100 nodes) but 57% of its nodes left alone, and the
# size caps alone strand 34%. "targeted" tests whether the giant still breaks without them. The finished run is read
# back from S3, so it only adds its row to the table.
RULE_SETS = {
    "targeted": _TARGETED,
    "targeted + size caps": _TARGETED + ["key size: tapad < 8, id5 < 12"],
}
RULES = {n: functools.reduce(lambda a, b: a & b, [CONDITIONS[c] for c in cs]) for n, cs in RULE_SETS.items()}
# Section 5b looks inside the pieces this rule set breaks the giant into ("" skips it). Must be in RULE_SETS.
INSPECT_RULE = "targeted"
# Section 7: each key rule as a node check keeps the top k nodes of the type in the key; rule -> (which memberships
# it ranks, the rule's own k). {} skips section 7. Ties are tabulated at every k in TIE_KS.
TIE_CUTS = {
    "HEM < 4 per key": (F.col("type").startswith("HEM_"), 3),
    "ST < 2 per key": (F.col("type") == "ST", 1),
    "id5 key: TTD < 2": ((F.col("source") == "id5") & (F.col("type") == "TTD"), 1),
}
TIE_KS = [1, 2, 3, 4, 5]

_inputs = [RESULT_PATH] + ([OLD_RESULT_PATH] if OLD_RESULT_PATH else []) + LABEL_PATHS + [f"{BUILD_OUTPUT_PATH}/{v}_{t}" for v, _ in VIA_KEY_COLS for t in ("filtered_base", "fanout")]
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
print(f"giant diagnostic on {GRAPH_ROOT} (fan-out cap {MAX_FANOUT}), {len(RULES)} rules -> {OUT_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------


def _read(path):
    return spark.read.parquet(path).drop("slice")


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


# COMMAND ----------

# MAGIC %md ## 1. Memberships: every (source, key, node) that links, tagged with giant or not

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def memberships_one_fn(via_label, key_col, max_fanout, spark=None, write_path=None):
    base = _read(f"{BUILD_OUTPUT_PATH}/{via_label}_filtered_base").select("node_id", "type", F.col(key_col).alias("key"))
    deny = DENYLIST.get(via_label, set())
    if deny:
        base = base.filter(~F.col("key").isin(list(deny)))
    keys = _read(f"{BUILD_OUTPUT_PATH}/{via_label}_fanout").select(F.col(key_col).alias("key"), "n_distinct").filter(
        (F.col("n_distinct") >= 2) & (F.col("n_distinct") <= max_fanout))
    return base.join(keys, on="key").select(F.lit(via_label).alias("source"), F.col("key").cast("string"), "node_id",
                                            "type", "n_distinct")


def _union(parts):
    m = parts[0]
    for p in parts[1:]:
        m = m.unionByName(p)
    return m


# Each group-by and join is staged on its own: a restart resumes from the last finished step, and every shuffle
# reads materialized input (one combined plan here stalled).
@stage_dataframe(write_format="parquet")
def giant_nodes_fn(result_df, spark=None, write_path=None):
    # Only the giant's nodes (~700M) -- the full result (4.9B) never enters a join.
    return result_df.filter(F.col("component_size") >= GIANT_MIN_SIZE).select(F.col("id").alias("node_id"))


@stage_dataframe(write_format="parquet")
def key_stats_fn(parts, spark=None, write_path=None):
    # Per key: most nodes of one type, HEMs, distinct types.
    per_type = _union(parts).groupBy("source", "key", "type").agg(F.count("*").alias("n"))
    return per_type.groupBy("source", "key").agg(
        F.max("n").alias("max_same_type"),
        F.sum(F.when(F.col("type").startswith("HEM_"), F.col("n")).otherwise(0)).alias("n_hem"),
        F.count("*").alias("n_types"),
    )


@stage_dataframe(write_format="parquet")
def node_stats_fn(parts, spark=None, write_path=None):
    # Per node and source: linking keys.
    return _union(parts).groupBy("source", "node_id").agg(F.count("*").alias("node_keys"))


@stage_dataframe(write_format="parquet", partitionby=["giant"])
def memberships_fn(parts, key_stats, node_stats, giant_df, spark=None, write_path=None):
    return (
        _union(parts).join(key_stats, on=["source", "key"]).join(node_stats, on=["source", "node_id"])
        .join(giant_df.withColumn("giant", F.lit(True)), on="node_id", how="left")
        .fillna(False, subset=["giant"])
    )


result = spark.read.format("delta").load(RESULT_PATH)
giant_nodes = giant_nodes_fn(result, spark=spark, write_path=f"{OUT_PATH}/giant_nodes")
_parts = [memberships_one_fn(v, k, MAX_FANOUT, spark=spark, write_path=f"{OUT_PATH}/memberships_{v}") for v, k in VIA_KEY_COLS]
key_stats = key_stats_fn(_parts, spark=spark, write_path=f"{OUT_PATH}/key_stats")
node_stats = node_stats_fn(_parts, spark=spark, write_path=f"{OUT_PATH}/node_stats")
# The giant= partition folders read back as the strings "true"/"false"; cast back to boolean.
memberships = memberships_fn(_parts, key_stats, node_stats, giant_nodes, spark=spark, write_path=f"{OUT_PATH}/memberships"
                             ).withColumn("giant", F.col("giant").cast("boolean"))


# One row per key and one per node, staged once: every table below reads these instead of re-scanning memberships.
@stage_dataframe(write_format="parquet")
def keys_fn(memb_df, spark=None, write_path=None):
    return memb_df.groupBy("source", "key", "giant").agg(
        F.max("n_distinct").alias("n_distinct"), F.max("max_same_type").alias("max_same_type"),
        F.max("n_hem").alias("n_hem"), F.max("n_types").alias("n_types"))


def _node_table(memb_df, flag):
    # Per node: linking keys per source, all keys, and the sum of their sizes (upper bound on neighbours).
    return memb_df.groupBy("node_id", "type", flag).agg(
        F.count("*").alias("keys"), F.sum("n_distinct").alias("neighbours_upper"),
        *[F.sum((F.col("source") == v).cast("int")).alias(f"keys_{v}") for v, _ in VIA_KEY_COLS])


@stage_dataframe(write_format="parquet")
def nodes_fn(memb_df, spark=None, write_path=None):
    return _node_table(memb_df, "giant")


def _per_source(nodes_df, flag):
    # Long format: one row per (node, source it links in) with that source's key count.
    parts = [nodes_df.filter(F.col(f"keys_{v}") > 0).select(F.lit(v).alias("source"), F.col(f"keys_{v}").alias("node_keys"), flag)
             for v, _ in VIA_KEY_COLS]
    return _union(parts)


# Cast again: tables staged before this fix hold giant as a string.
keys = keys_fn(memberships, spark=spark, write_path=f"{OUT_PATH}/keys").withColumn("giant", F.col("giant").cast("boolean"))
nodes = nodes_fn(memberships, spark=spark, write_path=f"{OUT_PATH}/nodes").withColumn("giant", F.col("giant").cast("boolean"))


@stage_dataframe(write_format="parquet")
def type_counts_fn(memb_df, spark=None, write_path=None):
    # Per key: nodes of each COUNT_TYPES group.
    return memb_df.groupBy("source", "key").agg(
        *[F.sum(F.col("type").isin(ts).cast("int")).alias(f"n_{n}") for n, ts in COUNT_TYPES.items()])


type_counts = type_counts_fn(memberships, spark=spark, write_path=f"{OUT_PATH}/type_counts_" + "_".join(COUNT_TYPES))

# COMMAND ----------

# MAGIC %md ## 2. The giant: components, nodes, type mix

# COMMAND ----------

_giants = result.filter(F.col("component_size") >= GIANT_MIN_SIZE)
_gc = _giants.groupBy("component").agg(F.count("*").alias("nodes")).toPandas().sort_values("nodes", ascending=False)
_n_all = result.count()
_show(_gc.assign(nodes_M=_gc["nodes"] / 1e6, pct_of_graph=100 * _gc["nodes"] / _n_all).drop(columns="nodes").round(2),
      f"giant components ({GIANT_MIN_SIZE:,}+ nodes); graph = {_n_all / 1e6:,.1f}M nodes")
GIANT_NODES = int(_gc["nodes"].sum())

# Node types come from the memberships (every giant node has one), the rest of the graph for comparison.
_types = nodes.groupBy("giant", "type").count().toPandas()
_types = _types.pivot(index="type", columns="giant", values="count").fillna(0)
_types = pd.DataFrame({"giant_pct": 100 * _types[True] / _types[True].sum(),
                       "rest_linked_pct": 100 * _types[False] / _types[False].sum()}).reset_index()
_show(_types.sort_values("giant_pct", ascending=False).round(1), "node type mix: giant vs the rest of the linked graph")

# COMMAND ----------

# MAGIC %md ## 3. The giant's keys vs the rest

# COMMAND ----------

def _key_table(col, edges, df=None):
    pdf = (keys if df is None else df).groupBy("source", _bucket(col, edges).alias(col), "giant").count().toPandas()
    pdf = pdf.pivot_table(index=["source", col], columns="giant", values="count", fill_value=0).reset_index()
    tot = pdf.groupby("source")[[True, False]].transform("sum")
    return pd.DataFrame({
        "source": pdf["source"], col: pdf[col],
        "giant_keys_K": pdf[True] / 1e3, "giant_pct": 100 * pdf[True] / tot[True],
        "rest_keys_K": pdf[False] / 1e3, "rest_pct": 100 * pdf[False] / tot[False],
        "pct_of_these_keys_in_giant": 100 * pdf[True] / (pdf[True] + pdf[False]),
    }).pipe(_by_bucket, ["source", col])


_show(_key_table("n_distinct", [2, 3, 4, 5, 7, 9, 13]).round(1), "keys by group size: giant vs rest (% within source)")
_show(_key_table("max_same_type", [1, 2, 3, 4, 5, 9]).round(1), "keys by most nodes of one type in the key")
_show(_key_table("n_hem", [0, 1, 2, 3, 4, 9]).round(1), "keys by HEMs in the key")
_show(_key_table("n_types", [1, 2, 3, 4]).round(1), "keys by distinct node types in the key")

# Per-type counts behind the TTD / ST / IDFA / AAID conditions.
_keys_tc = keys.join(type_counts, on=["source", "key"])
_type_tables = {_n: _key_table(f"n_{_n}", [0, 1, 2, 3, 4], _keys_tc).round(1) for _n in COUNT_TYPES}
for _n, _t in _type_tables.items():
    _show(_t, f"keys by {_n} nodes in the key")

# COMMAND ----------

# MAGIC %md ## 4. The giant's nodes vs the rest: linking keys per node, per source

# COMMAND ----------

_dt = _per_source(nodes, "giant").groupBy("source", _bucket("node_keys", [1, 2, 3, 4, 8, 16, 64]).alias("node_keys"), "giant").count().toPandas()
_dt = _dt.pivot_table(index=["source", "node_keys"], columns="giant", values="count", fill_value=0).reset_index()
_tot = _dt.groupby("source")[[True, False]].transform("sum")
_dt = pd.DataFrame({"source": _dt["source"], "node_keys": _dt["node_keys"],
                    "giant_nodes_M": _dt[True] / 1e6, "giant_pct": 100 * _dt[True] / _tot[True],
                    "rest_nodes_M": _dt[False] / 1e6, "rest_pct": 100 * _dt[False] / _tot[False]})
_show(_dt.pipe(_by_bucket, ["source", "node_keys"]).round(2), "nodes by linking keys per source: giant vs rest")

_hubs = nodes.filter(F.col("giant")).drop("giant").orderBy(F.desc("keys")).limit(TOP_HUBS).toPandas()
_show(_hubs, f"top {TOP_HUBS} giant nodes by linking keys (neighbours_upper = sum of their keys' sizes)")

# COMMAND ----------

# MAGIC %md ## 5. Rules: re-run connected components on the giant with each rule applied

# COMMAND ----------


# Connected components on the person IDs (keys), not the nodes: a node with one kept key can't join anything, so
# only keys are labelled, linked through nodes in 2+ kept keys. Nodes get their key's component afterwards.
# Same components as running on nodes + keys, with ~130M vertices instead of ~830M.
@stage_dataframe(write_format="parquet")
def kept_fn(memb_df, cond, spark=None, write_path=None):
    # The giant's memberships that pass the rule; key_v = one id per (source, key).
    return memb_df.filter(F.col("giant") & cond).select(
        "node_id", F.concat(F.lit("key:"), F.col("source"), F.lit(":"), F.col("key")).alias("key_v"))


@stage_dataframe(write_format="parquet")
def key_links_fn(kept_df, spark=None, write_path=None):
    # Each node in 2+ kept keys links them all to its smallest key (a star: same connectivity, fewest edges).
    anchor = kept_df.groupBy("node_id").agg(F.min("key_v").alias("anchor"), F.count("*").alias("n_keys"))
    return (kept_df.join(anchor.filter(F.col("n_keys") >= 2), on="node_id")
            .filter(F.col("key_v") != F.col("anchor"))
            .select(F.col("key_v").alias("src"), F.col("anchor").alias("dst")).distinct())


@stage_dataframe(write_format="parquet")
def key_nbrs_fn(links_df, spark=None, write_path=None):
    # Links in both directions: src's label flows to dst.
    return links_df.unionByName(links_df.select(F.col("dst").alias("src"), F.col("src").alias("dst"))).distinct()


@stage_dataframe(write_format="parquet")
def cc_labels0_fn(kept_df, spark=None, write_path=None):
    return kept_df.select(F.col("key_v").alias("id")).distinct().withColumn("label", F.col("id"))


@stage_dataframe(write_format="parquet")
def cc_round_fn(labels_df, nbrs_df, spark=None, write_path=None):
    # Min-label propagation: take the smallest label among yourself and your neighbours, then your label's label
    # (pointer jumping, so long chains collapse fast). Labels only fall and always name a key in the same
    # component; at the fixed point every key holds its component's smallest key.
    nmin = (nbrs_df.join(labels_df.select(F.col("id").alias("src"), F.col("label").alias("nl")), on="src")
            .groupBy(F.col("dst").alias("id")).agg(F.min("nl").alias("nmin")))
    step = labels_df.join(nmin, on="id", how="left").select(
        "id", F.col("label").alias("old"), F.least("label", F.coalesce("nmin", "label")).alias("l1"))
    jump = step.select(F.col("id").alias("l1"), F.col("l1").alias("l2"))
    return step.join(jump, on="l1", how="left").select(
        "id", F.least("l1", F.coalesce("l2", "l1")).alias("label"), "old").select(
        "id", "label", (F.col("label") != F.col("old")).cast("int").alias("changed"))


@stage_dataframe(write_format="parquet")
def key_cc_fn(kept_df, links_df, spark=None, write_path=None):
    # Each round is saved under <write_path>_rounds/NNN: a restart resumes from the last saved round, and the driver
    # only ever plans one round (GraphFrames' own loop killed it).
    nbrs = key_nbrs_fn(links_df, spark=spark, write_path=f"{write_path}_nbrs")
    labels = cc_labels0_fn(kept_df, spark=spark, write_path=f"{write_path}_rounds/000")
    for r in range(1, MAX_CC_ROUNDS + 1):
        labels = cc_round_fn(labels.select("id", "label"), nbrs, spark=spark, write_path=f"{write_path}_rounds/{r:03d}")
        changed = labels.agg(F.sum("changed")).first()[0] or 0
        print(f"  connected components round {r}: {changed:,} keys changed label")
        if changed == 0:
            return labels.select(F.col("id").alias("key_v"), F.col("label").alias("component"))
    raise RuntimeError(f"connected components did not converge in {MAX_CC_ROUNDS} rounds; raise MAX_CC_ROUNDS and rerun")


@stage_dataframe(write_format="parquet")
def rule_cc_fn(kept_df, key_cc_df, giant_df, spark=None, write_path=None):
    # Every giant node: the component of its kept keys (all the same), or its own if it has none.
    node_comp = kept_df.join(key_cc_df, on="key_v").groupBy("node_id").agg(F.min("component").alias("component"))
    return (giant_df.select("node_id").join(node_comp, on="node_id", how="left")
            .select("node_id", F.coalesce(F.concat(F.lit("k:"), F.col("component")),
                                          F.concat(F.lit("n:"), F.col("node_id"))).alias("component")))


@stage_dataframe(write_format="parquet")
def rule_sizes_fn(cc_df, spark=None, write_path=None):
    return cc_df.groupBy("component").agg(F.count("*").alias("size"))


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


@stage_dataframe(write_format="parquet")
def rest_hits_fn(memb_df, spark=None, write_path=None):
    # Per key outside the giant: 1 if the rule drops any of its memberships -- every rule in one pass.
    return memb_df.filter(~F.col("giant")).groupBy("source", "key").agg(
        *[F.max((~c).cast("int")).alias(f"hit_{_slug(n)}") for n, c in RULES.items()])


@stage_dataframe(write_format="parquet", partitionby=["giant"])
def rule_inputs_fn(memb_df, type_counts, spark=None, write_path=None):
    # Memberships plus every column the conditions read: n_<name> per key.
    return memb_df.join(type_counts, on=["source", "key"])


if RULES or CONDITIONS:
    # Staged once: the cost table, the rest-of-graph pass and the connected-components run all read it.
    _memb_rules = rule_inputs_fn(memberships, type_counts, spark=spark,
                                 write_path=f"{OUT_PATH}/rule_inputs_" + "_".join(COUNT_TYPES)
                                 ).withColumn("giant", F.col("giant").cast("boolean"))


# What each condition costs on its own, without connected components: one pass per table, every condition at once.
# "all conditions" = every condition together, for comparison with the connected-components run.
_COST = {**CONDITIONS, "all conditions": functools.reduce(lambda a, b: a & b, CONDITIONS.values())} if CONDITIONS else {}
_COST_TAG = hashlib.md5("|".join(_COST).encode()).hexdigest()[:8]


@stage_dataframe(write_format="parquet")
def cost_keys_fn(memb_df, spark=None, write_path=None):
    # Per key: 1 if the condition drops any of its memberships.
    return memb_df.groupBy("source", "key", "giant").agg(
        *[F.max((~c).cast("int")).alias(f"hit_{_slug(n)}") for n, c in _COST.items()])


@stage_dataframe(write_format="parquet")
def cost_nodes_fn(memb_df, spark=None, write_path=None):
    # Per giant node: 1 if the condition drops all of its memberships (it is then certainly left alone).
    return memb_df.filter(F.col("giant")).groupBy("node_id").agg(
        *[F.min((~c).cast("int")).alias(f"lost_{_slug(n)}") for n, c in _COST.items()])


if _COST:
    _ck = cost_keys_fn(_memb_rules, spark=spark, write_path=f"{OUT_PATH}/rules/cost_keys_{_COST_TAG}")
    _cn = cost_nodes_fn(_memb_rules, spark=spark, write_path=f"{OUT_PATH}/rules/cost_nodes_{_COST_TAG}")
    _kc = _ck.groupBy("giant").agg(F.count("*").alias("n"), *[F.sum(f"hit_{_slug(n)}").alias(n) for n in _COST]).toPandas().set_index("giant")
    _nc = _cn.agg(*[F.sum(f"lost_{_slug(n)}").alias(n) for n in _COST]).toPandas().iloc[0]
    rule_costs = pd.DataFrame([{
        "condition": n,
        "giant_keys_hit_pct": 100 * _kc.loc[True, n] / _kc.loc[True, "n"],
        "giant_nodes_lose_all_pct": 100 * _nc[n] / GIANT_NODES,
        "rest_keys_hit_pct": 100 * _kc.loc[False, n] / _kc.loc[False, "n"],
    } for n in _COST])
    _show(rule_costs.round(2), "each condition on its own (no connected components): keys hit = lose at least one "
                               "membership; nodes lose all = certainly left alone (a floor on left_alone_pct)")

if RULES:
    _hits = rest_hits_fn(_memb_rules, spark=spark, write_path=f"{OUT_PATH}/rules/rest_hits_" + "_".join(map(_slug, RULES)))
    _hit_counts = _hits.agg(F.count("*").alias("n"), *[F.sum(f"hit_{_slug(n)}").alias(n) for n in RULES]).toPandas().iloc[0]
_rows = []
_size_dists = {}
_rule_out = {}  # rule -> (kept, cc, sizes), for section 5b
for _name, _cond in RULES.items():
    _rp = f"{OUT_PATH}/rules/{_slug(_name)}"
    _kept = kept_fn(_memb_rules, _cond, spark=spark, write_path=f"{_rp}/kept")
    _links = key_links_fn(_kept, spark=spark, write_path=f"{_rp}/key_links")
    _kcc = key_cc_fn(_kept, _links, spark=spark, write_path=f"{_rp}/key_cc")
    _cc = rule_cc_fn(_kept, _kcc, giant_nodes, spark=spark, write_path=f"{_rp}/cc")
    _sz = rule_sizes_fn(_cc, spark=spark, write_path=f"{OUT_PATH}/rules/{_slug(_name)}/sizes")
    _rule_out[_name] = (_kept, _cc, _sz)
    _s = _sz.agg(
        F.max("size").alias("largest"),
        F.sum(F.when(F.col("size") >= GIANT_MIN_SIZE, F.col("size")).otherwise(0)).alias("in_giants"),
        F.sum((F.col("size") >= GIANT_MIN_SIZE).cast("long")).alias("n_giants"),
        F.sum(F.when(F.col("size") == 1, 1).otherwise(0)).alias("alone"),
        F.sum(((F.col("size") >= 2) & (F.col("size") < GIANT_MIN_SIZE)).cast("long")).alias("n_ordinary"),
    ).toPandas().iloc[0]
    # Size distribution of what the giant broke into, and the largest pieces.
    _dist = _sz.groupBy(_bucket("size", [1, 2, 3, 4, 5, 10, 100, 1000, 10000]).alias("size")).agg(
        F.count("*").alias("components"), F.sum("size").alias("nodes")).toPandas()
    _dist = pd.DataFrame({"size": _dist["size"], "components_M": _dist["components"] / 1e6,
                          "nodes_M": _dist["nodes"] / 1e6, "nodes_pct": 100 * _dist["nodes"] / GIANT_NODES})
    _size_dists[_name] = _dist.pipe(_by_bucket, ["size"]).round(3)
    _show(_size_dists[_name], f"{_name}: the giant's nodes by size of the component they end up in")
    _show(_sz.orderBy(F.desc("size")).limit(10).toPandas(), f"{_name}: 10 largest components")
    _rows.append({"rule": _name, "largest": int(_s["largest"]), "n_giants": int(_s["n_giants"]),
                  "in_giants_pct": 100 * _s["in_giants"] / GIANT_NODES,
                  "ordinary_comps_M": _s["n_ordinary"] / 1e6, "left_alone_pct": 100 * _s["alone"] / GIANT_NODES,
                  "rest_keys_hit_pct": 100 * _hit_counts[_name] / _hit_counts["n"]})
    if _name == "as built":
        assert _s["in_giants"] == GIANT_NODES and _s["n_giants"] == len(_gc), (
            f"as built does not give back the giant: {_s.to_dict()} vs {GIANT_NODES:,} nodes in {len(_gc)}")

rules_table = pd.DataFrame(_rows)
_show(rules_table.round(2), f"rules on the giant ({GIANT_NODES / 1e6:,.1f}M nodes): % of giant nodes; "
                            "rest_keys_hit_pct = keys outside the giant with a membership the rule drops")

# COMMAND ----------

# MAGIC %md ## 5b. Inside the pieces: what holds each component of INSPECT_RULE together
# MAGIC Per component (2+ nodes): person IDs per source and nodes per type. A component with 2+ person IDs of one
# MAGIC source joins people that source kept apart (e.g. two id5 person IDs linked through a tapad person ID).

# COMMAND ----------

@stage_dataframe(write_format="parquet")
def node_types_fn(memb_df, spark=None, write_path=None):
    return memb_df.filter(F.col("giant")).select("node_id", "type").distinct()


@stage_dataframe(write_format="parquet")
def comp_keys_fn(kept_df, cc_df, spark=None, write_path=None):
    # Person IDs per source in each component.
    src = F.split(F.col("key_v"), ":").getItem(1)
    return (kept_df.join(cc_df, on="node_id").select("component", "key_v", src.alias("source")).distinct()
            .groupBy("component").pivot("source", [v for v, _ in VIA_KEY_COLS]).count().fillna(0))


@stage_dataframe(write_format="parquet")
def comp_types_fn(cc_df, sizes_df, node_types_df, types, spark=None, write_path=None):
    # Nodes per type in each component of 2+ nodes.
    return (cc_df.join(sizes_df.filter(F.col("size") >= 2), on="component").join(node_types_df, on="node_id")
            .groupBy("component", "size").pivot("type", types).count().fillna(0))


@stage_dataframe(write_format="parquet")
def comp_profile_fn(comp_types_df, comp_keys_df, spark=None, write_path=None):
    return comp_types_df.join(comp_keys_df, on="component", how="left").fillna(0)


if INSPECT_RULE:
    _rp = f"{OUT_PATH}/rules/{_slug(INSPECT_RULE)}"
    _kept, _cc, _sz = _rule_out[INSPECT_RULE]
    node_types = node_types_fn(memberships, spark=spark, write_path=f"{OUT_PATH}/node_types")
    _tlist = sorted(r["type"] for r in node_types.select("type").distinct().collect())
    _ck = comp_keys_fn(_kept, _cc, spark=spark, write_path=f"{_rp}/comp_keys")
    _ct = comp_types_fn(_cc, _sz, node_types, _tlist, spark=spark, write_path=f"{_rp}/comp_types")
    comp_profile = comp_profile_fn(_ct, _ck, spark=spark, write_path=f"{_rp}/comp_profile")
    _srcs = [v for v, _ in VIA_KEY_COLS]
    _sb = _bucket("size", [2, 5, 10, 20, 50, 100])
    _prof = comp_profile.groupBy(_sb.alias("size")).agg(
        F.count("*").alias("components"),
        *[F.avg(v).alias(f"avg_{v}_ids") for v in _srcs],
        *[(100 * F.avg((F.col(v) >= 2).cast("int"))).alias(f"pct_2plus_{v}_ids") for v in _srcs],
        *[(100 * F.sum(t) / F.sum("size")).alias(f"{t}_pct") for t in _tlist],
    ).toPandas().pipe(_by_bucket, ["size"])
    _show(_prof.round(2), f"{INSPECT_RULE}: components by size -- avg person IDs per source, % with 2+ person IDs "
                          "of one source, node type mix (% of nodes)")
    _top = comp_profile.orderBy(F.desc("size")).limit(10).toPandas()
    _show(_top[["size"] + _srcs + _tlist], f"{INSPECT_RULE}: 10 largest components -- person IDs per source, nodes per type")

# COMMAND ----------

# MAGIC %md ## 5c. Are the pieces real people? Affinity labels on the pieces of INSPECT_RULE
# MAGIC Same four states as the graph eval, on every piece with 2+ labelled nodes (judged):
# MAGIC - **exact**: one person, and all of their labelled nodes are here
# MAGIC - **fragmented**: one person, but some of their nodes are in other components
# MAGIC - **mixed**: 2+ persons, none of them also elsewhere
# MAGIC - **both**: 2+ persons, and at least one also sits elsewhere
# MAGIC
# MAGIC "Elsewhere" is counted on the whole graph: the giant's nodes in their new pieces (singletons included), every
# MAGIC other node in its IDGraph5 component. `bridged` = the piece has 2+ person IDs of one source (section 5b).
# MAGIC Rows "rest" = IDGraph5 components outside the giant, same sizes, as the baseline.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def node_labels_fn(label_dfs, spark=None, write_path=None):
    # A node is labelled when it matches exactly one person, and the same one in every label set.
    labels = None
    for m in label_dfs:
        m = m.filter(F.size("afs_ids") == 1).select("node_id", F.col("afs_ids")[0].cast("string").alias("afs_id"))
        labels = m if labels is None else labels.unionByName(m)
    return (labels.groupBy("node_id").agg(F.min("afs_id").alias("afs_id"), F.countDistinct("afs_id").alias("n"))
            .filter(F.col("n") == 1).drop("n"))


@stage_dataframe(write_format="parquet", partitionby=["giant"])
def label_comps_fn(labels_df, result_df, cc_df, sizes_df, spark=None, write_path=None):
    # Each labelled node's component on the whole graph: its new piece if it was in the giant, else its IDGraph5 one.
    new = cc_df.join(sizes_df, on="component").select("node_id", F.col("component").alias("new_comp"),
                                                       F.col("size").alias("new_size"))
    old = result_df.select(F.col("id").alias("node_id"), F.col("component").cast("string").alias("old_comp"),
                           F.col("component_size").alias("old_size"))
    return (labels_df.join(old, on="node_id").join(new, on="node_id", how="left")
            .select("node_id", "afs_id", F.col("new_comp").isNotNull().alias("giant"),
                    F.coalesce("new_comp", F.concat(F.lit("o:"), F.col("old_comp"))).alias("component"),
                    F.coalesce("new_size", "old_size").alias("size")))


@stage_dataframe(write_format="parquet")
def piece_states_fn(label_comps_df, profile_df, spark=None, write_path=None):
    spread = label_comps_df.groupBy("afs_id").agg(F.countDistinct("component").alias("n_spread"))
    per = (label_comps_df.filter((F.col("size") >= 2) & (F.col("size") < GIANT_MIN_SIZE)).join(spread, on="afs_id")
           .groupBy("component", "giant", "size").agg(
               F.count("*").alias("n_single"), F.countDistinct("afs_id").alias("n_afs"),
               F.max((F.col("n_spread") >= 2).cast("int")).alias("incomplete")))
    bridged = profile_df.select("component", F.greatest(*[F.col(v) >= 2 for v, _ in VIA_KEY_COLS]).alias("bridged"))
    return per.join(bridged, on="component", how="left")


if INSPECT_RULE and LABEL_PATHS:
    _kept, _cc, _sz = _rule_out[INSPECT_RULE]
    node_labels = node_labels_fn([_read(p) for p in LABEL_PATHS], spark=spark, write_path=f"{OUT_PATH}/node_labels")
    _lc = label_comps_fn(node_labels, result, _cc, _sz, spark=spark, write_path=f"{_rp}/label_comps"
                         ).withColumn("giant", F.col("giant").cast("boolean"))
    piece_states = piece_states_fn(_lc, comp_profile, spark=spark, write_path=f"{_rp}/piece_states")
    _state = (F.when(F.col("n_afs") >= 2, F.when(F.col("incomplete") == 1, "both").otherwise("mixed"))
              .otherwise(F.when(F.col("incomplete") == 1, "fragmented").otherwise("exact")))
    _ps = (piece_states.filter(F.col("n_single") >= 2)
           .select(F.when(F.col("giant"), F.when(F.col("bridged"), "giant piece, bridged")
                          .otherwise("giant piece, not bridged")).otherwise("rest").alias("group"),
                   _bucket("size", [2, 5, 10, 20, 50, 100]).alias("size"), _state.alias("state"))
           .groupBy("group", "size").pivot("state", ["exact", "fragmented", "mixed", "both"]).count().fillna(0)
           .toPandas())
    _n = _ps[["exact", "fragmented", "mixed", "both"]].sum(axis=1)
    piece_states_table = _ps[["group", "size"]].assign(
        judged=_n, **{f"{c}_pct": 100 * _ps[c] / _n for c in ["exact", "fragmented", "mixed", "both"]}
    ).pipe(_by_bucket, ["group", "size"])
    _show(piece_states_table.round(1), f"{INSPECT_RULE}: judged pieces (2+ labelled nodes) by state -- giant pieces "
                                       "split by bridged (2+ person IDs of one source), rest = IDGraph5 outside the giant")

# COMMAND ----------

# MAGIC %md ## 5d. Purity model: expected exact / fragmented / mixed / both for the pieces of INSPECT_RULE
# MAGIC The graph eval's states model (fit on IDGraph5) scores every sampled piece, labelled or not, from the same
# MAGIC features as in the eval: the links its sources provided (each pair once, with all its sources), its node
# MAGIC tokens, and log2 size. Links = pairs of nodes sharing a kept key (the graph after the rule). Baseline = the
# MAGIC eval's scores of IDGraph5 components, same sizes. Expected count per state = summed probabilities.

# COMMAND ----------

from pyspark.ml import PipelineModel
from pyspark.ml.functions import array_to_vector, vector_to_array

EVAL_STATES = ["exact", "fragmented", "mixed", "both"]
_TYPE_SHORT = {"HEM_MD5": "HEM", "HARDWARE_IDFA": "IDFA", "HARDWARE_ANDROID_AD_ID": "AAID"}
_type_short_map = F.create_map(*[F.lit(x) for kv in _TYPE_SHORT.items() for x in kv])


def _short_type(col):
    # As in the graph eval: node_id is "<type>:<value>".
    t = F.substring_index(F.col(col), ":", 1)
    return F.coalesce(_type_short_map[t], t)


def _in_eval_sample(col):
    # The graph eval's sample hash: whole pieces are kept.
    return F.pmod(F.xxhash64(F.lit("sample"), F.col(col)), F.lit(100)) < F.lit(EVAL_SAMPLE_PCT)


@stage_dataframe(write_format="parquet")
def piece_links_fn(kept_df, cc_df, sizes_df, spark=None, write_path=None):
    # Sampled pieces of 2+ nodes: each pair sharing a kept key, once, with every source that keys it.
    comp = cc_df.join(sizes_df.filter(F.col("size") >= 2), on="component").filter(_in_eval_sample("component"))
    m = kept_df.join(comp.select("node_id", "component"), on="node_id").select(
        "node_id", "key_v", "component", F.split(F.col("key_v"), ":").getItem(1).alias("source"))
    a = m.select(F.col("node_id").alias("node_a"), "key_v", "component", "source")
    b = m.select(F.col("node_id").alias("node_b"), "key_v")
    type_pair = F.concat_ws("-", F.array_sort(F.array(_short_type("node_a"), _short_type("node_b"))))
    return (a.join(b, on="key_v").filter(F.col("node_a") < F.col("node_b"))
            .groupBy("component", "node_a", "node_b").agg(F.array_sort(F.collect_set("source")).alias("sources"))
            .withColumn("cls", F.concat(F.lit("link "), F.concat_ws("+", "sources"), F.lit(" "), type_pair)))


@stage_dataframe(write_format="parquet")
def piece_tokens_fn(cc_df, sizes_df, links_df, states_df, spark=None, write_path=None):
    # Token counts per piece, as the graph eval's comp_tokens_fn, plus its labels (n_single, n_afs, incomplete).
    comp = cc_df.join(sizes_df.filter(F.col("size") >= 2), on="component").filter(_in_eval_sample("component"))
    ends = links_df.select(F.explode(F.array("node_a", "node_b")).alias("node_id"), "sources")
    node_src = ends.select("node_id", F.explode("sources").alias("source")).groupBy("node_id").agg(
        F.concat_ws("+", F.array_sort(F.collect_set("source"))).alias("src"))
    node_tok = comp.join(node_src, on="node_id", how="left").select(
        "component", F.concat(F.lit("node "), F.coalesce("src", F.lit("")), F.lit(":"), _short_type("node_id")).alias("token"))
    toks = node_tok.unionByName(links_df.select("component", F.col("cls").alias("token")))
    per = toks.groupBy("component", "token").agg(F.count("*").alias("n")).groupBy("component").agg(
        F.map_from_entries(F.collect_list(F.struct("token", "n"))).alias("tokens"))
    labs = states_df.select("component", "n_single", "n_afs", "incomplete")
    return (comp.groupBy("component").agg(F.count("*").alias("size")).join(per, on="component", how="left")
            .join(labs, on="component", how="left").fillna(0, subset=["n_single", "n_afs", "incomplete"]))


_eval_model = f"{EVAL_ROOT}/states_model"
if INSPECT_RULE and LABEL_PATHS and _path_exists(_eval_model):
    _kept, _cc, _sz = _rule_out[INSPECT_RULE]
    eval_model = PipelineModel.load(_eval_model)
    eval_vocab = spark.read.parquet(f"{_eval_model}_vocab").orderBy("i").toPandas()["token"].tolist()
    _pl = piece_links_fn(_kept, _cc, _sz, spark=spark, write_path=f"{_rp}/eval{EVAL_SAMPLE_PCT}/links")
    _pt = piece_tokens_fn(_cc, _sz, _pl, piece_states, spark=spark, write_path=f"{_rp}/eval{EVAL_SAMPLE_PCT}/tokens")

    def _eval_features(df):
        counts = F.array(*[F.coalesce(F.col("tokens")[t], F.lit(0)).cast("double") for t in eval_vocab])
        state = 2 * (F.col("n_afs") >= 2).cast("int") + (F.col("incomplete") > 0).cast("int")
        return (df.withColumn("tok_x", array_to_vector(counts))
                .withColumn("log2_size", F.log2(F.col("size").cast("double"))).withColumn("state", state.cast("double")))

    @stage_dataframe(write_format="parquet")
    def piece_scores_fn(tokens_df, spark=None, write_path=None):
        prob = vector_to_array("st_prob")
        return eval_model.transform(_eval_features(tokens_df)).select(
            "component", "size", "n_single", "state", *[prob[i].alias(f"p_{k}") for i, k in enumerate(EVAL_STATES)])

    piece_scores = piece_scores_fn(_pt, spark=spark, write_path=f"{_rp}/eval{EVAL_SAMPLE_PCT}/scores")
    _base = spark.read.parquet(f"{EVAL_ROOT}/states_scores").filter(F.col("half") == "eval")
    _judged = F.col("n_single") >= 2

    def _exp_by_size(df, group):
        out = df.groupBy(_bucket("size", [2, 5, 10, 20, 50, 100]).alias("size")).agg(
            F.count("*").alias("components"), *[F.avg(f"p_{k}").alias(f"{k}_pct") for k in EVAL_STATES],
            F.sum(_judged.cast("long")).alias("judged"),
            *[F.avg(F.when(_judged, (F.col("state") == i).cast("double"))).alias(f"act_{k}") for i, k in enumerate(EVAL_STATES)],
        ).toPandas()
        for k in EVAL_STATES:
            out[f"{k}_pct"] *= 100
            out[f"act_{k}"] *= 100
        return out.assign(group=group)

    piece_purity = pd.concat([_exp_by_size(piece_scores, f"{INSPECT_RULE} pieces"),
                              _exp_by_size(_base, "IDGraph5 (eval baseline)")]).pipe(_by_bucket, ["group", "size"])
    piece_purity = piece_purity[["group", "size", "components"] + [f"{k}_pct" for k in EVAL_STATES]
                                + ["judged"] + [f"act_{k}" for k in EVAL_STATES]]
    _show(piece_purity.round(1), f"{INSPECT_RULE}: expected state, % of sampled pieces (model, every piece) -- "
                                 "act_* = actual, % of judged pieces (2+ labelled)")
    _tot = piece_scores.agg(F.count("*").alias("n"), *[F.sum(f"p_{k}").alias(k) for k in EVAL_STATES]).toPandas().iloc[0]
    _show(pd.DataFrame([{"state": k, "exp_M_full": _tot[k] * 100 / EVAL_SAMPLE_PCT / 1e6, "exp_pct": 100 * _tot[k] / _tot["n"]}
                        for k in EVAL_STATES]).round(2),
          f"{INSPECT_RULE}: all pieces of 2+ nodes, expected count per state (millions, scaled from the "
          f"{EVAL_SAMPLE_PCT}% sample) and %")
elif INSPECT_RULE and LABEL_PATHS:
    print(f"section 5d skipped: no states model at {_eval_model} -- run IDGraph_Graph_Eval_Databricks.py on IDGraph5 first")

# COMMAND ----------

# MAGIC %md ## 6. The 32/10 giant: core still in the 16/6 giant vs the part that fell off
# MAGIC Memberships at the OLD_MAX_FANOUT cap, for the 32/10 giant's nodes only. Keys of 2 .. MAX_FANOUT nodes are
# MAGIC wholly core or wholly fell off; only the bigger keys the tighter cap removed can span both.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def old_giant_parts_fn(parts, old_giant_df, giant_df, spark=None, write_path=None):
    # Memberships of the 32/10 giant's nodes only, core = also in the 16/6 giant.
    return (
        _union(parts).join(old_giant_df, on="node_id")
        .join(giant_df.withColumn("core", F.lit(True)), on="node_id", how="left").fillna(False, subset=["core"])
    )


# Per-key part and per-key type stats staged separately, then joined: one combined job kept failing on retries.
@stage_dataframe(write_format="parquet")
def old_key_part_fn(m, spark=None, write_path=None):
    return m.groupBy("source", "key").agg(
        F.max("n_distinct").alias("n_distinct"),
        F.when(F.min(F.col("core").cast("int")) == 1, "core only")
        .when(F.max(F.col("core").cast("int")) == 0, "fell off only").otherwise("spans both").alias("key_part"))


@stage_dataframe(write_format="parquet")
def old_key_types_fn(m, spark=None, write_path=None):
    return m.groupBy("source", "key", "type").agg(F.count("*").alias("n")).groupBy("source", "key").agg(
        F.max("n").alias("max_same_type"),
        F.sum(F.when(F.col("type").startswith("HEM_"), F.col("n")).otherwise(0)).alias("n_hem"))


@stage_dataframe(write_format="parquet")
def old_key_stats_fn(per_key, per_type, spark=None, write_path=None):
    return per_key.join(per_type, on=["source", "key"])


@stage_dataframe(write_format="parquet")
def old_nodes_fn(m, spark=None, write_path=None):
    return _node_table(m, "core")


if OLD_RESULT_PATH:
    _old_parts = [memberships_one_fn(v, k, OLD_MAX_FANOUT, spark=spark, write_path=f"{OUT_PATH}/memberships{OLD_MAX_FANOUT}_{v}")
                  for v, k in VIA_KEY_COLS]
    _old_giant = giant_nodes_fn(spark.read.format("delta").load(OLD_RESULT_PATH), spark=spark,
                                write_path=f"{OUT_PATH}/old_giant_nodes")
    _om = old_giant_parts_fn(_old_parts, _old_giant, giant_nodes, spark=spark, write_path=f"{OUT_PATH}/old_giant_parts")
    _okp = old_key_part_fn(_om, spark=spark, write_path=f"{OUT_PATH}/old_key_part")
    _okt = old_key_types_fn(_om, spark=spark, write_path=f"{OUT_PATH}/old_key_types")
    _oks = old_key_stats_fn(_okp, _okt, spark=spark, write_path=f"{OUT_PATH}/old_key_stats_v2")
    # Keys per node at the 32 cap, for these nodes only.
    _onodes = old_nodes_fn(_om, spark=spark, write_path=f"{OUT_PATH}/old_nodes")
    _part = F.when(F.col("core"), "core").otherwise("fell off")

    _ot = _onodes.groupBy(_part.alias("part"), "type").count().toPandas().pivot(index="type", columns="part", values="count").fillna(0)
    _old_total = _ot.values.sum()
    _ot_out = pd.DataFrame({"core_M": _ot["core"] / 1e6, "core_pct": 100 * _ot["core"] / _ot["core"].sum(),
                            "fell_off_M": _ot["fell off"] / 1e6,
                            "fell_off_pct": 100 * _ot["fell off"] / _ot["fell off"].sum(),
                            "pct_of_type_that_fell_off": 100 * _ot["fell off"] / (_ot["core"] + _ot["fell off"])})
    _show(_ot_out.reset_index().sort_values("core_M", ascending=False).round(2),
          f"32/10 giant ({_old_total / 1e6:,.1f}M linked nodes): core still in the 16/6 giant vs fell off, by type")

    _ok = _oks

    def _old_key_table(col, edges):
        pdf = _ok.groupBy("source", _bucket(col, edges).alias(col), "key_part").count().toPandas()
        pdf = pdf.pivot_table(index=["source", col], columns="key_part", values="count", fill_value=0)
        pct = 100 * pdf / pdf.groupby("source").transform("sum")
        return pct.add_suffix("_pct").join(pdf.div(1e3).add_suffix("_K")).reset_index().pipe(_by_bucket, ["source", col])

    _show(_old_key_table("n_distinct", [2, 3, 4, 5, 7, 9, 13, 17, 25]).round(1),
          "32/10 giant keys by group size and part (% within source and part)")
    _show(_old_key_table("max_same_type", [1, 2, 3, 4, 5, 9]).round(1), "32/10 giant keys by most nodes of one type")
    _show(_old_key_table("n_hem", [0, 1, 2, 3, 4, 9]).round(1), "32/10 giant keys by HEMs in the key")

    _od = _per_source(_onodes.withColumn("part", _part), "part").groupBy("source", _bucket("node_keys", [1, 2, 3, 4, 8, 16, 64]).alias("node_keys"), "part").count().toPandas()
    _od = _od.pivot_table(index=["source", "node_keys"], columns="part", values="count", fill_value=0)
    _od = (100 * _od / _od.groupby("source").transform("sum")).add_suffix("_pct").reset_index()
    _show(_od.pipe(_by_bucket, ["source", "node_keys"]).round(2),
          f"32/10 giant nodes by linking keys per source (at the {OLD_MAX_FANOUT} cap), core vs fell off")

# COMMAND ----------

# MAGIC %md ## 7. Ties at the cut: how often the top-k pick of a node check is a coin toss
# MAGIC Per key rule in TIE_CUTS, every key with 2+ nodes of the type. Rank score per node: sources it links in (more
# MAGIC first), then its keys in this source (fewer first). At each k in TIE_KS, over keys with more than k such nodes
# MAGIC (the keys a top-k check would trim): does the k-th node tie with the (k+1)-th (the hash picks who stays), do all
# MAGIC its nodes tie, and how many win outright (what "keep only clear winners" would keep). rule_k marks the rule's k.

# COMMAND ----------

_TIE_TAG = hashlib.md5("|".join(TIE_CUTS).encode()).hexdigest()[:8]


@stage_dataframe(write_format="parquet")
def node_sources_fn(nodes_df, spark=None, write_path=None):
    # Per node: sources it links in (1-3), the first ranking signal.
    n_src = functools.reduce(lambda a, b: a + b, [(F.col(f"keys_{v}") > 0).cast("int") for v, _ in VIA_KEY_COLS])
    return nodes_df.select("node_id", n_src.alias("n_sources"))


@stage_dataframe(write_format="parquet")
def tie_members_fn(memb_df, node_sources, spark=None, write_path=None):
    # The memberships each rule ranks, tagged with the rule, plus the node's sources.
    rule = None
    for n, (cond, _) in TIE_CUTS.items():
        rule = F.when(cond, F.lit(n)) if rule is None else rule.when(cond, F.lit(n))
    m = memb_df.select("source", "key", "node_id", "type", "node_keys", "giant").withColumn("rule", rule)
    return m.filter(F.col("rule").isNotNull()).drop("type").join(node_sources, on="node_id")


@stage_dataframe(write_format="parquet")
def tie_keys_fn(members_df, spark=None, write_path=None):
    # One row per key with 2+ nodes the rule ranks. s = rank scores, best first; keys per node are far below 1M,
    # so sources x 1M - keys orders by sources, then fewer keys.
    score = F.col("n_sources").cast("long") * 1_000_000 - F.col("node_keys")
    g = members_df.groupBy("rule", "source", "key").agg(
        F.count("*").cast("int").alias("n"), F.max(F.col("giant").cast("int")).cast("boolean").alias("giant"),
        F.sort_array(F.collect_list(score), asc=False).alias("s"))
    return g.filter(F.col("n") >= 2)


if TIE_CUTS:
    _node_src = node_sources_fn(nodes, spark=spark, write_path=f"{OUT_PATH}/node_sources")
    _tie_m = tie_members_fn(memberships, _node_src, spark=spark, write_path=f"{OUT_PATH}/ties/members_{_TIE_TAG}")
    tie_keys = tie_keys_fn(_tie_m, spark=spark, write_path=f"{OUT_PATH}/ties/key_scores_{_TIE_TAG}")
    _rule_k = functools.reduce(lambda a, b: a.when(*b), [(F.col("rule") == n, F.lit(kk)) for n, (_, kk) in TIE_CUTS.items()],
                               F.when(F.lit(False), F.lit(0)))
    # One row per (key, k) where the key has more than k nodes: the keys a top-k check trims.
    _tk = tie_keys.withColumn("k", F.explode(F.array(*[F.lit(k) for k in TIE_KS]))).filter(F.col("n") > F.col("k"))
    ties_table = _tk.groupBy("rule", "source", "giant", "k").agg(
        (F.first(_rule_k) == F.col("k")).alias("rule_k"),
        F.count("*").alias("keys_trimmed"),
        (100 * F.avg(F.expr("element_at(s, k) = element_at(s, k + 1)").cast("int"))).alias("pct_tie_at_cut"),
        (100 * F.avg(F.expr("element_at(s, 1) = element_at(s, n)").cast("int"))).alias("pct_all_tied"),
        (100 * F.avg(F.expr("size(filter(s, x -> x > element_at(s, k + 1))) = 0").cast("int"))).alias("pct_no_clear_winner"),
        F.avg(F.expr("size(filter(s, x -> x > element_at(s, k + 1)))")).alias("avg_clear_winners"),
        F.avg(F.col("n") - F.col("k")).alias("avg_to_tier5"),
    ).toPandas().sort_values(["rule", "source", "giant", "k"], ascending=[True, True, False, True])
    _show(ties_table.round(1), f"ties at the cut by k ({TIE_KS}), giant vs rest; rule_k = the rule's own k")

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

_csv = ([("giant_types", _types)] + ([("rule_costs", rule_costs)] if _COST else [])
        + [(f"sizes_{_slug(_n)}", _d) for _n, _d in _size_dists.items()] + [(f"keys_by_{_n}", _t) for _n, _t in _type_tables.items()]
        + [("node_keys", _dt), ("hubs", _hubs), ("rules", rules_table)]
        + ([(f"profile_{_slug(INSPECT_RULE)}", _prof)] if INSPECT_RULE else [])
        + ([(f"states_{_slug(INSPECT_RULE)}", piece_states_table)] if INSPECT_RULE and LABEL_PATHS else [])
        + ([(f"purity_{_slug(INSPECT_RULE)}", piece_purity)] if "piece_purity" in globals() else [])
        + ([("ties", ties_table)] if TIE_CUTS else []))
if OLD_RESULT_PATH:
    _csv += [("old_giant_types", _ot_out.reset_index()), ("old_giant_node_keys", _od)]
for _name, _df in _csv:
    print(f"--- {_name} ---")
    print(_df.to_csv(index=False))
