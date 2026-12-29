# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- IDGraph5_targeted(_giant): IDGraph5 rebuilt with the "targeted" rules
# MAGIC
# MAGIC IDGraph5 (16/6) with four rules applied to (node, key) memberships. The rules were chosen on the giant
# MAGIC (`IDGraph_Giant_Diagnostic_Databricks.py`, journal section 18): they break the 697M-node giant into pieces of at
# MAGIC most 334 nodes that score like the rest of IDGraph5 at every size.
# MAGIC
# MAGIC `SCOPE` picks where the rules apply:
# MAGIC - **all** -> IDGraph5_targeted: every membership.
# MAGIC - **giant** -> IDGraph5_targeted_giant: only memberships of nodes in IDGraph5's giant; the rest of IDGraph5 is
# MAGIC   kept as built. A key's nodes are all in one IDGraph5 component, so a key is either wholly in the giant or not.
# MAGIC - **none** -> IDGraph5_eval: no rules and no connected components (IDGraph5's own result); only writes
# MAGIC   IDGraph5's eval pairs, so all three graphs get theirs from this notebook.
# MAGIC
# MAGIC A membership is kept when all four hold (key stats are counted before any rule drops anything):
# MAGIC - **HEM < 4 per key**: the key has fewer than 4 HEMs
# MAGIC - **liid node in < 2 keys**: a node in 2+ liid keys loses all its liid memberships (its id5 / tapad ones stay)
# MAGIC - **ST < 2 per key**: the key has fewer than 2 ST nodes
# MAGIC - **id5 key: TTD < 2**: an id5 key has fewer than 2 TTD nodes
# MAGIC
# MAGIC **Inputs**: IDGraph5's per-source `filtered_base` and `fanout` (keys of 2 .. MAX_FANOUT nodes, minus DENYLIST,
# MAGIC as the build), and `node_types` (every node, so singletons are kept).
# MAGIC
# MAGIC **Connected components** on the keys, not the nodes, as in the diagnostic: keys are linked through nodes in 2+
# MAGIC kept keys, labelled by min-label propagation with pointer jumping, each round saved (a restart resumes). Every
# MAGIC member of a key ends up connected under star or clique alike, so these are the components the edges would give.
# MAGIC No GraphFrames, no edges table.
# MAGIC
# MAGIC **Outputs** under `GRAPH_ROOT`:
# MAGIC - `build_output/via_keys` (node_id, via_type, via_key): the kept memberships
# MAGIC - `cc_output/result` (delta: id, type, component, component_size), like IDGraph5's
# MAGIC - `eval_pairs_kb/sample<pct>/pairs_<source>` (node_a, node_b, key_size): links inside the sampled components,
# MAGIC   with the size of the key that gave them (smallest if several), for `IDGraph_Graph_Eval_Databricks.py`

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

from pyspark.sql import functions as F
from staging_df import _path_exists, stage_dataframe

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import pandas as pd

SOURCE_ROOT = "s3://data-science-research/ravi/IDGraph5"
SOURCE_BUILD_PATH = f"{SOURCE_ROOT}/build_output"
SOURCE_RESULT_PATH = f"{SOURCE_ROOT}/cc_output/result"  # the giant (SCOPE = "giant") and the before / after table
NODE_TYPES_PATH = "s3://data-science-research/ravi/IDGraph3/build_output/node_types"  # shared by IDGraph4 / 5
# "all" = rules on every membership; "giant" = only on memberships of nodes in IDGraph5's giant; "none" = no rules,
# IDGraph5 as built (eval pairs only).
SCOPE = "giant"
# Memberships and key / node stats don't depend on SCOPE: both scopes share IDGraph5_targeted's.
SHARED_ROOT = "s3://data-science-research/ravi/IDGraph5_targeted"
SHARED_BUILD_PATH = f"{SHARED_ROOT}/build_output"
GRAPH_ROOT = {"all": SHARED_ROOT, "giant": "s3://data-science-research/ravi/IDGraph5_targeted_giant",
              "none": "s3://data-science-research/ravi/IDGraph5_eval"}[SCOPE]
BUILD_OUTPUT_PATH = f"{GRAPH_ROOT}/build_output"
RESULT_PATH = SOURCE_RESULT_PATH if SCOPE == "none" else f"{GRAPH_ROOT}/cc_output/result"

# Must match the build of SOURCE_ROOT (IDGraph5 = 16/6).
MAX_FANOUT = 16
VIA_KEY_COLS = [("id5", "individual_id5"), ("tapad", "individual_id_tapad"), ("liid", "liid")]
DENYLIST = {
    "tapad": {
        "No8xjSC1%2BF8tmUR6x2oK%2BwN5kOn4r6EQMogME9KNx4Ef6i2iPbTIaEY8POYimlBf",
    },
}

# The "targeted" rule set (diagnostic RULE_SETS). Columns: source, n_hem, n_ST, n_TTD per key; node_keys per node
# and source.
RULE = (
    (F.col("n_hem") < 4)
    & ((F.col("source") != "liid") | (F.col("node_keys") < 2))
    & (F.col("n_ST") < 2)
    & ((F.col("source") != "id5") | (F.col("n_TTD") < 2))
)

MAX_CC_ROUNDS = 60
GIANT_MIN_SIZE = 100_001
# Pairs for the graph eval: same sample and hash as IDGraph_Graph_Eval_Databricks.py with this SAMPLE_PCT.
EVAL_SAMPLE_PCT = 15

_inputs = [NODE_TYPES_PATH, SOURCE_RESULT_PATH] + [f"{SOURCE_BUILD_PATH}/{v}_{t}" for v, _ in VIA_KEY_COLS
                                                    for t in ("filtered_base", "fanout")]
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
print(f"{SOURCE_ROOT} + targeted rules on {SCOPE} -> {GRAPH_ROOT}")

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


# COMMAND ----------

# MAGIC %md ## 1. Memberships, key and node stats, the rule

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def memberships_one_fn(via_label, key_col, spark=None, write_path=None):
    # Keys of 2 .. MAX_FANOUT nodes, minus DENYLIST: the keys IDGraph5 linked.
    base = _read(f"{SOURCE_BUILD_PATH}/{via_label}_filtered_base").select("node_id", "type", F.col(key_col).alias("key"))
    deny = DENYLIST.get(via_label, set())
    if deny:
        base = base.filter(~F.col("key").isin(list(deny)))
    keys = _read(f"{SOURCE_BUILD_PATH}/{via_label}_fanout").select(F.col(key_col).alias("key"), "n_distinct").filter(
        (F.col("n_distinct") >= 2) & (F.col("n_distinct") <= MAX_FANOUT))
    return base.join(keys, on="key").select(F.lit(via_label).alias("source"), F.col("key").cast("string"), "node_id",
                                            "type")


@stage_dataframe(write_format="parquet")
def key_stats_fn(parts, spark=None, write_path=None):
    return _union(parts).groupBy("source", "key").agg(
        F.sum(F.col("type").startswith("HEM_").cast("int")).alias("n_hem"),
        F.sum((F.col("type") == "ST").cast("int")).alias("n_ST"),
        F.sum((F.col("type") == "TTD").cast("int")).alias("n_TTD"),
    )


@stage_dataframe(write_format="parquet")
def node_stats_fn(parts, spark=None, write_path=None):
    return _union(parts).groupBy("source", "node_id").agg(F.count("*").alias("node_keys"))


@stage_dataframe(write_format="parquet")
def giant_nodes_fn(result_df, spark=None, write_path=None):
    return result_df.filter(F.col("component_size") >= GIANT_MIN_SIZE).select(F.col("id").alias("node_id"))


@stage_dataframe(write_format="parquet", partitionby=["kept"])
def rule_memberships_fn(parts, key_stats, node_stats, giant_nodes=None, spark=None, write_path=None):
    # giant_nodes given: the rules only judge memberships of those nodes; every other membership is kept.
    m = _union(parts).join(key_stats, on=["source", "key"]).join(node_stats, on=["source", "node_id"])
    if giant_nodes is None:
        return m.select("source", "key", "node_id", RULE.alias("kept"))
    m = m.join(giant_nodes.withColumn("in_giant", F.lit(True)), on="node_id", how="left")
    return m.select("source", "key", "node_id", (RULE | F.col("in_giant").isNull()).alias("kept"))


_parts = [memberships_one_fn(v, k, spark=spark, write_path=f"{SHARED_BUILD_PATH}/memberships_{v}")
          for v, k in VIA_KEY_COLS]
key_stats = key_stats_fn(_parts, spark=spark, write_path=f"{SHARED_BUILD_PATH}/key_stats")
node_stats = node_stats_fn(_parts, spark=spark, write_path=f"{SHARED_BUILD_PATH}/node_stats")
giant_nodes = (giant_nodes_fn(spark.read.format("delta").load(SOURCE_RESULT_PATH), spark=spark,
                              write_path=f"{SHARED_BUILD_PATH}/giant_nodes") if SCOPE == "giant" else None)
# The kept= partition folders read back as the strings "true"/"false"; cast back to boolean.
rule_memberships = None if SCOPE == "none" else rule_memberships_fn(
    _parts, key_stats, node_stats, giant_nodes, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/rule_memberships"
).withColumn("kept", F.col("kept").cast("boolean"))


@stage_dataframe(write_format="parquet")
def via_keys_fn(rule_df, spark=None, write_path=None):
    return rule_df.filter(F.col("kept")).select("node_id", F.col("source").alias("via_type"),
                                                F.col("key").alias("via_key"))


if SCOPE == "none":
    via_keys = _union(_parts).select("node_id", F.col("source").alias("via_type"), F.col("key").alias("via_key"))
else:
    via_keys = via_keys_fn(rule_memberships, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/via_keys")

# COMMAND ----------

if SCOPE != "none":
    _kc = rule_memberships.groupBy("source").agg(
        F.count("*").alias("memberships"), F.sum((~F.col("kept")).cast("long")).alias("dropped"),
        F.countDistinct("key").alias("keys")).toPandas()
    _kh = rule_memberships.groupBy("source", "key").agg(F.min("kept").alias("all_kept")).groupBy("source").agg(
        F.sum((~F.col("all_kept")).cast("long")).alias("keys_hit")).toPandas()
    _kc = _kc.merge(_kh, on="source")
    _show(_kc.assign(dropped_pct=100 * _kc["dropped"] / _kc["memberships"],
                     keys_hit_pct=100 * _kc["keys_hit"] / _kc["keys"],
                     memberships_M=_kc["memberships"] / 1e6, keys_M=_kc["keys"] / 1e6)
          [["source", "memberships_M", "dropped_pct", "keys_M", "keys_hit_pct"]].round(2),
          "memberships the rules drop, and keys that lose at least one, by source")

# COMMAND ----------

# MAGIC %md ## 2. Connected components on the kept keys
# MAGIC Same algorithm as the giant diagnostic, section 5, on the whole graph.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def kept_fn(via_keys_df, spark=None, write_path=None):
    # key_v = one id per (source, key).
    return via_keys_df.select("node_id", F.concat(F.lit("key:"), F.col("via_type"), F.lit(":"), F.col("via_key")).alias("key_v"))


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
    # only ever plans one round.
    nbrs = key_nbrs_fn(links_df, spark=spark, write_path=f"{write_path}_nbrs")
    labels = cc_labels0_fn(kept_df, spark=spark, write_path=f"{write_path}_rounds/000")
    for r in range(1, MAX_CC_ROUNDS + 1):
        labels = cc_round_fn(labels.select("id", "label"), nbrs, spark=spark, write_path=f"{write_path}_rounds/{r:03d}")
        changed = labels.agg(F.sum("changed")).first()[0] or 0
        print(f"  connected components round {r}: {changed:,} keys changed label")
        if changed == 0:
            return labels.select(F.col("id").alias("key_v"), F.col("label").alias("component"))
    raise RuntimeError(f"connected components did not converge in {MAX_CC_ROUNDS} rounds; raise MAX_CC_ROUNDS and rerun")


if SCOPE != "none":
    kept = kept_fn(via_keys, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/kept")
    key_links = key_links_fn(kept, spark=spark, write_path=f"{BUILD_OUTPUT_PATH}/key_links")
    key_cc = key_cc_fn(kept, key_links, spark=spark, write_path=f"{GRAPH_ROOT}/cc_output/key_cc")

# COMMAND ----------

# MAGIC %md ## 3. Every node's component, and the result table
# MAGIC A node takes its kept keys' component ("k:" + the component's smallest key); a node with no kept key is alone
# MAGIC ("n:" + its id).

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def node_comp_fn(kept_df, key_cc_df, spark=None, write_path=None):
    return kept_df.join(key_cc_df, on="key_v").groupBy("node_id").agg(F.min("component").alias("component"))


@stage_dataframe(write_format="parquet")
def components_fn(node_types_df, node_comp_df, spark=None, write_path=None):
    return (node_types_df.join(node_comp_df, on="node_id", how="left")
            .select(F.col("node_id").alias("id"), "type",
                    F.coalesce(F.concat(F.lit("k:"), F.col("component")),
                               F.concat(F.lit("n:"), F.col("node_id"))).alias("component")))


@stage_dataframe(write_format="parquet")
def component_sizes_fn(components_df, spark=None, write_path=None):
    return components_df.groupBy("component").agg(F.count("*").alias("component_size"))


# Delta, not partitioned by component (too many distinct values), as IDGraph5's result.
@stage_dataframe(write_format="delta")
def result_fn(components_df, sizes_df, spark=None, write_path=None):
    return components_df.join(sizes_df, on="component").select("id", "type", "component", "component_size")


if SCOPE == "none":
    # IDGraph5 as built: its own components.
    result = spark.read.format("delta").load(SOURCE_RESULT_PATH)
    component_sizes = None
else:
    node_types = _read(NODE_TYPES_PATH)
    node_comp = node_comp_fn(kept, key_cc, spark=spark, write_path=f"{GRAPH_ROOT}/cc_output/node_comp")
    components = components_fn(node_types, node_comp, spark=spark, write_path=f"{GRAPH_ROOT}/cc_output/components")
    component_sizes = component_sizes_fn(components, spark=spark,
                                         write_path=f"{GRAPH_ROOT}/cc_output/component_sizes")
    result = result_fn(components, component_sizes, spark=spark, write_path=RESULT_PATH)

# COMMAND ----------

# MAGIC %md ## 4. Before / after: IDGraph5 vs this graph, components by size

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def source_sizes_fn(result_df, spark=None, write_path=None):
    return result_df.groupBy("component").agg(F.max("component_size").alias("component_size"))


source_sizes = source_sizes_fn(spark.read.format("delta").load(SOURCE_RESULT_PATH), spark=spark,
                               write_path=f"{SHARED_ROOT}/compare/source_sizes")
if component_sizes is None:
    component_sizes = source_sizes
_edges = [1, 2, 3, 4, 5, 10, 20, 50, 100, 1000, 10000, GIANT_MIN_SIZE]


def _size_table(sizes_df, graph):
    t = sizes_df.groupBy(_bucket("component_size", _edges).alias("size")).agg(
        F.count("*").alias("components"), F.sum("component_size").alias("nodes")).toPandas()
    return t.assign(graph=graph, components_M=t["components"] / 1e6, nodes_M=t["nodes"] / 1e6,
                    nodes_pct=100 * t["nodes"] / t["nodes"].sum())


GRAPH_NAME = GRAPH_ROOT.rstrip("/").split("/")[-1]
size_compare = pd.concat([_size_table(source_sizes, "IDGraph5"), _size_table(component_sizes, GRAPH_NAME)])
size_compare = size_compare.pipe(_by_bucket, ["graph", "size"])[["graph", "size", "components_M", "nodes_M", "nodes_pct"]]
_show(size_compare.round(3), "components by size (nodes_pct = % of all nodes)")
_top = component_sizes.orderBy(F.desc("component_size")).limit(10).toPandas()
_show(_top, f"{GRAPH_NAME}: 10 largest components")

# COMMAND ----------

# MAGIC %md ## 5. Links for the graph eval
# MAGIC Per source: every pair of nodes sharing a kept key, inside the components the graph eval samples (2 ..
# MAGIC GIANT_MIN_SIZE-1 nodes, same hash), with `key_size` = nodes in that key as the source gave it (before any rule;
# MAGIC the smallest if the pair shares several keys of the source). The graph eval turns it into a key band.

# COMMAND ----------


def _in_eval_sample(col):
    # The graph eval's sample hash: whole components are kept.
    return F.pmod(F.xxhash64(F.lit("sample"), F.col(col)), F.lit(100)) < F.lit(EVAL_SAMPLE_PCT)


@stage_dataframe(write_format="parquet")
def key_sizes_fn(parts, spark=None, write_path=None):
    return _union(parts).groupBy("source", "key").agg(F.count("*").alias("key_size"))


@stage_dataframe(write_format="parquet")
def sample_members_fn(via_keys_df, result_df, key_sizes_df, spark=None, write_path=None):
    comp = result_df.filter((F.col("component_size") >= 2) & (F.col("component_size") < GIANT_MIN_SIZE)
                            & _in_eval_sample("component")).select(F.col("id").alias("node_id"), "component")
    ks = key_sizes_df.select(F.col("source").alias("via_type"), F.col("key").alias("via_key"), "key_size")
    return via_keys_df.join(comp, on="node_id").join(ks, on=["via_type", "via_key"]).select(
        "via_type", "via_key", "node_id", "key_size")


@stage_dataframe(write_format="parquet")
def eval_pairs_fn(members_df, via_label, spark=None, write_path=None):
    m = members_df.filter(F.col("via_type") == via_label)
    a = m.select("via_key", "key_size", F.col("node_id").alias("node_a"))
    b = m.select("via_key", F.col("node_id").alias("node_b"))
    return (a.join(b, on="via_key").filter(F.col("node_a") < F.col("node_b"))
            .groupBy("node_a", "node_b").agg(F.min("key_size").alias("key_size")))


key_sizes = key_sizes_fn(_parts, spark=spark, write_path=f"{SHARED_BUILD_PATH}/key_sizes")
_eval_root = f"{GRAPH_ROOT}/eval_pairs_kb/sample{EVAL_SAMPLE_PCT}"
sample_members = sample_members_fn(via_keys, result, key_sizes, spark=spark, write_path=f"{_eval_root}/members")
eval_pairs = {v: eval_pairs_fn(sample_members, v, spark=spark, write_path=f"{_eval_root}/pairs_{v}")
              for v, _ in VIA_KEY_COLS}
for _v, _p in eval_pairs.items():
    print(f"{_v}: {_p.count():,} pairs -> {_eval_root}/pairs_{_v}")

# COMMAND ----------

# MAGIC %md ## Next: graph eval
# MAGIC Run `IDGraph_Graph_Eval_Databricks.py` with widgets GRAPH_NAME = IDGraph5 (SCOPE none; fits the model, empty
# MAGIC MODEL_PATH), IDGraph5_targeted (all) or IDGraph5_targeted_giant (giant), SAMPLE_PCT = EVAL_SAMPLE_PCT, and for the
# MAGIC last two MODEL_PATH = `s3://data-science-research/ravi/IDGraph_eval/IDGraph5/sample15_kb/states_model` (its GRAPHS
# MAGIC config already points at the result and the pairs above). One model: all graphs on one scale.
