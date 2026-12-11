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
# MAGIC    (node + key vertices). Per rule: largest component left, nodes still in giant-size components, nodes left
# MAGIC    alone, and the share of keys the rule would drop outside the giant (its cost on the rest of the graph,
# MAGIC    to be judged later with `IDGraph_Graph_Eval_Databricks.py` on a rebuild).
# MAGIC
# MAGIC 5. **Compare with the 32/10 giant** (if OLD_RESULT_PATH is set): 16/6 keeps a subset of 32/10's links, so
# MAGIC    the 16/6 giant sits inside the 32/10 giant. Split the 32/10 giant into the core still in the 16/6 giant and
# MAGIC    the part that fell off; their keys (at the 32 cap: core only / fell off only / spanning both) and hubs.
# MAGIC
# MAGIC Rule "as built" must give back the giant exactly (check). Affinity is not used here.
# MAGIC
# MAGIC **Setup**: `%pip install --force-reinstall graphframes-py==0.12.1` (as in `IDGraph_CC_Databricks.py`).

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

from graphframes import GraphFrame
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
CHECKPOINT_PATH = f"{OUT_PATH}/gf_checkpoints"
spark.sparkContext.setCheckpointDir(CHECKPOINT_PATH)

# Must match the build of GRAPH_ROOT (IDGraph5 = 16/6).
MAX_FANOUT = 16
VIA_KEY_COLS = [("id5", "individual_id5"), ("tapad", "individual_id_tapad"), ("liid", "liid")]
DENYLIST = {
    "tapad": {
        "No8xjSC1%2BF8tmUR6x2oK%2BwN5kOn4r6EQMogME9KNx4Ef6i2iPbTIaEY8POYimlBf",
    },
}
GIANT_MIN_SIZE = 100_001
TOP_HUBS = 20
# The looser build to compare with (IDGraph4 = 32/10); "" skips section 6.
OLD_RESULT_PATH = "s3://data-science-research/ravi/IDGraph4/cc_output/result"
OLD_MAX_FANOUT = 32

# Each rule keeps the memberships where its condition is true (columns: see memberships_fn). Each costs one
# connected-components run on the giant -- comment out rules you don't need.
RULES = {
    "as built": F.lit(True),
    "any type <= 2 per key": F.col("max_same_type") <= 2,
    "any type <= 3 per key": F.col("max_same_type") <= 3,
    "any type <= 4 per key": F.col("max_same_type") <= 4,
    "HEM <= 1 per key": F.col("n_hem") <= 1,
    "HEM <= 2 per key": F.col("n_hem") <= 2,
    "node in <= 2 keys per source": F.col("node_keys") <= 2,
    "node in <= 4 keys per source": F.col("node_keys") <= 4,
    "tapad keys <= 8 nodes": (F.col("source") != "tapad") | (F.col("n_distinct") <= 8),
    "no TTD links": F.col("type") != "TTD",
}

_inputs = [RESULT_PATH] + ([OLD_RESULT_PATH] if OLD_RESULT_PATH else []) + [f"{BUILD_OUTPUT_PATH}/{v}_{t}" for v, _ in VIA_KEY_COLS for t in ("filtered_base", "fanout")]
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


@stage_dataframe(write_format="parquet")
def memberships_fn(parts, result_df, spark=None, write_path=None):
    # Per key: most nodes of one type, HEMs. Per node and source: linking keys (node_keys). Giant flag from result.
    m = parts[0]
    for p in parts[1:]:
        m = m.unionByName(p)
    per_type = m.groupBy("source", "key", "type").agg(F.count("*").alias("n"))
    per_key = per_type.groupBy("source", "key").agg(
        F.max("n").alias("max_same_type"),
        F.sum(F.when(F.col("type").startswith("HEM_"), F.col("n")).otherwise(0)).alias("n_hem"),
        F.count("*").alias("n_types"),
    )
    per_node = m.groupBy("source", "node_id").agg(F.count("*").alias("node_keys"))
    comp = result_df.select(F.col("id").alias("node_id"), "component", "component_size")
    return (
        m.join(per_key, on=["source", "key"]).join(per_node, on=["source", "node_id"]).join(comp, on="node_id")
        .withColumn("giant", F.col("component_size") >= GIANT_MIN_SIZE)
    )


result = spark.read.format("delta").load(RESULT_PATH)
_parts = [memberships_one_fn(v, k, MAX_FANOUT, spark=spark, write_path=f"{OUT_PATH}/memberships_{v}") for v, k in VIA_KEY_COLS]
memberships = memberships_fn(_parts, result, spark=spark, write_path=f"{OUT_PATH}/memberships")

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
_types = memberships.select("node_id", "type", "giant").distinct().groupBy("giant", "type").count().toPandas()
_types = _types.pivot(index="type", columns="giant", values="count").fillna(0)
_types = pd.DataFrame({"giant_pct": 100 * _types[True] / _types[True].sum(),
                       "rest_linked_pct": 100 * _types[False] / _types[False].sum()}).reset_index()
_show(_types.sort_values("giant_pct", ascending=False).round(1), "node type mix: giant vs the rest of the linked graph")

# COMMAND ----------

# MAGIC %md ## 3. The giant's keys vs the rest

# COMMAND ----------

keys = memberships.groupBy("source", "key", "giant").agg(
    F.first("n_distinct").alias("n_distinct"), F.first("max_same_type").alias("max_same_type"),
    F.first("n_hem").alias("n_hem"), F.first("n_types").alias("n_types"))


def _key_table(col, edges):
    pdf = keys.groupBy("source", _bucket(col, edges).alias(col), "giant").count().toPandas()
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

# COMMAND ----------

# MAGIC %md ## 4. The giant's nodes vs the rest: linking keys per node, per source

# COMMAND ----------

_deg = memberships.select("source", "node_id", "node_keys", "giant").distinct()
_dt = _deg.groupBy("source", _bucket("node_keys", [1, 2, 3, 4, 8, 16, 64]).alias("node_keys"), "giant").count().toPandas()
_dt = _dt.pivot_table(index=["source", "node_keys"], columns="giant", values="count", fill_value=0).reset_index()
_tot = _dt.groupby("source")[[True, False]].transform("sum")
_dt = pd.DataFrame({"source": _dt["source"], "node_keys": _dt["node_keys"],
                    "giant_nodes_M": _dt[True] / 1e6, "giant_pct": 100 * _dt[True] / _tot[True],
                    "rest_nodes_M": _dt[False] / 1e6, "rest_pct": 100 * _dt[False] / _tot[False]})
_show(_dt.pipe(_by_bucket, ["source", "node_keys"]).round(2), "nodes by linking keys per source: giant vs rest")

_hubs = (memberships.filter(F.col("giant")).groupBy("node_id", "type")
         .agg(F.sum("n_distinct").alias("neighbours_upper"), F.countDistinct("source", "key").alias("keys"),
              *[F.sum((F.col("source") == v).cast("int")).alias(f"keys_{v}") for v, _ in VIA_KEY_COLS])
         .orderBy(F.desc("keys")).limit(TOP_HUBS).toPandas())
_show(_hubs, f"top {TOP_HUBS} giant nodes by linking keys (neighbours_upper = sum of their keys' sizes)")

# COMMAND ----------

# MAGIC %md ## 5. Rules: re-run connected components on the giant with each rule applied

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def rule_cc_fn(memb_df, cond, spark=None, write_path=None):
    kept = memb_df.filter(F.col("giant") & cond).select(
        "node_id", F.concat(F.lit("key:"), F.col("source"), F.lit(":"), F.col("key")).alias("key_v"))
    nodes = memb_df.filter(F.col("giant")).select(F.col("node_id").alias("id")).distinct()
    verts = nodes.unionByName(kept.select(F.col("key_v").alias("id")).distinct())
    g = GraphFrame(verts, kept.select(F.col("node_id").alias("src"), F.col("key_v").alias("dst")))
    cc = g.connectedComponents(algorithm="graphframes", checkpointInterval=2, broadcastThreshold=-1)
    # Node vertices only; a node with no kept membership is its own component.
    return cc.join(nodes, on="id").select(F.col("id").alias("node_id"), "component")


@stage_dataframe(write_format="parquet")
def rule_sizes_fn(cc_df, spark=None, write_path=None):
    return cc_df.groupBy("component").agg(F.count("*").alias("size"))


_rest_keys = memberships.filter(~F.col("giant")).select("source", "key").distinct().count()
_rows = []
for _name, _cond in RULES.items():
    _slug = "".join(c if c.isalnum() else "_" for c in _name).strip("_")
    _cc = rule_cc_fn(memberships, _cond, spark=spark, write_path=f"{OUT_PATH}/rules/{_slug}/cc")
    _sz = rule_sizes_fn(_cc, spark=spark, write_path=f"{OUT_PATH}/rules/{_slug}/sizes")
    _s = _sz.agg(
        F.max("size").alias("largest"),
        F.sum(F.when(F.col("size") >= GIANT_MIN_SIZE, F.col("size")).otherwise(0)).alias("in_giants"),
        F.sum((F.col("size") >= GIANT_MIN_SIZE).cast("long")).alias("n_giants"),
        F.sum(F.when(F.col("size") == 1, 1).otherwise(0)).alias("alone"),
        F.sum(((F.col("size") >= 2) & (F.col("size") < GIANT_MIN_SIZE)).cast("long")).alias("n_ordinary"),
    ).toPandas().iloc[0]
    _rest = memberships.filter(~F.col("giant") & ~_cond).select("source", "key").distinct().count()
    _rows.append({"rule": _name, "largest_M": _s["largest"] / 1e6, "n_giants": int(_s["n_giants"]),
                  "in_giants_pct": 100 * _s["in_giants"] / GIANT_NODES,
                  "ordinary_comps_M": _s["n_ordinary"] / 1e6, "left_alone_pct": 100 * _s["alone"] / GIANT_NODES,
                  "rest_keys_hit_pct": 100 * _rest / _rest_keys})
    if _name == "as built":
        assert _s["in_giants"] == GIANT_NODES and _s["n_giants"] == len(_gc), (
            f"as built does not give back the giant: {_s.to_dict()} vs {GIANT_NODES:,} nodes in {len(_gc)}")

rules_table = pd.DataFrame(_rows)
_show(rules_table.round(2), f"rules on the giant ({GIANT_NODES / 1e6:,.1f}M nodes): % of giant nodes; "
                            "rest_keys_hit_pct = keys outside the giant with a membership the rule drops")

# COMMAND ----------

# MAGIC %md ## 6. The 32/10 giant: core still in the 16/6 giant vs the part that fell off
# MAGIC Memberships at the OLD_MAX_FANOUT cap, for the 32/10 giant's nodes only. Keys of 2 .. MAX_FANOUT nodes are
# MAGIC wholly core or wholly fell off; only the bigger keys the tighter cap removed can span both.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def old_memberships_fn(parts, old_result_df, result_df, spark=None, write_path=None):
    m = parts[0]
    for p in parts[1:]:
        m = m.unionByName(p)
    old = old_result_df.filter(F.col("component_size") >= GIANT_MIN_SIZE).select(F.col("id").alias("node_id"))
    core = result_df.select(F.col("id").alias("node_id"), (F.col("component_size") >= GIANT_MIN_SIZE).alias("core"))
    m = m.join(old, on="node_id").join(core, on="node_id")
    per_key = m.groupBy("source", "key").agg(
        F.when(F.min(F.col("core").cast("int")) == 1, "core only")
        .when(F.max(F.col("core").cast("int")) == 0, "fell off only").otherwise("spans both").alias("key_part"))
    per_type = m.groupBy("source", "key", "type").agg(F.count("*").alias("n")).groupBy("source", "key").agg(
        F.max("n").alias("max_same_type"),
        F.sum(F.when(F.col("type").startswith("HEM_"), F.col("n")).otherwise(0)).alias("n_hem"))
    per_node = m.groupBy("source", "node_id").agg(F.count("*").alias("node_keys"))
    return m.join(per_key, on=["source", "key"]).join(per_type, on=["source", "key"]).join(
        per_node, on=["source", "node_id"])


if OLD_RESULT_PATH:
    _old_parts = [memberships_one_fn(v, k, OLD_MAX_FANOUT, spark=spark, write_path=f"{OUT_PATH}/memberships{OLD_MAX_FANOUT}_{v}")
                  for v, k in VIA_KEY_COLS]
    old_memberships = old_memberships_fn(_old_parts, spark.read.format("delta").load(OLD_RESULT_PATH), result,
                                         spark=spark, write_path=f"{OUT_PATH}/old_giant_memberships")
    _part = F.when(F.col("core"), "core").otherwise("fell off")

    _on = old_memberships.select("node_id", "type", _part.alias("part")).distinct()
    _ot = _on.groupBy("part", "type").count().toPandas().pivot(index="type", columns="part", values="count").fillna(0)
    _old_total = _ot.values.sum()
    _ot_out = pd.DataFrame({"core_M": _ot["core"] / 1e6, "core_pct": 100 * _ot["core"] / _ot["core"].sum(),
                            "fell_off_M": _ot["fell off"] / 1e6,
                            "fell_off_pct": 100 * _ot["fell off"] / _ot["fell off"].sum(),
                            "pct_of_type_that_fell_off": 100 * _ot["fell off"] / (_ot["core"] + _ot["fell off"])})
    _show(_ot_out.reset_index().sort_values("core_M", ascending=False).round(2),
          f"32/10 giant ({_old_total / 1e6:,.1f}M linked nodes): core still in the 16/6 giant vs fell off, by type")

    _ok = old_memberships.groupBy("source", "key").agg(
        F.first("key_part").alias("key_part"), F.first("n_distinct").alias("n_distinct"),
        F.first("max_same_type").alias("max_same_type"), F.first("n_hem").alias("n_hem"))

    def _old_key_table(col, edges):
        pdf = _ok.groupBy("source", _bucket(col, edges).alias(col), "key_part").count().toPandas()
        pdf = pdf.pivot_table(index=["source", col], columns="key_part", values="count", fill_value=0)
        pct = 100 * pdf / pdf.groupby("source").transform("sum")
        return pct.add_suffix("_pct").join(pdf.div(1e3).add_suffix("_K")).reset_index().pipe(_by_bucket, ["source", col])

    _show(_old_key_table("n_distinct", [2, 3, 4, 5, 7, 9, 13, 17, 25]).round(1),
          "32/10 giant keys by group size and part (% within source and part)")
    _show(_old_key_table("max_same_type", [1, 2, 3, 4, 5, 9]).round(1), "32/10 giant keys by most nodes of one type")
    _show(_old_key_table("n_hem", [0, 1, 2, 3, 4, 9]).round(1), "32/10 giant keys by HEMs in the key")

    _od = old_memberships.select("source", "node_id", "node_keys", _part.alias("part")).distinct()
    _od = _od.groupBy("source", _bucket("node_keys", [1, 2, 3, 4, 8, 16, 64]).alias("node_keys"), "part").count().toPandas()
    _od = _od.pivot_table(index=["source", "node_keys"], columns="part", values="count", fill_value=0)
    _od = (100 * _od / _od.groupby("source").transform("sum")).add_suffix("_pct").reset_index()
    _show(_od.pipe(_by_bucket, ["source", "node_keys"]).round(2),
          f"32/10 giant nodes by linking keys per source (at the {OLD_MAX_FANOUT} cap), core vs fell off")

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

_csv = [("giant_types", _types), ("node_keys", _dt), ("hubs", _hubs), ("rules", rules_table)]
if OLD_RESULT_PATH:
    _csv += [("old_giant_types", _ot_out.reset_index()), ("old_giant_node_keys", _od)]
for _name, _df in _csv:
    print(f"--- {_name} ---")
    print(_df.to_csv(index=False))
