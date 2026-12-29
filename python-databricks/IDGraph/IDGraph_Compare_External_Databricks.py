# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- compare a graph built elsewhere with ours, by Affinity labels
# MAGIC
# MAGIC For a graph that is only a node -> component table (no links, no keys). Read-only: nothing else in the
# MAGIC pipeline changes, and no model is used (the states model needs links). Affinity is for labels and evaluation
# MAGIC only.
# MAGIC
# MAGIC **Inputs**
# MAGIC - `EXT_PATH`: their components, parquet: `id`, `component`, `id_type` (md5, ios, android, id5, estid, ttd, sha1,
# MAGIC   sha256)
# MAGIC - `OURS`: one of our connected-components results, delta: `id` ("<type>:<value>"), `component`, `component_size`
# MAGIC - the Affinity crosswalk: a HEM (md5), IDFA (ios) or AAID (android) node is labelled when it matches exactly one
# MAGIC   person, as in IDGraph_Graph_Eval (same saved labels)
# MAGIC
# MAGIC **Common nodes** = labelled nodes in both graphs. Every label measure uses only these, so neither graph gets
# MAGIC credit or blame for nodes the other doesn't have. If their table has no lone nodes (no 1-node components), our
# MAGIC lone nodes are left out too, so "elsewhere" means the same thing on both sides.
# MAGIC
# MAGIC **Measures**
# MAGIC 1. Coverage: nodes and labelled nodes per type -- theirs, ours, both
# MAGIC 2. States of judged components (2+ common labelled nodes), from labels: exact / fragmented / mixed / both, by
# MAGIC    component size; components of 2 .. GIANT_MIN_SIZE-1 nodes, a giant or a lone node counts as "elsewhere"
# MAGIC 3. Pairs of common labelled nodes: precision (same component -> same person) and recall (same person -> same
# MAGIC    component). Every pair within a component / person (n choose 2): evaluation pairs, not links
# MAGIC 4. Agreement, no labels: for nodes in both graphs, how many of our components each of theirs spans, the reverse,
# MAGIC    and pairs together in theirs / ours / both
# MAGIC
# MAGIC Writes under `IDGraph_eval/compare/`.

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

import matplotlib.pyplot as plt
import pandas as pd

dbutils.widgets.text("EXT_PATH", "s3://sharethis-identity-resolution/graph-data/prod-v2/pdx-ids/all-components/merged/20261009/")
EXT_PATH = dbutils.widgets.get("EXT_PATH").strip()
# Short name for their graph, used in output paths and tables.
dbutils.widgets.text("EXT_NAME", "pdx_20261009")
EXT_NAME = dbutils.widgets.get("EXT_NAME").strip()
# Our graph to compare with: IDGraph5, IDGraph5_targeted or IDGraph5_targeted_giant.
dbutils.widgets.text("OURS", "IDGraph5_targeted_giant")
OURS = dbutils.widgets.get("OURS").strip()

_R = "s3://data-science-research/ravi"
OURS_PATH = f"{_R}/{OURS}/cc_output/result"
AFFINITY_RDATE = "20261008"
# Working copy of the 20261008 crosswalk, as IDGraph_Graph_Eval.
AFFINITY_CROSSWALK_PATH = f"s3://data-science-research/ravi/afs_crosswalk_{AFFINITY_RDATE}"
# Our node type -> (crosswalk Type, Subtype or None), as IDGraph_Graph_Eval.
CW_TYPE_MAP = [
    ("HEM_MD5", "hem", "md5"),
    ("HARDWARE_ANDROID_AD_ID", "android", None),
    ("HARDWARE_IDFA", "ios", None),
]
# One label per node, shared with IDGraph_Graph_Eval.
AFS_LABELS_PATH = f"{_R}/IDGraph_eval/afs_labels_{AFFINITY_RDATE}"

# Their id_type -> our node type. md5 / ios / android / id5 are in the same format as ours (checked: their md5, ios,
# android match the crosswalk as they are). estid = our ST; the coverage table shows whether the format matches.
# Their ttd is base64 of a 32-byte hash, ours a raw UUID, so it can't match until we know their hash; it keeps its
# own prefix, like sha1 / sha256 which we don't have. Any other type gets "EXT_<TYPE>".
EXT_TYPE_MAP = {"md5": "HEM_MD5", "ios": "HARDWARE_IDFA", "android": "HARDWARE_ANDROID_AD_ID", "id5": "ID5_UID",
                "estid": "ST", "ttd": "EXT_TTD", "sha1": "EXT_SHA1", "sha256": "EXT_SHA256"}

EXT_NODES_PATH = f"{_R}/IDGraph_eval/compare/{EXT_NAME}/ext_nodes"
OUT_PATH = f"{_R}/IDGraph_eval/compare/{EXT_NAME}_vs_{OURS}"

GIANT_MIN_SIZE = 100_001
SIZE_BANDS = [("2", 2, 3), ("3-4", 3, 5), ("5-9", 5, 10), ("10-19", 10, 20), ("20+", 20, GIANT_MIN_SIZE)]
STATES = ["exact", "fragmented", "mixed", "both"]
STATE_COLORS = ["#590094", "#B48FD9", "#F2A65A", "#C2410C"]
SIDES = {"ext": EXT_NAME, "ours": OURS}

_missing = [p for p in [EXT_PATH, OURS_PATH, AFFINITY_CROSSWALK_PATH] if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
print(f"compare {EXT_NAME} ({EXT_PATH}) with {OURS} -> {OUT_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------

_ext_type_map = F.create_map(*[F.lit(x) for kv in EXT_TYPE_MAP.items() for x in kv])


def _type(col):
    # node_id is "<type>:<value>".
    return F.substring_index(F.col(col), ":", 1)


def _size_band(col):
    expr = None
    for name, lo, hi in SIZE_BANDS:
        cond = (F.col(col) >= lo) & (F.col(col) < hi)
        expr = F.when(cond, F.lit(name)) if expr is None else expr.when(cond, F.lit(name))
    return expr


def _in_range(col):
    return (F.col(col) >= 2) & (F.col(col) < GIANT_MIN_SIZE)


def _pairs(n):
    # n choose 2
    return F.expr(f"cast({n} as long) * (cast({n} as long) - 1) div 2")

# COMMAND ----------

# MAGIC %md ## 1. Both graphs as node -> component, labels, and the nodes they share
# MAGIC Their ids become our "<type>:<value>". `matched` = nodes in both graphs (any type); `common` = labelled nodes
# MAGIC in either graph, with each graph's component (null where the graph doesn't have the node).

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def ext_nodes_fn(raw_df, spark=None, write_path=None):
    t = F.coalesce(_ext_type_map[F.col("id_type")], F.concat(F.lit("EXT_"), F.upper("id_type")))
    n = raw_df.select(F.concat(t, F.lit(":"), F.col("id")).alias("node_id"),
                      F.col("component").cast("string").alias("component"))
    # A node listed in 2+ components keeps the smallest id; counted below.
    n = n.groupBy("node_id").agg(F.min("component").alias("component"), F.countDistinct("component").alias("n_comp"))
    sizes = n.groupBy("component").agg(F.count("*").alias("component_size"))
    return n.join(sizes, on="component")


@stage_dataframe(write_format="parquet")
def afs_labels_fn(cw_df, spark=None, write_path=None):
    parts = []
    for node_type, cw_type, cw_subtype in CW_TYPE_MAP:
        c = cw_df.filter(F.col("Type") == cw_type)
        if cw_subtype is not None:
            c = c.filter(F.col("Subtype") == cw_subtype)
        parts.append(c.select(F.concat(F.lit(f"{node_type}:"), F.col("ID")).alias("node_id"),
                              F.col("AFS_INDIVIDUAL_ID").cast("string").alias("afs_id")))
    cw = parts[0]
    for c in parts[1:]:
        cw = cw.unionByName(c)
    return (cw.groupBy("node_id").agg(F.min("afs_id").alias("afs_id"), F.countDistinct("afs_id").alias("n"))
            .filter(F.col("n") == 1).drop("n"))


@stage_dataframe(write_format="parquet")
def matched_fn(ext_df, ours_df, spark=None, write_path=None):
    e = ext_df.select("node_id", F.col("component").alias("c_ext"), F.col("component_size").alias("size_ext"))
    o = ours_df.select("node_id", F.col("component").alias("c_ours"), F.col("component_size").alias("size_ours"))
    return e.join(o, on="node_id")


@stage_dataframe(write_format="parquet")
def common_fn(ext_df, ours_df, labels_df, spark=None, write_path=None):
    e = ext_df.select("node_id", F.col("component").alias("c_ext"), F.col("component_size").alias("size_ext"))
    o = ours_df.select("node_id", F.col("component").alias("c_ours"), F.col("component_size").alias("size_ours"))
    return (labels_df.join(e, on="node_id", how="left").join(o, on="node_id", how="left")
            .filter(F.col("c_ext").isNotNull() | F.col("c_ours").isNotNull()))


@stage_dataframe(write_format="parquet")
def type_counts_fn(ours_df, spark=None, write_path=None):
    return ours_df.groupBy(_type("node_id").alias("type")).agg(F.count("*").alias("n"))


ext_nodes = ext_nodes_fn(spark.read.parquet(EXT_PATH), spark=spark, write_path=EXT_NODES_PATH)
ours_nodes = spark.read.format("delta").load(OURS_PATH).select(
    F.col("id").alias("node_id"), F.col("component").cast("string").alias("component"), "component_size")
afs_labels = afs_labels_fn(spark.read.parquet(AFFINITY_CROSSWALK_PATH), spark=spark, write_path=AFS_LABELS_PATH)
matched = matched_fn(ext_nodes, ours_nodes, spark=spark, write_path=f"{OUT_PATH}/matched")
common_all = common_fn(ext_nodes, ours_nodes, afs_labels, spark=spark, write_path=f"{OUT_PATH}/common")
ours_type_counts = type_counts_fn(ours_nodes, spark=spark, write_path=f"{_R}/IDGraph_eval/compare/{OURS}_type_counts")

# COMMAND ----------

# MAGIC %md ## 2. Coverage per type

# COMMAND ----------

_ext_stats = ext_nodes.agg(F.count("*").alias("n"), F.sum((F.col("n_comp") > 1).cast("long")).alias("multi"),
                           F.min("component_size").alias("min_size"), F.max("component_size").alias("max_size")).first()
EXT_HAS_LONE = _ext_stats["min_size"] == 1
print(f"{EXT_NAME}: {_ext_stats['n']:,} nodes, {_ext_stats['multi']:,} listed in 2+ components (kept in one); "
      f"component sizes {_ext_stats['min_size']:,} .. {_ext_stats['max_size']:,}; lone nodes listed: {EXT_HAS_LONE}")

_lab_by_type = common_all.groupBy(_type("node_id").alias("type")).agg(
    F.sum(F.col("c_ext").isNotNull().cast("long")).alias("labelled_ext"),
    F.sum(F.col("c_ours").isNotNull().cast("long")).alias("labelled_ours"),
    F.sum((F.col("c_ext").isNotNull() & F.col("c_ours").isNotNull()).cast("long")).alias("labelled_both"))
coverage = (
    ext_nodes.groupBy(_type("node_id").alias("type")).agg(F.count("*").alias("nodes_ext"))
    .join(ours_type_counts.withColumnRenamed("n", "nodes_ours"), on="type", how="full")
    .join(matched.groupBy(_type("node_id").alias("type")).agg(F.count("*").alias("nodes_both")), on="type", how="left")
    .join(_lab_by_type, on="type", how="left")
    .fillna(0).toPandas().sort_values("nodes_ext", ascending=False)
)
coverage["pct_of_ext_in_ours"] = 100 * coverage["nodes_both"] / coverage["nodes_ext"].where(coverage["nodes_ext"] > 0)
print(f"=== {EXT_NAME} vs {OURS}: nodes and labelled nodes per type ===")
print(coverage.round(1).to_string(index=False))
print()

# Common = labelled nodes in both graphs; without their lone nodes, ours are dropped too.
common = common_all.filter(F.col("c_ext").isNotNull() & F.col("c_ours").isNotNull())
if not EXT_HAS_LONE:
    common = common.filter(F.col("size_ours") >= 2)
    print(f"{EXT_NAME} lists no lone nodes: our lone nodes are left out of the common set too")
common = common.cache()

_lone = common.agg(
    F.count("*").alias("n"), F.countDistinct("afs_id").alias("persons"),
    *[F.avg((F.col(f"size_{s}") == 1).cast("double")).alias(f"lone_{s}") for s in SIDES],
    *[F.avg((F.col(f"size_{s}") >= GIANT_MIN_SIZE).cast("double")).alias(f"giant_{s}") for s in SIDES]).first()
print(f"common labelled nodes: {_lone['n']:,} ({_lone['persons']:,} persons); "
      + "; ".join(f"{name}: {100 * _lone[f'lone_{s}']:.1f}% lone, {100 * _lone[f'giant_{s}']:.1f}% in a giant"
                  for s, name in SIDES.items()))
print()

# COMMAND ----------

# MAGIC %md ## 3. States of judged components, common labelled nodes only
# MAGIC Spread is counted over all common nodes (lone and giant included), so a person split off into a lone node or
# MAGIC the giant makes their other component fragmented. state = 2 x (n_afs >= 2) + (incomplete), as in
# MAGIC IDGraph_Graph_Eval.

# COMMAND ----------


def _judged(side):
    c, s = f"c_{side}", f"size_{side}"
    spread = common.groupBy("afs_id").agg(F.countDistinct(c).alias("n_spread"))
    comps = (
        common.filter(_in_range(s)).join(spread, on="afs_id")
        .groupBy(c).agg(F.first(s).alias("size"), F.count("*").alias("n_single"),
                        F.countDistinct("afs_id").alias("n_afs"),
                        F.max((F.col("n_spread") >= 2).cast("int")).alias("incomplete"))
        .filter(F.col("n_single") >= 2)
    )
    return comps.select(_size_band("size").alias("size_band"),
                        (2 * (F.col("n_afs") >= 2).cast("int") + F.col("incomplete")).alias("state"))


_rows = []
for _s, _name in SIDES.items():
    _j = _judged(_s).groupBy("size_band", "state").count().toPandas()
    for _band in ["all"] + [b for b, _, _ in SIZE_BANDS]:
        _b = _j if _band == "all" else _j[_j["size_band"] == _band]
        _tot = _b["count"].sum()
        for _i, _k in enumerate(STATES):
            _n = _b.loc[_b["state"] == _i, "count"].sum()
            _rows.append({"graph": _name, "size": _band, "state": _k, "n": int(_n),
                          "pct": 100 * _n / _tot if _tot else float("nan"), "judged": int(_tot)})
states_cmp = pd.DataFrame(_rows)
print(f"=== judged components (2+ common labelled nodes): % per state, by component size ===")
print(states_cmp.pivot_table(index=["size", "state"], columns="graph", values="pct", sort=False).round(1).to_string())
print()
print(states_cmp.drop_duplicates(["graph", "size"]).pivot(index="size", columns="graph", values="judged")
      .reindex(["all"] + [b for b, _, _ in SIZE_BANDS]).rename_axis("judged components").to_string())
print()

# COMMAND ----------

_fig, _ax = plt.subplots(figsize=(9, 2.2))
_all = states_cmp[states_cmp["size"] == "all"]
for _y, _name in enumerate(SIDES.values()):
    _left = 0.0
    for _k, _c in zip(STATES, STATE_COLORS):
        _v = _all[(_all["graph"] == _name) & (_all["state"] == _k)]["pct"].iloc[0]
        _ax.barh([_name], [_v], left=_left, color=_c, label=_k if _y == 0 else None, edgecolor="white", linewidth=2)
        if _v > 4:
            _ax.text(_left + _v / 2, _y, f"{_v:.0f}%", ha="center", va="center", color="white", fontsize=9)
        _left += _v
_ax.set_xlabel("% of judged components (common labelled nodes)")
_ax.set_xlim(0, 100)
_ax.invert_yaxis()
_ax.set_title(f"{EXT_NAME} vs {OURS}: state of judged components", pad=30)
_ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.4), frameon=False)
for _sp in ("top", "right"):
    _ax.spines[_sp].set_visible(False)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## 4. Pairs of common labelled nodes: precision and recall
# MAGIC Only components of 2 .. GIANT_MIN_SIZE-1 nodes put a pair together (a pair in the giant counts as apart).

# COMMAND ----------

_same_person = common.groupBy("afs_id").count().agg(F.sum(_pairs("count"))).first()[0] or 0
_rows = []
for _s, _name in SIDES.items():
    _c = common.filter(_in_range(f"size_{_s}"))
    _same_comp = _c.groupBy(f"c_{_s}").count().agg(F.sum(_pairs("count"))).first()[0] or 0
    _same_both = _c.groupBy(f"c_{_s}", "afs_id").count().agg(F.sum(_pairs("count"))).first()[0] or 0
    _rows.append({"graph": _name, "pairs_together": int(_same_comp), "pairs_same_person": int(_same_person),
                  "together_and_same": int(_same_both),
                  "precision_pct": 100 * _same_both / _same_comp if _same_comp else float("nan"),
                  "recall_pct": 100 * _same_both / _same_person if _same_person else float("nan")})
pairs_cmp = pd.DataFrame(_rows)
print("=== pairs of common labelled nodes: precision = together -> same person, recall = same person -> together ===")
print(pairs_cmp.round(1).to_string(index=False))
print()

# COMMAND ----------

# MAGIC %md ## 5. Agreement without labels: nodes in both graphs
# MAGIC For each component (2 .. GIANT_MIN_SIZE-1 nodes) with 2+ matched nodes: how many components of the other graph
# MAGIC its matched nodes fall in (1 = the other graph keeps them together). Pairs: matched nodes together in theirs,
# MAGIC in ours, in both.

# COMMAND ----------


def _span(side, other):
    m = matched.filter(_in_range(f"size_{side}"))
    per = m.groupBy(f"c_{side}").agg(F.count("*").alias("n"), F.countDistinct(f"c_{other}").alias("k")).filter(
        F.col("n") >= 2)
    bucket = (F.when(F.col("k") == 1, "1").when(F.col("k") == 2, "2").when(F.col("k") <= 4, "3-4")
              .otherwise("5+"))
    return per.groupBy(bucket.alias("other_components")).count().toPandas().assign(
        graph=SIDES[side], spans=SIDES[other])


span_cmp = pd.concat([_span("ext", "ours"), _span("ours", "ext")])
span_cmp["pct"] = 100 * span_cmp["count"] / span_cmp.groupby("graph")["count"].transform("sum")
span_cmp = span_cmp.sort_values(["graph", "other_components"])
print("=== components with 2+ matched nodes: how many of the other graph's components those nodes fall in ===")
print(span_cmp.round(1).to_string(index=False))
print()

_agree = {
    "together_ext": matched.filter(_in_range("size_ext")).groupBy("c_ext").count(),
    "together_ours": matched.filter(_in_range("size_ours")).groupBy("c_ours").count(),
    "together_both": matched.filter(_in_range("size_ext") & _in_range("size_ours")).groupBy("c_ext", "c_ours").count(),
}
pairs_agree = pd.DataFrame([{k: int(v.agg(F.sum(_pairs("count"))).first()[0] or 0) for k, v in _agree.items()}])
pairs_agree["pct_ext_pairs_also_ours"] = 100 * pairs_agree["together_both"] / pairs_agree["together_ext"]
pairs_agree["pct_ours_pairs_also_ext"] = 100 * pairs_agree["together_both"] / pairs_agree["together_ours"]
print("=== pairs of matched nodes together in each graph ===")
print(pairs_agree.round(1).to_string(index=False))
print()

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

for _name, _df in [("coverage", coverage), ("states_cmp", states_cmp), ("pairs_cmp", pairs_cmp),
                   ("span_cmp", span_cmp), ("pairs_agree", pairs_agree)]:
    print(f"--- {_name} ---")
    print(_df.assign(ext=EXT_NAME, ours=OURS).to_csv(index=False))
