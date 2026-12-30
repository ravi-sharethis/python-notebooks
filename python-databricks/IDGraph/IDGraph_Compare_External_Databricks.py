# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- compare a graph built elsewhere with ours, by Affinity labels
# MAGIC
# MAGIC For a graph that is only a node -> component table (no links, no keys). Read-only: nothing else in the
# MAGIC pipeline changes. Affinity is for labels and evaluation only. Their sha1 / sha256 nodes are left out (we have
# MAGIC no such nodes).
# MAGIC
# MAGIC **Inputs**
# MAGIC - `EXT_PATH`: their components, parquet or delta: `id`, `id_type` (md5, ios, android, id5, estid, ttd, sha1,
# MAGIC   sha256) and a component id column (`EXT_COMPONENT_COL`). Saved results are reused by `EXT_NAME`: give every
# MAGIC   new table its own name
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
# MAGIC 5. The states model (IDGraph5's, as in IDGraph_Graph_Eval) on a sample of their components, with our links
# MAGIC    inside them: expected states on the same scale as ours, split into fully / partly mapped components;
# MAGIC    predicted vs actual, the distribution of predicted probabilities, AUC and calibration, next to ours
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

from pyspark.sql import Window, functions as F
from staging_df import spark_read_parquet_or_delta, stage_dataframe


def _path_exists(path):
    # The notebook's own dbutils: staging_df._path_exists builds a DBUtils of its own, which fails on some clusters
    # (every path then reads as missing).
    try:
        dbutils.fs.ls(path)
        return True
    except Exception:
        return False

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import array_to_vector, vector_to_array

dbutils.widgets.text("EXT_PATH", "s3://sharethis-identity-resolution/graph-data/prod-v2/pdx-ids/pdx-id-state/merged/")
EXT_PATH = dbutils.widgets.get("EXT_PATH").strip()
# Short name for their graph, used in output paths and tables.
dbutils.widgets.text("EXT_NAME", "pdx_id_state")
EXT_NAME = dbutils.widgets.get("EXT_NAME").strip()
# Their component id column: "component" in all-components/merged, "pdx_id" in pdx-id-state/merged.
dbutils.widgets.text("EXT_COMPONENT_COL", "pdx_id")
EXT_COMPONENT_COL = dbutils.widgets.get("EXT_COMPONENT_COL").strip()
# Our graph to compare with: IDGraph5, IDGraph5_targeted or IDGraph5_targeted_giant.
dbutils.widgets.text("OURS", "IDGraph5_targeted_giant")
OURS = dbutils.widgets.get("OURS").strip()
# Share of their components scored by the states model (hash of the component id).
dbutils.widgets.text("SAMPLE_PCT", "15")
SAMPLE_PCT = int(dbutils.widgets.get("SAMPLE_PCT"))
# IDGraph5's key-band states model, which scored our three graphs.
dbutils.widgets.text("MODEL_PATH", "s3://data-science-research/ravi/IDGraph_eval/IDGraph5/sample15_kb/states_model")
MODEL_PATH = dbutils.widgets.get("MODEL_PATH").strip()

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
# own prefix. Any other type gets "EXT_<TYPE>".
EXT_TYPE_MAP = {"md5": "HEM_MD5", "ios": "HARDWARE_IDFA", "android": "HARDWARE_ANDROID_AD_ID", "id5": "ID5_UID",
                "estid": "ST", "ttd": "EXT_TTD"}
# Left out entirely (not in their component sizes either): we have no such nodes.
EXT_DROP_TYPES = ["sha1", "sha256"]

EXT_NODES_PATH = f"{_R}/IDGraph_eval/compare/{EXT_NAME}/ext_nodes"
OUT_PATH = f"{_R}/IDGraph_eval/compare/{EXT_NAME}_vs_{OURS}"
EXT_MODEL_PATH = f"{_R}/IDGraph_eval/compare/{EXT_NAME}/sample{SAMPLE_PCT}_kb"
# IDGraph5's key memberships (keys of 2 .. 16 nodes, as IDGraph5 linked them) and key sizes, saved by
# IDGraph_Build_Targeted.
MEMBERSHIPS_ROOT = f"{_R}/IDGraph5_targeted/build_output"
SOURCES = ["id5", "liid", "tapad"]
# Our graph's own scores from IDGraph_Graph_Eval with the same model, shown next to theirs when present.
OURS_SCORES_PATH = f"{_R}/IDGraph_eval/{OURS}/sample{SAMPLE_PCT}_kb/states_scores"
TYPE_SHORT = {"HEM_MD5": "HEM", "HARDWARE_IDFA": "IDFA", "HARDWARE_ANDROID_AD_ID": "AAID"}
KEY_BANDS = [2, 3, 5, 9]

GIANT_MIN_SIZE = 100_001
SIZE_BANDS = [("2", 2, 3), ("3-4", 3, 5), ("5-9", 5, 10), ("10-19", 10, 20), ("20+", 20, GIANT_MIN_SIZE)]
STATES = ["exact", "fragmented", "mixed", "both"]
STATE_COLORS = ["#590094", "#B48FD9", "#F2A65A", "#C2410C"]
SIDES = {"ext": EXT_NAME, "ours": OURS}

_inputs = [EXT_PATH, OURS_PATH, AFFINITY_CROSSWALK_PATH, MODEL_PATH, f"{MEMBERSHIPS_ROOT}/key_sizes"] + [
    f"{MEMBERSHIPS_ROOT}/memberships_{s}" for s in SOURCES]
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
print(f"compare {EXT_NAME} ({EXT_PATH}) with {OURS} -> {OUT_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------

_type_short_map = F.create_map(*[F.lit(x) for kv in TYPE_SHORT.items() for x in kv])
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


def _short_type(col):
    t = _type(col)
    return F.coalesce(_type_short_map[t], t)


def _key_band(col):
    expr = None
    for lo, hi in zip(KEY_BANDS, KEY_BANDS[1:] + [None]):
        label = f"k{lo}+" if hi is None else (f"k{lo}" if hi == lo + 1 else f"k{lo}-{hi - 1}")
        cond = F.col(col) >= lo if hi is None else F.col(col) < hi
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def _in_sample(col):
    # Whole components are kept.
    if SAMPLE_PCT >= 100:
        return F.lit(True)
    return F.pmod(F.xxhash64(F.lit("sample"), F.col(col)), F.lit(100)) < F.lit(SAMPLE_PCT)


def _pairs(n):
    # n choose 2
    return F.expr(f"cast({n} as long) * (cast({n} as long) - 1) div 2")

# COMMAND ----------

# MAGIC %md ## 1. Both graphs as node -> component, labels, and the nodes they share
# MAGIC Their ids become our "<type>:<value>". `matched` = nodes in both graphs (any type); `common` = labelled nodes
# MAGIC in either graph, with each graph's component (null where the graph doesn't have the node).

# COMMAND ----------


# One shuffle (join, groupBy or distinct) per staged step.


@stage_dataframe(write_format="parquet")
def ext_super_fn(raw_df, spark=None, write_path=None):
    return raw_df.groupBy("is_super_node").count()


@stage_dataframe(write_format="parquet")
def ext_listed_fn(raw_df, spark=None, write_path=None):
    # One row per listed (node, component), every type: a state table can repeat a node (one row per datasource /
    # date).
    t = F.coalesce(_ext_type_map[F.col("id_type")], F.concat(F.lit("EXT_"), F.upper("id_type")))
    return raw_df.select(F.concat(t, F.lit(":"), F.col("id")).alias("node_id"), "id_type",
                         F.col("component").cast("string").alias("component")).distinct()


@stage_dataframe(write_format="parquet")
def ext_listed_sizes_fn(listed_df, spark=None, write_path=None):
    # Every node they list (sha1 / sha256 too): says whether their table has lone nodes.
    return listed_df.groupBy("component").agg(F.count("*").alias("listed_size"))


@stage_dataframe(write_format="parquet")
def ext_node_comp_fn(listed_df, spark=None, write_path=None):
    # A node listed in 2+ components keeps the smallest id. Rows are distinct (node, component), so count = components.
    return (listed_df.filter(~F.col("id_type").isin(EXT_DROP_TYPES))
            .groupBy("node_id").agg(F.min("component").alias("component"), F.count("*").alias("n_comp")))


@stage_dataframe(write_format="parquet")
def ext_comp_sizes_fn(node_comp_df, spark=None, write_path=None):
    return node_comp_df.groupBy("component").agg(F.count("*").alias("component_size"))


@stage_dataframe(write_format="parquet")
def ext_nodes_fn(node_comp_df, sizes_df, spark=None, write_path=None):
    return node_comp_df.join(sizes_df, on="component")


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
def common_ext_fn(labels_df, ext_df, spark=None, write_path=None):
    # Every labelled node, with their component (null where they don't have it).
    e = ext_df.select("node_id", F.col("component").alias("c_ext"), F.col("component_size").alias("size_ext"))
    return labels_df.join(e, on="node_id", how="left")


@stage_dataframe(write_format="parquet")
def common_fn(common_ext_df, ours_df, spark=None, write_path=None):
    o = ours_df.select("node_id", F.col("component").alias("c_ours"), F.col("component_size").alias("size_ours"))
    return (common_ext_df.join(o, on="node_id", how="left")
            .filter(F.col("c_ext").isNotNull() | F.col("c_ours").isNotNull()))


@stage_dataframe(write_format="parquet")
def type_counts_fn(df, spark=None, write_path=None):
    return df.groupBy(_type("node_id").alias("type")).agg(F.count("*").alias("n"))


@stage_dataframe(write_format="parquet")
def lab_type_counts_fn(common_all_df, spark=None, write_path=None):
    return common_all_df.groupBy(_type("node_id").alias("type")).agg(
        F.sum(F.col("c_ext").isNotNull().cast("long")).alias("labelled_ext"),
        F.sum(F.col("c_ours").isNotNull().cast("long")).alias("labelled_ours"),
        F.sum((F.col("c_ext").isNotNull() & F.col("c_ours").isNotNull()).cast("long")).alias("labelled_both"))


_EXT_ROOT = f"{_R}/IDGraph_eval/compare/{EXT_NAME}"
_ext_raw = spark_read_parquet_or_delta(EXT_PATH, spark)
if "is_super_node" in _ext_raw.columns:
    print(f"{EXT_NAME}: is_super_node counts\n" + ext_super_fn(
        _ext_raw, spark=spark, write_path=f"{_EXT_ROOT}/super_node_counts").toPandas().to_string(index=False))
_ext_raw = _ext_raw.select("id", "id_type", F.col(EXT_COMPONENT_COL).alias("component"))
ext_listed = ext_listed_fn(_ext_raw, spark=spark, write_path=f"{_EXT_ROOT}/ext_listed")
ext_listed_sizes = ext_listed_sizes_fn(ext_listed, spark=spark, write_path=f"{_EXT_ROOT}/ext_listed_sizes")
ext_node_comp = ext_node_comp_fn(ext_listed, spark=spark, write_path=f"{_EXT_ROOT}/ext_node_comp")
ext_comp_sizes = ext_comp_sizes_fn(ext_node_comp, spark=spark, write_path=f"{_EXT_ROOT}/ext_comp_sizes")
ext_nodes = ext_nodes_fn(ext_node_comp, ext_comp_sizes, spark=spark, write_path=EXT_NODES_PATH)
ours_nodes = spark.read.format("delta").load(OURS_PATH).select(
    F.col("id").alias("node_id"), F.col("component").cast("string").alias("component"), "component_size")
afs_labels = afs_labels_fn(spark.read.parquet(AFFINITY_CROSSWALK_PATH), spark=spark, write_path=AFS_LABELS_PATH)
matched = matched_fn(ext_nodes, ours_nodes, spark=spark, write_path=f"{OUT_PATH}/matched")
common_ext = common_ext_fn(afs_labels, ext_nodes, spark=spark, write_path=f"{_EXT_ROOT}/common_ext")
common_all = common_fn(common_ext, ours_nodes, spark=spark, write_path=f"{OUT_PATH}/common")
ours_type_counts = type_counts_fn(ours_nodes, spark=spark, write_path=f"{_R}/IDGraph_eval/compare/{OURS}_type_counts")
ext_type_counts = type_counts_fn(ext_nodes, spark=spark, write_path=f"{_EXT_ROOT}/type_counts")
matched_type_counts = type_counts_fn(matched, spark=spark, write_path=f"{OUT_PATH}/matched_type_counts")
lab_type_counts = lab_type_counts_fn(common_all, spark=spark, write_path=f"{OUT_PATH}/lab_type_counts")

# COMMAND ----------

# MAGIC %md ## 2. Coverage per type

# COMMAND ----------

_ext_stats = ext_nodes.agg(F.count("*").alias("n"), F.sum((F.col("n_comp") > 1).cast("long")).alias("multi"),
                           F.min("component_size").alias("min_size"), F.max("component_size").alias("max_size")).first()
EXT_HAS_LONE = ext_listed_sizes.agg(F.min("listed_size")).first()[0] == 1
print(f"{EXT_NAME}: {_ext_stats['n']:,} nodes, {_ext_stats['multi']:,} listed in 2+ components (kept in one); "
      f"component sizes {_ext_stats['min_size']:,} .. {_ext_stats['max_size']:,} without {EXT_DROP_TYPES}; "
      f"lone nodes listed: {EXT_HAS_LONE}")

# A few rows per table: merged in pandas.
coverage = (
    ext_type_counts.toPandas().rename(columns={"n": "nodes_ext"})
    .merge(ours_type_counts.toPandas().rename(columns={"n": "nodes_ours"}), on="type", how="outer")
    .merge(matched_type_counts.toPandas().rename(columns={"n": "nodes_both"}), on="type", how="left")
    .merge(lab_type_counts.toPandas(), on="type", how="left")
    .fillna(0).sort_values("nodes_ext", ascending=False)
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


@stage_dataframe(write_format="parquet")
def comp_pairs_fn(matched_df, spark=None, write_path=None):
    # Matched nodes per (their component, our component).
    return matched_df.groupBy("c_ext", "c_ours", "size_ext", "size_ours").agg(F.count("*").alias("n"))


@stage_dataframe(write_format="parquet")
def span_fn(comp_pairs_df, side, spark=None, write_path=None):
    # Per component of one graph (2 .. GIANT_MIN_SIZE-1 nodes): matched nodes n, components of the other graph k.
    return (comp_pairs_df.filter(_in_range(f"size_{side}"))
            .groupBy(f"c_{side}").agg(F.sum("n").alias("n"), F.count("*").alias("k")))


comp_pairs = comp_pairs_fn(matched, spark=spark, write_path=f"{OUT_PATH}/comp_pairs")
spans = {s: span_fn(comp_pairs, s, spark=spark, write_path=f"{OUT_PATH}/span_{s}") for s in SIDES}


def _span(side, other):
    bucket = (F.when(F.col("k") == 1, "1").when(F.col("k") == 2, "2").when(F.col("k") <= 4, "3-4")
              .otherwise("5+"))
    return spans[side].filter(F.col("n") >= 2).groupBy(bucket.alias("other_components")).count().toPandas().assign(
        graph=SIDES[side], spans=SIDES[other])


span_cmp = pd.concat([_span("ext", "ours"), _span("ours", "ext")])
span_cmp["pct"] = 100 * span_cmp["count"] / span_cmp.groupby("graph")["count"].transform("sum")
span_cmp = span_cmp.sort_values(["graph", "other_components"])
print("=== components with 2+ matched nodes: how many of the other graph's components those nodes fall in ===")
print(span_cmp.round(1).to_string(index=False))
print()

_agree = {
    "together_ext": spans["ext"],
    "together_ours": spans["ours"],
    "together_both": comp_pairs.filter(_in_range("size_ext") & _in_range("size_ours")),
}
pairs_agree = pd.DataFrame([{k: int(v.agg(F.sum(_pairs("n"))).first()[0] or 0) for k, v in _agree.items()}])
pairs_agree["pct_ext_pairs_also_ours"] = 100 * pairs_agree["together_both"] / pairs_agree["together_ext"]
pairs_agree["pct_ours_pairs_also_ext"] = 100 * pairs_agree["together_both"] / pairs_agree["together_ours"]
print("=== pairs of matched nodes together in each graph ===")
print(pairs_agree.round(1).to_string(index=False))
print()

# COMMAND ----------

# MAGIC %md ## 6. The states model on their graph
# MAGIC IDGraph5's states model (the one that scored our three graphs), so their expected states sit on the same scale
# MAGIC as ours. Their graph has no links, so each sampled component gets OUR links among its nodes: two of its nodes in
# MAGIC one of IDGraph5's keys (2 .. 16 nodes) are a pair, with its sources and key band, every pair within a key, as in
# MAGIC IDGraph_Graph_Eval. Node tokens and log2 size as there; size counts all their nodes. A node we don't have gets
# MAGIC no link and a token the model doesn't know, so it only adds to size.
# MAGIC - **fully mapped**: every node of the component is in our graph; **partly mapped**: some aren't (any with
# MAGIC   their ttd, until we know their hash)
# MAGIC - labels: all of their labelled nodes, spread over their whole graph, as IDGraph_Graph_Eval does for ours
# MAGIC - the check (predicted vs actual on judged components) in each group says whether the expected counts hold there
# MAGIC - full-graph estimate = sample x 100 / SAMPLE_PCT (no fit / eval halves: the model was fitted on IDGraph5)

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def ext_sample_fn(ext_df, matched_df, spark=None, write_path=None):
    s = ext_df.filter(_in_range("component_size") & _in_sample("component"))
    return s.join(matched_df.select("node_id").withColumn("in_ours", F.lit(1)), on="node_id", how="left").select(
        "node_id", "component", F.col("component_size").alias("size"), F.coalesce("in_ours", F.lit(0)).alias("in_ours"))


@stage_dataframe(write_format="parquet")
def ext_memb_fn(parts, sample_df, spark=None, write_path=None):
    # Our key memberships of their sampled nodes.
    m = parts[0]
    for p in parts[1:]:
        m = m.unionByName(p)
    return m.select("source", "key", "node_id").join(sample_df.select("node_id", "component"), on="node_id")


@stage_dataframe(write_format="parquet")
def ext_memb_multi_fn(memb_df, spark=None, write_path=None):
    # Only a key with 2+ of their nodes in one component can give a pair: drop the rest before the self-join.
    return (memb_df.withColumn("_n", F.count("*").over(Window.partitionBy("source", "key", "component")))
            .filter(F.col("_n") >= 2).drop("_n"))


@stage_dataframe(write_format="parquet")
def ext_memb_ks_fn(memb_df, key_sizes_df, spark=None, write_path=None):
    return memb_df.join(key_sizes_df, on=["source", "key"])


@stage_dataframe(write_format="parquet")
def ext_key_pairs_fn(memb_df, spark=None, write_path=None):
    # Every pair within a key, once per key.
    a = memb_df.select("source", "key", "component", "key_size", F.col("node_id").alias("node_a"))
    b = memb_df.select("source", "key", "component", F.col("node_id").alias("node_b"))
    return (a.join(b, on=["source", "key", "component"]).filter(F.col("node_a") < F.col("node_b"))
            .select("component", "node_a", "node_b", "source", "key_size"))


@stage_dataframe(write_format="parquet")
def ext_links_fn(key_pairs_df, spark=None, write_path=None):
    pairs = key_pairs_df.groupBy("component", "node_a", "node_b").agg(
        F.array_sort(F.collect_set("source")).alias("sources"), F.min("key_size").alias("key_size"))
    type_pair = F.concat_ws("-", F.array_sort(F.array(_short_type("node_a"), _short_type("node_b"))))
    return pairs.select("component", "node_a", "node_b", "sources",
                        F.concat_ws(" ", F.lit("link"), F.concat_ws("+", "sources"), type_pair,
                                    _key_band("key_size")).alias("cls"))


@stage_dataframe(write_format="parquet")
def ext_spread_fn(common_ext_df, spark=None, write_path=None):
    # Their components per person, over their whole graph.
    return (common_ext_df.filter(F.col("c_ext").isNotNull())
            .groupBy("afs_id").agg(F.countDistinct("c_ext").alias("n_spread")))


@stage_dataframe(write_format="parquet")
def ext_sample_lab_fn(sample_df, common_ext_df, spark=None, write_path=None):
    lab = common_ext_df.filter(F.col("c_ext").isNotNull()).select("node_id", "afs_id")
    return sample_df.select("node_id", "component").join(lab, on="node_id")


@stage_dataframe(write_format="parquet")
def ext_sample_lab_spread_fn(sample_lab_df, spread_df, spark=None, write_path=None):
    return sample_lab_df.join(spread_df, on="afs_id")


@stage_dataframe(write_format="parquet")
def ext_comp_labels_fn(sample_lab_spread_df, spark=None, write_path=None):
    return sample_lab_spread_df.groupBy("component").agg(
        F.count("*").alias("n_single"), F.countDistinct("afs_id").alias("n_afs"),
        F.max((F.col("n_spread") >= 2).cast("int")).alias("incomplete"))


@stage_dataframe(write_format="parquet")
def ext_node_src_fn(links_df, spark=None, write_path=None):
    # Sources that link each node.
    ends = links_df.select(F.explode(F.array("node_a", "node_b")).alias("node_id"), "sources")
    return ends.select("node_id", F.explode("sources").alias("source")).groupBy("node_id").agg(
        F.concat_ws("+", F.array_sort(F.collect_set("source"))).alias("src"))


@stage_dataframe(write_format="parquet")
def ext_node_tok_fn(sample_df, node_src_df, spark=None, write_path=None):
    return (sample_df.join(node_src_df, on="node_id", how="left")
            .select("component", F.concat(F.lit("node "), F.coalesce("src", F.lit("")), F.lit(":"),
                                          _short_type("node_id")).alias("token")))


@stage_dataframe(write_format="parquet")
def ext_tok_counts_fn(node_tok_df, links_df, spark=None, write_path=None):
    toks = node_tok_df.unionByName(links_df.select("component", F.col("cls").alias("token")))
    return toks.groupBy("component", "token").agg(F.count("*").alias("n"))


@stage_dataframe(write_format="parquet")
def ext_tok_map_fn(tok_counts_df, spark=None, write_path=None):
    return tok_counts_df.groupBy("component").agg(
        F.map_from_entries(F.collect_list(F.struct("token", "n"))).alias("tokens"))


@stage_dataframe(write_format="parquet")
def ext_comps_fn(sample_df, spark=None, write_path=None):
    return sample_df.groupBy("component").agg(F.first("size").alias("size"), F.sum("in_ours").alias("n_in_ours"))


@stage_dataframe(write_format="parquet")
def ext_comp_tok_fn(comps_df, tok_map_df, spark=None, write_path=None):
    return comps_df.join(tok_map_df, on="component", how="left")


@stage_dataframe(write_format="parquet")
def ext_tokens_fn(comp_tok_df, labels_df, spark=None, write_path=None):
    return (
        comp_tok_df.join(labels_df, on="component", how="left")
        .fillna(0, subset=["n_single", "n_afs", "incomplete"])
        .withColumn("mapped", F.when(F.col("n_in_ours") == F.col("size"), "fully mapped").otherwise("partly mapped"))
    )


states_model = PipelineModel.load(MODEL_PATH)
vocab = spark.read.parquet(f"{MODEL_PATH}_vocab").orderBy("i").toPandas()["token"].tolist()


def _features(df):
    # As IDGraph_Graph_Eval: token counts in the model's vocabulary order, then log2 size.
    counts = F.array(*[F.coalesce(F.col("tokens")[t], F.lit(0)).cast("double") for t in vocab])
    state = 2 * (F.col("n_afs") >= 2).cast("int") + (F.col("incomplete") > 0).cast("int")  # 0..3 = STATES
    return (
        df.withColumn("tok_x", array_to_vector(counts))
        .withColumn("log2_size", F.log2(F.col("size").cast("double")))
        .withColumn("state", state.cast("double"))
    )


@stage_dataframe(write_format="parquet")
def ext_scores_fn(tokens_df, spark=None, write_path=None):
    prob = vector_to_array("st_prob")
    return states_model.transform(_features(tokens_df)).select(
        "component", "mapped", "size", "n_in_ours", "n_single", "state",
        *[prob[i].alias(f"p_{k}") for i, k in enumerate(STATES)])


ext_sample = ext_sample_fn(ext_nodes, matched, spark=spark, write_path=f"{EXT_MODEL_PATH}/sample_nodes")
_M = EXT_MODEL_PATH
_memb = ext_memb_fn([spark.read.parquet(f"{MEMBERSHIPS_ROOT}/memberships_{s}") for s in SOURCES], ext_sample,
                    spark=spark, write_path=f"{_M}/memb")
_memb = ext_memb_multi_fn(_memb, spark=spark, write_path=f"{_M}/memb_multi")
_memb = ext_memb_ks_fn(_memb, spark.read.parquet(f"{MEMBERSHIPS_ROOT}/key_sizes"), spark=spark,
                       write_path=f"{_M}/memb_ks")
_key_pairs = ext_key_pairs_fn(_memb, spark=spark, write_path=f"{_M}/key_pairs")
ext_links = ext_links_fn(_key_pairs, spark=spark, write_path=f"{_M}/links")
_spread = ext_spread_fn(common_ext, spark=spark, write_path=f"{_EXT_ROOT}/spread")
_lab = ext_sample_lab_fn(ext_sample, common_ext, spark=spark, write_path=f"{_M}/sample_lab")
_lab = ext_sample_lab_spread_fn(_lab, _spread, spark=spark, write_path=f"{_M}/sample_lab_spread")
ext_comp_labels = ext_comp_labels_fn(_lab, spark=spark, write_path=f"{_M}/comp_labels")
_node_src = ext_node_src_fn(ext_links, spark=spark, write_path=f"{_M}/node_src")
_node_tok = ext_node_tok_fn(ext_sample, _node_src, spark=spark, write_path=f"{_M}/node_tok")
_tok_counts = ext_tok_counts_fn(_node_tok, ext_links, spark=spark, write_path=f"{_M}/tok_counts")
_tok_map = ext_tok_map_fn(_tok_counts, spark=spark, write_path=f"{_M}/tok_map")
_comps = ext_comps_fn(ext_sample, spark=spark, write_path=f"{_M}/comps")
_comp_tok = ext_comp_tok_fn(_comps, _tok_map, spark=spark, write_path=f"{_M}/comp_tok")
ext_tokens = ext_tokens_fn(_comp_tok, ext_comp_labels, spark=spark, write_path=f"{_M}/tokens")
ext_scores = ext_scores_fn(ext_tokens, spark=spark, write_path=f"{EXT_MODEL_PATH}/states_scores")
print(f"states model ({MODEL_PATH}): {len(vocab)} tokens + log2 size")

# COMMAND ----------


def _model_summary(df, graph, group_col, scale):
    _j = F.col("n_single") >= 2
    g = df.withColumn("group", F.col(group_col)).unionByName(df.withColumn("group", F.lit("all"))).groupBy("group").agg(
        F.count("*").alias("n_comps"), F.avg(F.col("n_in_ours") / F.col("size")).alias("in_ours"),
        *[F.sum(f"p_{k}").alias(f"exp_{k}") for k in STATES],
        F.sum(_j.cast("long")).alias("n_judged"),
        *[F.sum(F.when(_j, F.col(f"p_{k}")).otherwise(0.0)).alias(f"jexp_{k}") for k in STATES],
        *[F.sum((_j & (F.col("state") == i)).cast("long")).alias(f"jact_{k}") for i, k in enumerate(STATES)],
    ).toPandas()
    states, check = [], []
    for _, r in g.iterrows():
        base = {"graph": graph, "group": r["group"]}
        states += [{**base, "state": k, "exp_M": r[f"exp_{k}"] * scale / 1e6,
                    "exp_pct": 100 * r[f"exp_{k}"] / r["n_comps"]} for k in STATES]
        states.append({**base, "state": "components", "exp_M": r["n_comps"] * scale / 1e6, "exp_pct": 100.0})
        check += [{**base, "state": k, "judged": int(r["n_judged"]),
                   "predicted_pct": 100 * r[f"jexp_{k}"] / r["n_judged"] if r["n_judged"] else float("nan"),
                   "actual_pct": 100 * r[f"jact_{k}"] / r["n_judged"] if r["n_judged"] else float("nan"),
                   "nodes_in_ours_pct": 100 * r["in_ours"]} for k in STATES]
    return states, check


_states, _check = _model_summary(ext_scores, EXT_NAME, "mapped", 100 / SAMPLE_PCT)
if _path_exists(OURS_SCORES_PATH):
    # As IDGraph_Graph_Eval reports ours: eval half, scaled to the full graph.
    _ours = spark.read.parquet(OURS_SCORES_PATH).withColumn("n_in_ours", F.col("size"))
    _halves = _ours.groupBy("half").count().toPandas().set_index("half")["count"]
    _s, _c = _model_summary(_ours.filter(F.col("half") == "eval").withColumn("g", F.lit(OURS)), OURS, "g",
                            _halves.sum() / _halves["eval"] * 100 / SAMPLE_PCT)
    _states += [r for r in _s if r["group"] == "all"]
    _check += [r for r in _c if r["group"] == "all"]
else:
    print(f"no IDGraph_Graph_Eval scores for {OURS} at {OURS_SCORES_PATH}: theirs only")
model_states = pd.DataFrame(_states)
model_check = pd.DataFrame(_check)
_cols = [(EXT_NAME, g) for g in ["all", "fully mapped", "partly mapped"]] + [(OURS, "all")]
_cols = [c for c in _cols if c in set(zip(model_states["graph"], model_states["group"]))]
print("=== states model: expected components per state, FULL-GRAPH millions (multi-node components) ===")
print(model_states.pivot_table(index="state", columns=["graph", "group"], values="exp_M", sort=False)[_cols]
      .round(2).to_string())
print()
print("=== states model: expected % of components per state ===")
print(model_states.pivot_table(index="state", columns=["graph", "group"], values="exp_pct", sort=False)[_cols]
      .round(1).to_string())
print()
print("=== check on judged components (2+ labelled): predicted vs actual % ===")
print(model_check.round(1).to_string(index=False))
print()

# COMMAND ----------

_fig, _ax = plt.subplots(figsize=(9, 2.8))
_ms = model_states[model_states["state"] != "components"]
for _y, (_g, _grp) in enumerate(_cols):
    _left = 0.0
    for _k, _c in zip(STATES, STATE_COLORS):
        _v = _ms[(_ms["graph"] == _g) & (_ms["group"] == _grp) & (_ms["state"] == _k)]["exp_pct"].iloc[0]
        _ax.barh([f"{_g}: {_grp}"], [_v], left=_left, color=_c, label=_k if _y == 0 else None, edgecolor="white",
                 linewidth=2)
        if _v > 4:
            _ax.text(_left + _v / 2, _y, f"{_v:.0f}%", ha="center", va="center", color="white", fontsize=9)
        _left += _v
_ax.set_xlabel("expected % of multi-node components (states model)")
_ax.set_xlim(0, 100)
_ax.invert_yaxis()
_ax.set_title(f"{EXT_NAME} vs {OURS}: expected states, same model", pad=30)
_ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False)
for _sp in ("top", "right"):
    _ax.spines[_sp].set_visible(False)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ### Distribution of the predicted probabilities
# MAGIC Every scored multi-node component (theirs: the sample; ours: IDGraph_Graph_Eval's eval half): share of
# MAGIC components in each 0.1-wide band of P(state), and quantiles, per state.

# COMMAND ----------

_dists = [(EXT_NAME, "all", ext_scores)] + [(EXT_NAME, _g, ext_scores.filter(F.col("mapped") == _g))
                                            for _g in ["fully mapped", "partly mapped"]]
if _path_exists(OURS_SCORES_PATH):
    _dists.append((OURS, "all", spark.read.parquet(OURS_SCORES_PATH).filter(F.col("half") == "eval")))
_bins, _quants = [], []
for _g, _grp, _df in _dists:
    _long = _df.select(F.explode(F.array(*[F.struct(F.lit(k).alias("state"), F.col(f"p_{k}").alias("p"))
                                           for k in STATES])).alias("x")).select("x.*")
    _b = _long.groupBy("state", F.least(F.floor(F.col("p") * 10), F.lit(9)).alias("bin")).count().toPandas()
    _b["pct"] = 100 * _b["count"] / _b.groupby("state")["count"].transform("sum")
    _bins.append(_b.assign(graph=_g, group=_grp))
    _q = _long.groupBy("state").agg(
        F.count("*").alias("n"), F.avg("p").alias("mean"),
        F.percentile_approx("p", [0.1, 0.25, 0.5, 0.75, 0.9], 10000).alias("q")).toPandas()
    for _i, _name in enumerate(["p10", "p25", "p50", "p75", "p90"]):
        _q[_name] = _q["q"].str[_i]
    _quants.append(_q.drop(columns="q").assign(graph=_g, group=_grp))
prob_bins = pd.concat(_bins)
prob_bins["band"] = prob_bins["bin"].map(lambda b: f"{b / 10:.1f}-{(b + 1) / 10:.1f}")
prob_bins = prob_bins.sort_values(["graph", "group", "state", "bin"])
prob_quants = pd.concat(_quants)[["graph", "group", "state", "n", "mean", "p10", "p25", "p50", "p75", "p90"]]
print("=== predicted P(state): quantiles over scored components ===")
print(prob_quants.set_index(["state", "graph", "group"]).loc[STATES].round(3).to_string())
print()
print("=== predicted P(state): % of components per 0.1 band ===")
print(prob_bins.pivot_table(index=["state", "band"], columns=["graph", "group"], values="pct", fill_value=0)
      .reindex(STATES, level=0).round(1).to_string())
print()

# COMMAND ----------

_fig, _axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
_styles = {(EXT_NAME, "all"): ("#590094", "-"), (EXT_NAME, "fully mapped"): ("#590094", "--"),
           (EXT_NAME, "partly mapped"): ("#590094", ":"), (OURS, "all"): ("#4A535F", "-")}
for _ax, _k in zip(_axes, STATES):
    for (_g, _grp), (_c, _ls) in _styles.items():
        _d = prob_bins[(prob_bins["graph"] == _g) & (prob_bins["group"] == _grp) & (prob_bins["state"] == _k)]
        if len(_d):
            _d = _d.set_index("bin")["pct"].reindex(range(10), fill_value=0)
            _ax.plot([b / 10 + 0.05 for b in _d.index], _d.values, color=_c, linestyle=_ls, linewidth=2,
                     label=f"{_g}: {_grp}")
    _ax.set_title(f"P({_k})")
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("predicted probability")
    for _sp in ("top", "right"):
        _ax.spines[_sp].set_visible(False)
_axes[0].set_ylabel("% of components")
_axes[0].legend(loc="upper center", bbox_to_anchor=(2.3, 1.45), ncol=4, frameon=False)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ### AUC on judged components
# MAGIC As IDGraph_Graph_Eval: each state against the rest, plus 2+ persons (mixed + both) and spread (fragmented +
# MAGIC both), over all sizes and within size bands (size alone predicts much of it; the within-size rows show what the
# MAGIC tokens add). Theirs: judged sampled components per group; ours: judged eval-half components.

# COMMAND ----------

_auc_targets = {
    "exact": (F.col("state") == 0, F.col("p_exact")),
    "fragmented": (F.col("state") == 1, F.col("p_fragmented")),
    "mixed": (F.col("state") == 2, F.col("p_mixed")),
    "both": (F.col("state") == 3, F.col("p_both")),
    "2+ persons (mixed + both)": (F.col("state") >= 2, F.col("p_mixed") + F.col("p_both")),
    "spread (fragmented + both)": (F.col("state").isin(1, 3), F.col("p_fragmented") + F.col("p_both")),
}
_auc_sizes = [("all", 2, GIANT_MIN_SIZE)] + SIZE_BANDS
_auc_eval = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", metricName="areaUnderROC")
_rows = []
for _g, _grp, _df in _dists:
    _jd = _df.filter(F.col("n_single") >= 2).cache()
    for _band, _lo, _hi in _auc_sizes:
        _b = _jd.filter((F.col("size") >= _lo) & (F.col("size") < _hi))
        for _t, (_y, _p) in _auc_targets.items():
            _d = _b.select(_y.cast("double").alias("label"), _p.alias("score"))
            _n_pos = _d.agg(F.sum("label")).first()[0] or 0
            _n = _d.count()
            _auc = _auc_eval.evaluate(_d) if 0 < _n_pos < _n else float("nan")
            _rows.append({"graph": _g, "group": _grp, "target": _t, "size": _band, "n": _n,
                          "pos_pct": 100 * _n_pos / max(_n, 1), "auc": _auc})
    _jd.unpersist()
model_auc = pd.DataFrame(_rows)
print("=== AUC on judged components, all sizes ===")
print(model_auc[model_auc["size"] == "all"].pivot_table(index="target", columns=["graph", "group"], values="auc",
                                                        sort=False).round(3).to_string())
print()
for (_g, _grp), _d in model_auc.groupby(["graph", "group"], sort=False):
    print(f"=== AUC by component size: {_g}: {_grp} ===")
    print(_d.pivot(index="target", columns="size", values="auc")[[b for b, _, _ in _auc_sizes]]
          .reindex(list(_auc_targets)).round(3).to_string())
    print()

# COMMAND ----------

# MAGIC %md ### Calibration on judged components
# MAGIC As IDGraph_Graph_Eval: per state, judged components grouped by predicted P in 0.05 bands; mean predicted vs
# MAGIC share actually in that state. On the diagonal = calibrated.

# COMMAND ----------

_rows = []
for _g, _grp, _df in _dists:
    _jd = _df.filter(F.col("n_single") >= 2)
    for _i, _k in enumerate(STATES):
        _cb = (_jd.withColumn("p_c", F.col(f"p_{_k}"))
               .groupBy((F.least(F.floor(F.col("p_c") * 20), F.lit(19)) / 20).alias("band"))
               .agg(F.count("*").alias("n"), F.avg("p_c").alias("predicted"),
                    F.avg((F.col("state") == _i).cast("double")).alias("actual")).toPandas().sort_values("band"))
        _rows += [{"graph": _g, "group": _grp, "state": _k, "p_band": f"{b:.2f}-{b + 0.05:.2f}", "n": int(n),
                   "predicted": pr, "actual": ac}
                  for b, n, pr, ac in zip(_cb["band"], _cb["n"], _cb["predicted"], _cb["actual"])]
model_cal = pd.DataFrame(_rows)
print("=== calibration on judged components, by predicted band ===")
print(model_cal.round(3).to_string(index=False))
print()

# COMMAND ----------

_fig, _axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True, sharey=True)
for _ax, _k in zip(_axes, STATES):
    _ax.plot([0, 1], [0, 1], color="#A9B0BA", linewidth=1)
    for (_g, _grp), (_c, _ls) in _styles.items():
        # Bands with fewer than 30 judged components are left out (too noisy to read).
        _d = model_cal[(model_cal["graph"] == _g) & (model_cal["group"] == _grp) & (model_cal["state"] == _k)
                       & (model_cal["n"] >= 30)]
        if len(_d):
            _ax.plot(_d["predicted"], _d["actual"], color=_c, linestyle=_ls, linewidth=2, marker="o", markersize=4,
                     label=f"{_g}: {_grp}")
    _ax.set_title(f"{_k}")
    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 1)
    _ax.set_xlabel("predicted P")
    for _sp in ("top", "right"):
        _ax.spines[_sp].set_visible(False)
_axes[0].set_ylabel("actual share")
_axes[0].legend(loc="upper center", bbox_to_anchor=(2.3, 1.4), ncol=4, frameon=False)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

for _name, _df in [("coverage", coverage), ("states_cmp", states_cmp), ("pairs_cmp", pairs_cmp),
                   ("span_cmp", span_cmp), ("pairs_agree", pairs_agree), ("model_states", model_states),
                   ("model_check", model_check), ("prob_quants", prob_quants), ("prob_bins", prob_bins),
                   ("model_auc", model_auc), ("model_cal", model_cal)]:
    print(f"--- {_name} ---")
    print(_df.assign(ext=EXT_NAME, ours=OURS).to_csv(index=False))
