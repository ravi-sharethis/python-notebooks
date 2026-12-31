# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- graph evaluation: expected exact / fragmented / mixed / both for one graph
# MAGIC
# MAGIC The "graph evaluation" slide for ANY single graph (the ladder notebook does V1..V5 of IDGraph5).
# MAGIC Every multi-node component (2 .. GIANT_MIN_SIZE-1 nodes) gets P of four states, by its Affinity persons:
# MAGIC - **exact**: one person, and all of their nodes are here
# MAGIC - **fragmented**: one person, but some of their nodes are in other components
# MAGIC - **mixed**: 2+ persons, none of them also elsewhere
# MAGIC - **both**: 2+ persons, and at least one also sits elsewhere
# MAGIC
# MAGIC **Inputs** (Affinity is for labels and evaluation only, never to build the graph):
# MAGIC - `NODES_PATH`: connected-components output, delta: `id` ("<type>:<value>"), `component`, `component_size`
# MAGIC   (singletons included -- they count when a person's nodes are spread)
# MAGIC - `LINK_PATHS`: per source, every pair of nodes sharing a key, parquet: `node_a`, `node_b` (each pair once), and
# MAGIC   `key_size` (nodes in that key) when KEY_BAND is on. Note: connected components need only a star per key, but
# MAGIC   the model counts every pair within a key (a 4-node key = 6 pairs), so big keys weigh more. Kept for now.
# MAGIC - `AFFINITY_CROSSWALK_PATH`: the Affinity crosswalk (`Type`, `Subtype`, `ID`, `AFS_INDIVIDUAL_ID`). A HEM (md5),
# MAGIC   IDFA (ios) or AAID (android) node is labelled when the crosswalk matches it to exactly one person.
# MAGIC
# MAGIC **Method:** SAMPLE_PCT% of components (hash of the component id), split into fit / eval halves (second hash).
# MAGIC Features per component: token counts -- `link <sources> <type pair> <key band>` per pair (a pair linked by 2+
# MAGIC sources counts once, with all of them; key band = its smallest key's size: k2, k3-4, k5-8, k9+) and
# MAGIC `node <source set>:<type>` per node -- plus log2 size.
# MAGIC Multinomial logistic regression on fit-half components with 2+ labelled nodes (the judged ones), or the model
# MAGIC in `MODEL_PATH` (an earlier run of this notebook) so several graphs are scored on one scale. Reported on the
# MAGIC eval half, scaled to the full graph: predicted vs actual on judged components, expected count per state (summed
# MAGIC P) on every component, calibration bands, AUC (overall and within size bands), and the links each source
# MAGIC provided.
# MAGIC
# MAGIC Writes under `IDGraph_eval/<GRAPH_NAME>/sample<pct>/`.
# MAGIC
# MAGIC **Scoped graphs** (GRAPHS entries with a node scope, e.g. a sample build of IDGraph_Build_Tiered): every graph is
# MAGIC first cut to the scope's nodes, before labels, spread and sampling, so graphs built on a sample are judged on the
# MAGIC same nodes. The scope is whole IDGraph5 components, and every graph here only splits IDGraph5's components, so
# MAGIC no component is cut. Counts then describe the scope, not the full graph: run with SAMPLE_PCT = 100 (the build
# MAGIC wrote pairs for every component) and read the "full-graph" scale as "whole scope".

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
from staging_df import _path_exists, check_if_dataframe_exists, stage_dataframe

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import array_to_vector, vector_to_array

dbutils.widgets.text("GRAPH_NAME", "IDGraph5")
GRAPH_NAME = dbutils.widgets.get("GRAPH_NAME")
dbutils.widgets.text("SAMPLE_PCT", "15")
SAMPLE_PCT = int(dbutils.widgets.get("SAMPLE_PCT"))
# Empty: fit a model on this graph's fit half. Else: the states_model of an earlier run (same sources / node types).
dbutils.widgets.text("MODEL_PATH", "")
MODEL_PATH = dbutils.widgets.get("MODEL_PATH").strip()
# 1: link tokens carry the key band (pairs from IDGraph_Build_Targeted's eval_pairs_kb); 0: the first runs' tokens.
dbutils.widgets.text("KEY_BAND", "1")
KEY_BAND = dbutils.widgets.get("KEY_BAND").strip() == "1"

# Inputs per GRAPH_NAME: its connected-components result, and the links inside its sampled components. For another
# graph, add it here.
_R = "s3://data-science-research/ravi"
# Pairs come from IDGraph_Build_Targeted_Databricks.py (its EVAL_SAMPLE_PCT = SAMPLE_PCT): SCOPE "none" for IDGraph5,
# "all" for IDGraph5_targeted, "giant" for IDGraph5_targeted_giant. Without KEY_BAND, the first runs' pairs (IDGraph5's
# from the retired ladder notebook).
_P = "eval_pairs_kb" if KEY_BAND else "eval_pairs"
# Tiered builds (IDGraph_Build_Tiered_Databricks.py): its RUN_TAG, i.e. the cap / limits / passes setting to judge.
dbutils.widgets.text("TIERED_RUN", "cap100_limx-x-10-3-3-1_p30")
TIERED_RUN = dbutils.widgets.get("TIERED_RUN").strip()
_TS = f"{_R}/IDGraph5_tiered_sample15g"  # the tiered sample build: 15% of IDGraph5 components + the giant
# name -> (result, pairs root, node scope or None). Scoped entries judge a graph on the scope's nodes only.
GRAPHS = {
    "IDGraph5": (f"{_R}/IDGraph5/cc_output/result",
                 f"{_R}/IDGraph5_eval/{_P}/sample{SAMPLE_PCT}" if KEY_BAND
                 else f"{_R}/IDGraph5_ladder/sample{SAMPLE_PCT}", None),
    "IDGraph5_targeted": (f"{_R}/IDGraph5_targeted/cc_output/result",
                          f"{_R}/IDGraph5_targeted/{_P}/sample{SAMPLE_PCT}", None),
    "IDGraph5_targeted_giant": (f"{_R}/IDGraph5_targeted_giant/cc_output/result",
                                f"{_R}/IDGraph5_targeted_giant/{_P}/sample{SAMPLE_PCT}", None),
    # The tiered sample build and the two graphs it is compared with, all on its nodes (pairs written by the build,
    # sections 2b and 7; SAMPLE_PCT = 100).
    "IDGraph5_tiered_sample15g": (f"{_TS}/runs/{TIERED_RUN}/cc_output/result",
                                  f"{_TS}/runs/{TIERED_RUN}/{_P}/sample{SAMPLE_PCT}", f"{_TS}/build_output/scope_nodes"),
    "IDGraph5_on_sample15g": (f"{_R}/IDGraph5/cc_output/result",
                              f"{_TS}/compare/IDGraph5/{_P}/sample{SAMPLE_PCT}", f"{_TS}/build_output/scope_nodes"),
    "IDGraph5_targeted_giant_on_sample15g": (f"{_R}/IDGraph5_targeted_giant/cc_output/result",
                                             f"{_TS}/compare/IDGraph5_targeted_giant/{_P}/sample{SAMPLE_PCT}",
                                             f"{_TS}/build_output/scope_nodes"),
}
NODES_PATH, _links_root, SCOPE_NODES_PATH = GRAPHS[GRAPH_NAME]
LINK_PATHS = {s: f"{_links_root}/pairs_{s}" for s in ["id5", "liid", "tapad"]}
# Scoped pairs are written by IDGraph_Build_Tiered (eval_pairs_raw_fn joins on key AND component, sampled components
# of 2..GIANT_MIN_SIZE only), so both nodes of a pair are in one sampled component: section 3 skips the node_b join.
PAIRS_IN_COMPONENT = bool(SCOPE_NODES_PATH)
AFFINITY_RDATE = "20261008"
# Working copy of the 20261008 crosswalk -- use this for now.
AFFINITY_CROSSWALK_PATH = f"s3://data-science-research/ravi/afs_crosswalk_{AFFINITY_RDATE}"
# Prod / original location -- switch back to this when moving to prod:
# AFFINITY_CROSSWALK_PATH = (
#     f"s3://data-science-research/affinity_matching/DCR/refresh/{AFFINITY_RDATE}/crosswalk/all_id_to_afs_id"
# )
# Our node type -> (crosswalk Type, Subtype or None), as IDGraph_Edge_Labels_Databricks.py.
CW_TYPE_MAP = [
    ("HEM_MD5", "hem", "md5"),
    ("HARDWARE_ANDROID_AD_ID", "android", None),
    ("HARDWARE_IDFA", "ios", None),
]
# One label per node, shared by every graph.
AFS_LABELS_PATH = f"s3://data-science-research/ravi/IDGraph_eval/afs_labels_{AFFINITY_RDATE}"
# A tiered run gets its own folder per RUN_TAG.
_out_name = f"{GRAPH_NAME}/{TIERED_RUN}" if GRAPH_NAME.startswith("IDGraph5_tiered") else GRAPH_NAME
OUT_PATH = f"s3://data-science-research/ravi/IDGraph_eval/{_out_name}/sample{SAMPLE_PCT}{'_kb' if KEY_BAND else ''}"

TYPE_SHORT = {"HEM_MD5": "HEM", "HARDWARE_IDFA": "IDFA", "HARDWARE_ANDROID_AD_ID": "AAID"}
GIANT_MIN_SIZE = 100_001
SPLIT_SALT = "fit-eval-v1"
# A token enters the model when it is in this many fit-half judged components.
MIN_TOKEN_COMPONENTS = 50
# Key band lower bounds (keys hold 2 .. 16 nodes in IDGraph5): k2, k3-4, k5-8, k9+.
KEY_BANDS = [2, 3, 5, 9]
LR_REG_PARAM = 0.001
STATES = ["exact", "fragmented", "mixed", "both"]
STATE_COLORS = ["#590094", "#B48FD9", "#F2A65A", "#C2410C"]

_inputs = ([NODES_PATH] + list(LINK_PATHS.values()) + [AFFINITY_CROSSWALK_PATH] + ([MODEL_PATH] if MODEL_PATH else [])
           + ([SCOPE_NODES_PATH] if SCOPE_NODES_PATH else []))
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs: {_missing}"
assert not SCOPE_NODES_PATH or SAMPLE_PCT == 100, "a scoped graph's pairs cover every component: SAMPLE_PCT = 100"
print(f"graph evaluation of {GRAPH_NAME}: {SAMPLE_PCT}% of components, sources {list(LINK_PATHS)}"
      f"{', on the nodes of ' + SCOPE_NODES_PATH if SCOPE_NODES_PATH else ''} -> {OUT_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------

_type_short_map = F.create_map(*[F.lit(x) for kv in TYPE_SHORT.items() for x in kv])


def _short_type(col):
    # node_id is "<type>:<value>".
    t = F.substring_index(F.col(col), ":", 1)
    return F.coalesce(_type_short_map[t], t)


def _read(path):
    return spark.read.parquet(path).drop("slice")


def _key_band(col):
    expr = None
    for lo, hi in zip(KEY_BANDS, KEY_BANDS[1:] + [None]):
        label = f"k{lo}+" if hi is None else (f"k{lo}" if hi == lo + 1 else f"k{lo}-{hi - 1}")
        cond = F.col(col) >= lo if hi is None else F.col(col) < hi
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def _in_sample(col):
    # Same hash as notebook A and the ladder: whole components are kept.
    if SAMPLE_PCT >= 100:
        return F.lit(True)
    return F.pmod(F.xxhash64(F.lit("sample"), F.col(col)), F.lit(100)) < F.lit(SAMPLE_PCT)


def _reuse_or(path, build):
    # Steps were split to one shuffle each (2026-12-30). A table an earlier run saved at `path` is read as is, so
    # existing graphs don't recompute; otherwise the split steps build and save it.
    if check_if_dataframe_exists(path, spark, write_format="parquet"):
        return _read(path)
    return build()


_half = F.when(F.pmod(F.xxhash64(F.concat(F.lit(SPLIT_SALT), F.col("component"))), F.lit(2)) == 0, "fit").otherwise("eval")

# COMMAND ----------

# MAGIC %md ## 1. Labels: each labelled node's person, and how many components each person is spread over
# MAGIC From the crosswalk: a node is labelled when it matches exactly one Affinity person (a node matching 2+
# MAGIC persons is not used). Spread is counted on the WHOLE graph (singletons included), so a person half outside the
# MAGIC sample still counts.

# COMMAND ----------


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
def node_labels_fn(nodes_df, labels_df, spark=None, write_path=None):
    return nodes_df.join(labels_df, on="node_id").select("node_id", "component", "afs_id")


@stage_dataframe(write_format="parquet")
def person_spread_fn(labels_df, spark=None, write_path=None):
    return labels_df.groupBy("afs_id").agg(F.countDistinct("component").alias("n_spread"))


@stage_dataframe(write_format="parquet")
def scoped_nodes_fn(nodes_df, scope_df, spark=None, write_path=None):
    # Whole components (the scope is whole IDGraph5 components), so component_size is unchanged.
    return nodes_df.join(scope_df.select("node_id"), on="node_id")


nodes = spark.read.format("delta").load(NODES_PATH).select(F.col("id").alias("node_id"), "component", "component_size")
if SCOPE_NODES_PATH:
    nodes = scoped_nodes_fn(nodes, _read(SCOPE_NODES_PATH), spark=spark, write_path=f"{OUT_PATH}/scoped_nodes")
afs_labels = afs_labels_fn(spark.read.parquet(AFFINITY_CROSSWALK_PATH), spark=spark, write_path=AFS_LABELS_PATH)
node_labels = node_labels_fn(nodes, afs_labels, spark=spark, write_path=f"{OUT_PATH}/node_labels")
person_spread = person_spread_fn(node_labels, spark=spark, write_path=f"{OUT_PATH}/person_spread")

# COMMAND ----------

# MAGIC %md ## 2. Sampled components and their labels
# MAGIC `n_single` = labelled nodes, `n_afs` = distinct persons, `incomplete` = 1 if any of its persons is spread
# MAGIC over 2+ components. state = 2 x (n_afs >= 2) + (incomplete), meaningful when n_single >= 2 (judged).

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def sample_nodes_fn(nodes_df, spark=None, write_path=None):
    return nodes_df.filter(
        (F.col("component_size") >= 2) & (F.col("component_size") < GIANT_MIN_SIZE) & _in_sample("component")
    ).withColumn("half", _half)


@stage_dataframe(write_format="parquet")
def sample_labels_fn(sample_df, labels_df, spark=None, write_path=None):
    return sample_df.select("node_id").join(labels_df.select("node_id", "component", "afs_id"), on="node_id")


@stage_dataframe(write_format="parquet")
def sample_labels_spread_fn(sample_labels_df, spread_df, spark=None, write_path=None):
    return sample_labels_df.join(spread_df, on="afs_id")


@stage_dataframe(write_format="parquet")
def comp_labels_fn(lab, spark=None, write_path=None):
    return lab.groupBy("component").agg(
        F.count("*").alias("n_single"),
        F.countDistinct("afs_id").alias("n_afs"),
        F.max((F.col("n_spread") >= 2).cast("int")).alias("incomplete"),
    )


sample_nodes = sample_nodes_fn(nodes, spark=spark, write_path=f"{OUT_PATH}/sample_nodes")
comp_labels = _reuse_or(f"{OUT_PATH}/comp_labels", lambda: comp_labels_fn(
    sample_labels_spread_fn(sample_labels_fn(sample_nodes, node_labels, spark=spark, write_path=f"{OUT_PATH}/sample_labels"),
                            person_spread, spark=spark, write_path=f"{OUT_PATH}/sample_labels_spread"),
    spark=spark, write_path=f"{OUT_PATH}/comp_labels"))

# COMMAND ----------

# MAGIC %md ## 3. Links and tokens per component
# MAGIC One row per pair (two nodes sharing a key), with every source that gave it and, with KEY_BAND, the band of the
# MAGIC smallest key it came from. Only links inside a sampled component count.

# COMMAND ----------


@stage_dataframe(write_format="parquet")
def pairs_fn(parts, spark=None, write_path=None):
    # Each pair once, with every source that gave it and its smallest key.
    unioned = None
    for src, p in parts.items():
        ks = F.col("key_size") if KEY_BAND else F.lit(None).cast("long")
        p = p.select(F.least("node_a", "node_b").alias("node_a"), F.greatest("node_a", "node_b").alias("node_b"),
                     F.lit(src).alias("source"), ks.alias("key_size"))
        unioned = p if unioned is None else unioned.unionByName(p)
    return unioned.groupBy("node_a", "node_b").agg(F.array_sort(F.collect_set("source")).alias("sources"),
                                                   F.min("key_size").alias("key_size"))


@stage_dataframe(write_format="parquet")
def pairs_a_fn(pairs_df, sample_df, spark=None, write_path=None):
    return pairs_df.join(sample_df.select(F.col("node_id").alias("node_a"), "component"), on="node_a")


@stage_dataframe(write_format="parquet")
def links_fn(pairs_a_df, sample_df, spark=None, write_path=None):
    # Scoped pairs are already inside one sampled component (PAIRS_IN_COMPONENT): no join, the node_b join would drop
    # nothing (it took 4 of section 3's 9 hours on the tiered sample).
    if not PAIRS_IN_COMPONENT:
        nb = sample_df.select(F.col("node_id").alias("node_b"), F.col("component").alias("component_b"))
        pairs_a_df = pairs_a_df.join(nb, on="node_b").filter(F.col("component") == F.col("component_b"))
    type_pair = F.concat_ws("-", F.array_sort(F.array(_short_type("node_a"), _short_type("node_b"))))
    return pairs_a_df.select("component", "node_a", "node_b", "sources",
                             F.concat_ws(" ", F.lit("link"), F.concat_ws("+", "sources"), type_pair,
                                         _key_band("key_size") if KEY_BAND else F.lit(None)).alias("cls"))


# A source set as bits (id5 1, liid 2, tapad 4): node_src shuffles one int per node instead of string arrays.
_SRC_BIT = {s: 1 << i for i, s in enumerate(sorted(LINK_PATHS))}


@stage_dataframe(write_format="parquet")
def node_src_fn(links_df, spark=None, write_path=None):
    # Per linked node: the sources of its links, "+"-joined in name order.
    bits = sum(F.array_contains("sources", s).cast("int") * b for s, b in _SRC_BIT.items())
    ends = links_df.select(F.explode(F.array("node_a", "node_b")).alias("node_id"), bits.alias("b"))
    return ends.groupBy("node_id").agg(F.expr("bit_or(b)").alias("b")).select(
        "node_id", F.concat_ws("+", *[F.when(F.col("b").bitwiseAND(b) > 0, F.lit(s)) for s, b in _SRC_BIT.items()])
        .alias("src"))


@stage_dataframe(write_format="parquet")
def node_tok_fn(sample_df, node_src_df, spark=None, write_path=None):
    return sample_df.join(node_src_df, on="node_id", how="left").select(
        "component", F.concat(F.lit("node "), F.coalesce("src", F.lit("")), F.lit(":"), _short_type("node_id")).alias("token"))


@stage_dataframe(write_format="parquet")
def tok_counts_fn(node_tok_df, links_df, spark=None, write_path=None):
    toks = node_tok_df.unionByName(links_df.select("component", F.col("cls").alias("token")))
    return toks.groupBy("component", "token").agg(F.count("*").alias("n"))


@stage_dataframe(write_format="parquet")
def comp_tok_fn(tok_counts_df, spark=None, write_path=None):
    return tok_counts_df.groupBy("component").agg(F.map_from_entries(F.collect_list(F.struct("token", "n"))).alias("tokens"))


@stage_dataframe(write_format="parquet")
def comp_sizes_fn(sample_df, spark=None, write_path=None):
    return sample_df.groupBy("component", "half").agg(F.count("*").alias("size"))


@stage_dataframe(write_format="parquet")
def comp_sizes_tok_fn(comps_df, comp_tok_df, spark=None, write_path=None):
    return comps_df.join(comp_tok_df, on="component", how="left")


@stage_dataframe(write_format="parquet")
def comp_tokens_fn(comps_tok_df, labels_df, spark=None, write_path=None):
    return comps_tok_df.join(labels_df, on="component", how="left").fillna(0, subset=["n_single", "n_afs", "incomplete"])


@stage_dataframe(write_format="parquet")
def half_counts_fn(comp_tokens_df, spark=None, write_path=None):
    return comp_tokens_df.groupBy("half").agg(F.count("*").alias("n"))


def _build_links():
    pairs = pairs_fn({s: _read(p) for s, p in LINK_PATHS.items()}, spark=spark, write_path=f"{OUT_PATH}/pairs")
    pa = pairs_a_fn(pairs, sample_nodes, spark=spark, write_path=f"{OUT_PATH}/pairs_a")
    return links_fn(pa, sample_nodes, spark=spark, write_path=f"{OUT_PATH}/links")


def _build_comp_tokens():
    ns = node_src_fn(links, spark=spark, write_path=f"{OUT_PATH}/node_src")
    nt = node_tok_fn(sample_nodes, ns, spark=spark, write_path=f"{OUT_PATH}/node_tok")
    tc = tok_counts_fn(nt, links, spark=spark, write_path=f"{OUT_PATH}/tok_counts")
    ct = comp_tok_fn(tc, spark=spark, write_path=f"{OUT_PATH}/comp_tok")
    cs = comp_sizes_fn(sample_nodes, spark=spark, write_path=f"{OUT_PATH}/comp_sizes")
    cst = comp_sizes_tok_fn(cs, ct, spark=spark, write_path=f"{OUT_PATH}/comp_sizes_tok")
    return comp_tokens_fn(cst, comp_labels, spark=spark, write_path=f"{OUT_PATH}/comp_tokens")


links = _reuse_or(f"{OUT_PATH}/links", _build_links)
comp_tokens = _reuse_or(f"{OUT_PATH}/comp_tokens", _build_comp_tokens)

_sizes = half_counts_fn(comp_tokens, spark=spark, write_path=f"{OUT_PATH}/half_counts").toPandas().set_index("half")["n"]
FULL_X = _sizes.sum() / _sizes["eval"] * 100 / SAMPLE_PCT
_SCALE = "whole scope" if SCOPE_NODES_PATH else "full graph"
print(f"components: fit {_sizes['fit']:,}, eval {_sizes['eval']:,}; "
      f"{'whole-scope' if SCOPE_NODES_PATH else 'full-graph'} scale: eval half x {FULL_X:.3f} (both halves, then / "
      f"{SAMPLE_PCT}% sample)")

# COMMAND ----------

# MAGIC %md ## 4. States model
# MAGIC Fit on fit-half judged components unless MODEL_PATH is set. The vocabulary is stored with the model
# MAGIC (VectorAssembler input order), so a reused model reads its own tokens.

# COMMAND ----------

STATES_PATH = MODEL_PATH or f"{OUT_PATH}/states_model"


@stage_dataframe(write_format="parquet")
def fit_token_counts_fn(fit_df, spark=None, write_path=None):
    # Fit-half judged components holding each token.
    return fit_df.select(F.explode(F.map_keys("tokens")).alias("token")).groupBy("token").count()


_judged = F.col("n_single") >= 2

if _path_exists(STATES_PATH):
    states_model = PipelineModel.load(STATES_PATH)
    vocab = spark.read.parquet(f"{STATES_PATH}_vocab").orderBy("i").toPandas()["token"].tolist()
else:
    _fit = comp_tokens.filter((F.col("half") == "fit") & _judged)
    vocab = sorted(fit_token_counts_fn(_fit, spark=spark, write_path=f"{STATES_PATH}_token_counts").filter(
        F.col("count") >= MIN_TOKEN_COMPONENTS).toPandas()["token"])
    spark.createDataFrame(pd.DataFrame({"i": range(len(vocab)), "token": vocab})).write.mode("overwrite").parquet(
        f"{STATES_PATH}_vocab")
print(f"states model ({STATES_PATH}): {len(vocab)} tokens + log2 size")


def _features(df):
    counts = F.array(*[F.coalesce(F.col("tokens")[t], F.lit(0)).cast("double") for t in vocab])
    state = 2 * (F.col("n_afs") >= 2).cast("int") + (F.col("incomplete") > 0).cast("int")  # 0..3 = STATES
    return (
        df.withColumn("tok_x", array_to_vector(counts))
        .withColumn("log2_size", F.log2(F.col("size").cast("double")))
        .withColumn("state", state.cast("double"))
    )


if not _path_exists(STATES_PATH):
    states_model = Pipeline(stages=[
        VectorAssembler(inputCols=["tok_x", "log2_size"], outputCol="st_x"),
        LogisticRegression(featuresCol="st_x", labelCol="state", family="multinomial", regParam=LR_REG_PARAM,
                           probabilityCol="st_prob", rawPredictionCol="st_raw", predictionCol="st_pred"),
    ]).fit(_features(_fit))
    states_model.write().overwrite().save(STATES_PATH)


@stage_dataframe(write_format="parquet")
def states_scores_fn(tokens_df, spark=None, write_path=None):
    prob = vector_to_array("st_prob")
    return states_model.transform(_features(tokens_df)).select(
        "component", "half", "size", "n_single", "state", *[prob[i].alias(f"p_{k}") for i, k in enumerate(STATES)],
    )


states_scores = states_scores_fn(comp_tokens, spark=spark, write_path=f"{OUT_PATH}/states_scores")

# COMMAND ----------

# MAGIC %md ## 4b. Token weights, importance, and link tokens as same-person rates
# MAGIC - **Weights**: the model's coefficient per token and state (log-odds per count; only differences between states
# MAGIC   matter). **Importance** = (largest - smallest weight across states) x the token's standard deviation on
# MAGIC   fit-half judged components: how far a typical change in its count moves the states.
# MAGIC - **Implied rate** (link tokens): the model's P(one person) = P(exact) + P(fragmented) for a 2-node component
# MAGIC   made of just that link and its two node tokens. Read next to the **observed rate**: same person / labelled pairs
# MAGIC   of that class (both nodes labelled; all sampled components), i.e. same / (same + different).

# COMMAND ----------

_lr = states_model.stages[-1]
_coef = _lr.coefficientMatrix.toArray()  # states x (tokens + log2 size)
_fit_judged = comp_tokens.filter((F.col("half") == "fit") & _judged)
_sd = _fit_judged.select(
    *[F.stddev(F.coalesce(F.col("tokens")[t], F.lit(0)).cast("double")).alias(f"t{i}") for i, t in enumerate(vocab)],
    F.stddev(F.log2(F.col("size").cast("double"))).alias("size")).toPandas().iloc[0].fillna(0).tolist()
token_weights = pd.DataFrame(_coef.T, columns=[f"w_{k}" for k in STATES])
token_weights.insert(0, "token", vocab + ["log2 size"])
token_weights["importance"] = (token_weights[[f"w_{k}" for k in STATES]].max(axis=1)
                               - token_weights[[f"w_{k}" for k in STATES]].min(axis=1)) * pd.Series(_sd)

# Implied rate: one synthetic 2-node component per link token, e.g. "link tapad HEM-IDFA k2" -> that link plus
# "node tapad:HEM" and "node tapad:IDFA".
_rows = []
for t in vocab:
    if not t.startswith("link "):
        continue
    _src, _pair = t.split(" ")[1], t.split(" ")[2]
    _toks = {t: 1}
    for _ty in _pair.split("-"):
        _toks[f"node {_src}:{_ty}"] = _toks.get(f"node {_src}:{_ty}", 0) + 1
    _rows.append((t, _toks))
_synth = spark.createDataFrame(_rows, "token string, tokens map<string,long>").select(
    "token", "tokens", F.lit(2).alias("size"), F.lit(0).alias("n_afs"), F.lit(0).alias("incomplete"))
_prob = vector_to_array("st_prob")
_implied = states_model.transform(_features(_synth)).select(
    "token", (100 * (_prob[0] + _prob[1])).alias("implied_one_person_pct")).toPandas()

@stage_dataframe(write_format="parquet")
def obs_a_fn(links_df, labels_df, spark=None, write_path=None):
    # Only crosswalk types can carry a label: drop other links before the join (same result, far fewer rows).
    lt = [t for t, _, _ in CW_TYPE_MAP]
    both = F.substring_index("node_a", ":", 1).isin(lt) & F.substring_index("node_b", ":", 1).isin(lt)
    return links_df.filter(both).select("node_a", "node_b", "cls").join(
        labels_df.select(F.col("node_id").alias("node_a"), F.col("afs_id").alias("afs_a")), on="node_a")


@stage_dataframe(write_format="parquet")
def obs_b_fn(obs_a_df, labels_df, spark=None, write_path=None):
    return obs_a_df.join(labels_df.select(F.col("node_id").alias("node_b"), F.col("afs_id").alias("afs_b")), on="node_b")


@stage_dataframe(write_format="parquet")
def observed_fn(obs_b_df, spark=None, write_path=None):
    return obs_b_df.groupBy(F.col("cls").alias("token")).agg(
        F.count("*").alias("labelled_pairs"),
        (100 * F.avg((F.col("afs_a") == F.col("afs_b")).cast("double"))).alias("observed_same_pct"))


_observed = _reuse_or(f"{OUT_PATH}/observed_rates", lambda: observed_fn(
    obs_b_fn(obs_a_fn(links, node_labels, spark=spark, write_path=f"{OUT_PATH}/obs_a"), node_labels, spark=spark,
             write_path=f"{OUT_PATH}/obs_b"), spark=spark, write_path=f"{OUT_PATH}/observed_rates")).toPandas()
token_weights = token_weights.merge(_implied, on="token", how="left").merge(_observed, on="token", how="left")
token_weights = token_weights.sort_values("importance", ascending=False)
print(f"=== {GRAPH_NAME} model ({STATES_PATH}): weights per state, importance, link tokens as same-person rates ===")
print(token_weights.round(3).to_string(index=False))
print()

# COMMAND ----------

# MAGIC %md ## 5. Results (eval half, scaled to the full graph)

# COMMAND ----------

_ev = states_scores.filter(F.col("half") == "eval")
_g = _ev.agg(
    F.count("*").alias("n_comps"),
    *[F.sum(f"p_{k}").alias(f"exp_{k}") for k in STATES],
    F.sum(_judged.cast("long")).alias("n_judged"),
    *[F.sum(F.when(_judged, F.col(f"p_{k}")).otherwise(0.0)).alias(f"jexp_{k}") for k in STATES],
    *[F.sum((_judged & (F.col("state") == i)).cast("long")).alias(f"jact_{k}") for i, k in enumerate(STATES)],
).toPandas().iloc[0]

states_check = pd.DataFrame([{"state": k, "predicted_pct": 100 * _g[f"jexp_{k}"] / _g["n_judged"],
                              "actual_pct": 100 * _g[f"jact_{k}"] / _g["n_judged"]} for k in STATES])
print(f"=== {GRAPH_NAME}: check on judged components (2+ labelled; {int(_g['n_judged']):,} in eval half, "
      f"{_g['n_judged'] * FULL_X / 1e6:.2f}M {_SCALE}): predicted vs actual, % of judged ===")
print(states_check.round(1).to_string(index=False))
print()

states_full = pd.DataFrame([{"state": k, "exp_M": _g[f"exp_{k}"] * FULL_X / 1e6,
                             "exp_pct": 100 * _g[f"exp_{k}"] / _g["n_comps"]} for k in STATES]
                           + [{"state": "all", "exp_M": _g["n_comps"] * FULL_X / 1e6, "exp_pct": 100.0}])
print(f"=== {GRAPH_NAME}: every multi-node component, expected count per state, {_SCALE.upper()} millions and % ===")
print(states_full.round(1).to_string(index=False))
print()

@stage_dataframe(write_format="parquet")
def calibration_fn(ev_df, spark=None, write_path=None):
    # Judged eval components, one row per state: its P band (width 0.05), mean P, and how often it is that state.
    per_state = ev_df.filter(_judged).select("state", F.explode(F.array(*[
        F.struct(F.lit(i).alias("si"), F.col(f"p_{k}").alias("p_c")) for i, k in enumerate(STATES)])).alias("x"))
    band = F.least(F.floor(F.col("x.p_c") * 20), F.lit(19)) / 20
    return per_state.groupBy(F.col("x.si").alias("si"), band.alias("band")).agg(
        F.count("*").alias("n"), F.avg("x.p_c").alias("predicted"),
        F.avg((F.col("state") == F.col("x.si")).cast("double")).alias("actual"))


_cb = calibration_fn(_ev, spark=spark, write_path=f"{OUT_PATH}/calibration").toPandas().sort_values(["si", "band"])
states_cal = pd.DataFrame([{"state": STATES[int(si)], "p_band": f"{b:.2f}-{b + 0.05:.2f}", "n": int(n), "predicted": pr,
                            "actual": ac} for si, b, n, pr, ac in zip(_cb["si"], _cb["band"], _cb["n"], _cb["predicted"],
                                                                      _cb["actual"])])
print(f"=== {GRAPH_NAME}: calibration on judged components, by predicted band ===")
print(states_cal.round(3).to_string(index=False))
print()

# AUC on judged eval-half components: each state against the rest, plus the two combined questions, overall and
# within size bands (size alone predicts much of it, so the within-size rows show what the tokens add).
_auc_targets = {
    "exact": (F.col("state") == 0, F.col("p_exact")),
    "fragmented": (F.col("state") == 1, F.col("p_fragmented")),
    "mixed": (F.col("state") == 2, F.col("p_mixed")),
    "both": (F.col("state") == 3, F.col("p_both")),
    "2+ persons (mixed + both)": (F.col("state") >= 2, F.col("p_mixed") + F.col("p_both")),
    "spread (fragmented + both)": (F.col("state").isin(1, 3), F.col("p_fragmented") + F.col("p_both")),
}
_size_bands = [("all", 2, GIANT_MIN_SIZE), ("2", 2, 3), ("3-4", 3, 5), ("5-9", 5, 10), ("10-19", 10, 20),
               ("20+", 20, GIANT_MIN_SIZE)]
_auc_eval = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", metricName="areaUnderROC")
_judged_ev = _ev.filter(_judged).cache()
_rows = []
for _band_name, _lo, _hi in _size_bands:
    _b = _judged_ev.filter((F.col("size") >= _lo) & (F.col("size") < _hi))
    for _t, (_y, _p) in _auc_targets.items():
        _d = _b.select(_y.cast("double").alias("label"), _p.alias("score"))
        _n_pos = _d.agg(F.sum("label")).first()[0] or 0
        _n = _d.count()
        _auc = _auc_eval.evaluate(_d) if 0 < _n_pos < _n else float("nan")
        _rows.append({"target": _t, "size": _band_name, "n": _n, "pos_pct": 100 * _n_pos / max(_n, 1), "auc": _auc})
_judged_ev.unpersist()
states_auc = pd.DataFrame(_rows)
print(f"=== {GRAPH_NAME}: AUC on judged components (eval half), overall and by component size ===")
print(states_auc.pivot(index="target", columns="size", values="auc")[[b for b, _, _ in _size_bands]]
      .reindex(list(_auc_targets)).round(3).to_string())
print()

# Links as provided (each pair once, with all its sources), sampled components scaled by the sample only.
@stage_dataframe(write_format="parquet")
def links_by_class_fn(links_df, spark=None, write_path=None):
    return links_df.groupBy("cls").agg(F.count("*").alias("n"))


links_by_class = links_by_class_fn(links, spark=spark, write_path=f"{OUT_PATH}/links_by_class").toPandas()
links_by_class = links_by_class.assign(
    links_M=links_by_class["n"] * 100 / SAMPLE_PCT / 1e6,
    pct=100 * links_by_class["n"] / links_by_class["n"].sum(),
    cls=links_by_class["cls"].str.replace("link ", "", n=1),
).drop(columns="n").sort_values(["links_M", "cls"], ascending=[False, True])
print(f"=== {GRAPH_NAME}: links by source x type pair, {_SCALE.upper()} millions and % of links ===")
print(links_by_class.round(2).to_string(index=False))

# COMMAND ----------

_fig, _ax = plt.subplots(figsize=(9, 1.8))
_left = 0.0
for _k, _c in zip(STATES, STATE_COLORS):
    _v = states_full.set_index("state").loc[_k, "exp_M"]
    _ax.barh([GRAPH_NAME], [_v], left=_left, color=_c, label=_k, edgecolor="white", linewidth=2)
    if _v > 0.04 * states_full.set_index("state").loc["all", "exp_M"]:
        _ax.text(_left + _v / 2, 0, f"{_v:.1f}", ha="center", va="center", color="white", fontsize=9)
    _left += _v
_ax.set_xlabel(f"expected components (M, {_SCALE} est.)")
_ax.set_title(f"{GRAPH_NAME}: what the graph is made of", pad=30)
_ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.45), frameon=False)
for _s in ("top", "right"):
    _ax.spines[_s].set_visible(False)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## Full tables as CSV

# COMMAND ----------

for _name, _df in [("states_check", states_check), ("states_full", states_full), ("states_cal", states_cal),
                   ("states_auc", states_auc), ("token_weights", token_weights), ("links_by_class", links_by_class)]:
    print(f"--- {_name} ---")
    print(_df.assign(graph=GRAPH_NAME).to_csv(index=False))
