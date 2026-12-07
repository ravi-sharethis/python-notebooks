# Databricks notebook source
# MAGIC %md
# MAGIC # ID Graph -- ladder purity: naive Bayes P(homogeneous) and P(exact) for every component of V1..V5
# MAGIC
# MAGIC Scores how pure each multi-node component is (pure = one Affinity person),
# MAGIC whatever version built it. Uses ONLY rates notebook A measured on tune --
# MAGIC no rates are learned here. Full write-up with worked examples:
# MAGIC `IDGraph-local/reports/ladder_purity_model.md`.
# MAGIC
# MAGIC **Rates (A, tune, judgeable components, per size bucket):**
# MAGIC - link class (`<sources> <type pair>`, A's pair table) and node token
# MAGIC   (`<source set>:<type>`, A's token table): share of judgeable components of
# MAGIC   that size containing it that are pure; a thin cell falls back to the
# MAGIC   token's over-merge lift x the size's over-merge rate
# MAGIC - size prior: share of judgeable components of that size that are pure
# MAGIC
# MAGIC **Links count as the sources provided them.** Candidate links = pairs that
# MAGIC share a key, labelled with all the sources that put them together (one link
# MAGIC per pair). For a component of n nodes, n - 1 links are picked best-rated
# MAGIC first (a maximum spanning tree), so a pair seen in 2 sources counts once,
# MAGIC and a group of k nodes counts k - 1 links.
# MAGIC
# MAGIC **Scores:** start = logit(size prior); evidence of a token = logit(rate at
# MAGIC the size) - logit(size prior); tokens without a rate add 0.
# MAGIC - `p_raw` = 1 / (1 + e^-(start + all picked links + all nodes))
# MAGIC - `p_best` = from start + the strongest single token (link or node)
# MAGIC - `p_worst` = from start + the weakest picked link (the link the component
# MAGIC   can least do without)
# MAGIC - `p_pure` = logistic calibration of (nb_sum, log2 size) on tune components with
# MAGIC   REFERENCE_LABELLED labelled nodes
# MAGIC Checked on holdout, per version.
# MAGIC
# MAGIC Assumptions: A's rates come from today's graph (V5) and are applied to V1..V4 too.
# MAGIC The ladder's cut-offs were set with pair-level rates, a different measure.
# MAGIC
# MAGIC Run after notebook A (both splits) and the ladder notebook, same SAMPLE_PCT and
# MAGIC LABEL_SET. Writes under `IDGraph5_ladder/sample<pct>/purity_v2/`.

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
from pyspark.sql import types as T
from staging_df import _path_exists, in_slice, stage_dataframe, stage_sliced

# COMMAND ----------

# MAGIC %md ## Config

# COMMAND ----------

import math
import re

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array

GRAPH_ROOT = "s3://data-science-research/ravi/IDGraph5"
LADDER_ROOT = "s3://data-science-research/ravi/IDGraph5_ladder"

# Must match notebook A and the ladder (job-level parameters).
dbutils.widgets.text("SAMPLE_PCT", "100")
SAMPLE_PCT = int(dbutils.widgets.get("SAMPLE_PCT"))
dbutils.widgets.dropdown("LABEL_SET", "all", ["all", "hem"])
LABEL_SET = dbutils.widgets.get("LABEL_SET")
_LABEL_SUFFIX = "" if LABEL_SET == "all" else f"_{LABEL_SET}"

SPLITS = ["tune", "holdout"]
LADDER_PATH = f"{LADDER_ROOT}/sample{SAMPLE_PCT}"
PURITY_PATH = f"{LADDER_PATH}/purity_v2{_LABEL_SUFFIX}"
# Notebook A's tune tables (the rates).
A_TUNE_PATH = f"{GRAPH_ROOT}/component_quality" + ("" if SAMPLE_PCT >= 100 else f"_sample{SAMPLE_PCT}") + f"/tune{_LABEL_SUFFIX}"

VIA_LABELS = ["id5", "liid", "tapad"]
TYPE_SHORT = {"HEM_MD5": "HEM", "HARDWARE_IDFA": "IDFA", "HARDWARE_ANDROID_AD_ID": "AAID"}

# Same ladder as IDGraph_Ladder_Databricks.py: the version that adds each class.
CLASS_VERSION = {
    "tapad HEM-HEM": 2, "liid HEM-IDFA": 2, "tapad IDFA-IDFA": 2,
    "liid IDFA-IDFA": 3, "liid AAID-HEM": 3,
    "liid AAID-AAID": 4, "tapad AAID-HEM": 4, "tapad HEM-IDFA": 4,
    "tapad AAID-AAID": 4, "tapad AAID-IDFA": 4, "liid AAID-IDFA": 4,
}
VERSIONS = [1, 2, 3, 4, 5]

# Must match notebook A's size buckets.
COMPONENT_SIZE_BOUNDS = [1, 2, 4, 8, 16, 32, 64, 128, 1_000, 10_000, 100_000]
# A link class / node token needs this many judgeable components at a size for its own
# rate there; otherwise lift x the size's over-merge rate.
MIN_TOKEN_COMPONENTS = 50
RATE_CLIP = 0.01  # keeps a rate of 0 or 1 from giving unbounded evidence
# Calibration uses tune components with exactly this many labelled nodes; the holdout
# check uses holdout components with this many.
REFERENCE_LABELLED = 2
# Predicted-purity distribution: bands of this width from 0 to 1.
PURITY_BAND_WIDTH = 0.05
N_SCORE_BINS = 1000
LR_REG_PARAM = 0.001

_inputs = [f"{LADDER_PATH}/eval_nodes{_LABEL_SUFFIX}", f"{LADDER_PATH}/version_components{_LABEL_SUFFIX}"] + [
    f"{LADDER_PATH}/{s}{_LABEL_SUFFIX}/person_versions_v2" for s in SPLITS
] + [f"{LADDER_PATH}/pairs_{v}{_LABEL_SUFFIX}" for v in VIA_LABELS] + [
    f"{A_TUNE_PATH}/{t}" for t in ("graph_pair_health", "token_health", "component_summary")
]
_missing = [p for p in _inputs if not _path_exists(p)]
assert not _missing, f"missing inputs (run notebook A on both splits, then the ladder): {_missing}"
print(f"ladder purity on {LADDER_PATH}, labels from {LABEL_SET} matched nodes -> {PURITY_PATH}")

# COMMAND ----------

# MAGIC %md ## Helpers

# COMMAND ----------

# Display names (stored columns keep the old names): pure -> homogeneous, healthy -> exact,
# over-merged -> mixed, split / incomplete -> fragmented, can't tell -> unverifiable.
_LABEL_RE = [
    (r"over_merged", "mixed"), (r"over_share", "mixed_share"), (r"over_per_pure", "mixed_per_homogeneous"),
    (r"^over_", "mixed_"), (r"n_over", "n_mixed"), (r"cant_tell", "unverifiable"), (r"healthy", "exact"),
    (r"pure", "homogeneous"), (r"^merged", "mixed"), (r"^split", "fragmented"),
]


def _label(df):
    def name(c):
        if not isinstance(c, str):
            return c
        for a, b in _LABEL_RE:
            c = re.sub(a, b, c)
        return c
    out = df.rename(columns=name)
    out.index.name, out.columns.name = name(out.index.name), name(out.columns.name)
    return out


_type_short_map = F.create_map(*[F.lit(x) for kv in TYPE_SHORT.items() for x in kv])


def _short_type(col):
    # node_id is "<type>:<value>".
    t = F.substring_index(F.col(col), ":", 1)
    return F.coalesce(_type_short_map[t], t)


def _py_short_type(node_id):
    t = node_id.split(":", 1)[0]
    return TYPE_SHORT.get(t, t)


def _read(path):
    return spark.read.parquet(path).drop("slice")


def _logit(p):
    p = min(max(p, RATE_CLIP), 1 - RATE_CLIP)
    return math.log(p / (1 - p))


def _py_size_bucket(n):
    lo = COMPONENT_SIZE_BOUNDS[0]
    for hi in COMPONENT_SIZE_BOUNDS:
        if n <= hi:
            return str(hi) if lo == hi else f"{lo}-{hi}"
        lo = hi + 1
    return f"{COMPONENT_SIZE_BOUNDS[-1] + 1}+"


def _auc(h):
    """AUC from a histogram of (bin, n, n_pos)."""
    h = h.sort_values("bin", ascending=False)
    pos = h["n_pos"].astype(float)
    neg = h["n"] - pos
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return float((neg * (pos.cumsum() - pos + pos / 2)).sum() / (n_pos * n_neg))


# COMMAND ----------

# MAGIC %md ## 1. Rates from notebook A (tune)
# MAGIC Small tables, built in pandas:
# MAGIC - `size_priors_pd`: per size bucket, pure share of judgeable components
# MAGIC - `rates_pd`: per token (`link <sources> <type pair>` / `node <source set>:<type>`)
# MAGIC   x size bucket: rate, where it came from, and evidence = logit(rate) - logit(size prior)

# COMMAND ----------


def _token_size_rates(df, prefix, over_rate):
    """df: token, size_bucket, n_judgeable, n_over_merged -> one row per token x size bucket."""
    df = df.merge(over_rate.rename("over_rate").reset_index(), on="size_bucket", how="left")
    df["exp_over"] = df["n_judgeable"] * df["over_rate"]
    lift = df.groupby("token")[["n_over_merged", "exp_over"]].sum()
    lift = (lift["n_over_merged"] / lift["exp_over"]).rename("lift")
    grid = pd.MultiIndex.from_product([lift.index, over_rate.index], names=["token", "size_bucket"]).to_frame(index=False)
    grid = grid.merge(df[["token", "size_bucket", "n_judgeable", "n_over_merged"]], on=["token", "size_bucket"], how="left")
    grid = grid.merge(over_rate.rename("over_rate").reset_index(), on="size_bucket").merge(lift.reset_index(), on="token")
    own = grid["n_judgeable"].fillna(0) >= MIN_TOKEN_COMPONENTS
    grid["rate"] = np.where(own, 1 - grid["n_over_merged"] / grid["n_judgeable"].where(own, 1), 1 - grid["lift"] * grid["over_rate"])
    grid["rate_source"] = np.where(own, "token x size", "lift fallback")
    grid["token"] = prefix + grid["token"]
    return grid


def _a_rates():
    cs = _read(f"{A_TUNE_PATH}/component_summary").filter(F.col("judgeable")).groupBy("size_bucket").agg(
        F.count("*").alias("n"), F.sum(F.col("over_merged").cast("long")).alias("n_over")
    ).toPandas().set_index("size_bucket")
    cs["over_rate"] = cs["n_over"] / cs["n"]
    cs["prior"] = 1 - cs["over_rate"]
    global_prior = 1 - cs["n_over"].sum() / cs["n"].sum()

    ph = _read(f"{A_TUNE_PATH}/graph_pair_health").groupBy("sources", "type_pair", "size_bucket").agg(
        F.sum("n_judgeable").alias("n_judgeable"), F.sum("n_over_merged").alias("n_over_merged")
    ).toPandas()
    ph["token"] = ph["sources"] + " " + ph["type_pair"]
    th = _read(f"{A_TUNE_PATH}/token_health").select("token", "size_bucket", "n_judgeable", "n_over_merged").toPandas()
    rates = pd.concat([
        _token_size_rates(ph[["token", "size_bucket", "n_judgeable", "n_over_merged"]], "link ", cs["over_rate"]),
        _token_size_rates(th, "node ", cs["over_rate"]),
    ], ignore_index=True)
    rates["prior"] = rates["size_bucket"].map(cs["prior"])
    rates["evidence"] = [_logit(r) - _logit(p) for r, p in zip(rates["rate"], rates["prior"])]
    return cs.reset_index(), global_prior, rates


size_priors_pd, GLOBAL_PRIOR, rates_pd = _a_rates()
# Plain dicts for the per-component pass (small: tokens x size buckets).
EVIDENCE = {(t, b): e for t, b, e in zip(rates_pd["token"], rates_pd["size_bucket"], rates_pd["evidence"])}
START = {b: _logit(p) for b, p in zip(size_priors_pd["size_bucket"], size_priors_pd["prior"])}
print(f"component prior over all sizes (A, tune): {GLOBAL_PRIOR:.4f}; {len(rates_pd)} token x size rates")

# COMMAND ----------

# MAGIC %md ## 2. Links with their class and version
# MAGIC Every candidate link (pairs per source from the ladder, unioned): `cls` =
# MAGIC `<all sources that link the pair> <type pair>`, `level` = the version that adds it.

# COMMAND ----------

_class_map = F.create_map(*[F.lit(x) for kv in CLASS_VERSION.items() for x in kv])


@stage_dataframe(write_format="parquet")
def ladder_links_fn(parts, spark=None, write_path=None):
    unioned = None
    for p, v in zip(parts, VIA_LABELS):
        p = p.withColumn("via_type", F.lit(v))
        unioned = p if unioned is None else unioned.unionByName(p)
    pairs = unioned.groupBy("component", "node_a", "node_b").agg(F.array_sort(F.collect_set("via_type")).alias("sources"))
    type_pair = F.concat_ws("-", F.array_sort(F.array(_short_type("node_a"), _short_type("node_b"))))
    single_cls = F.concat(F.col("sources")[0], F.lit(" "), type_pair)
    level = F.when(F.size("sources") >= 2, F.lit(1)).otherwise(F.coalesce(_class_map[single_cls], F.lit(5)))
    return pairs.select(
        "component", "node_a", "node_b",
        F.concat(F.concat_ws("+", "sources"), F.lit(" "), type_pair).alias("cls"),
        level.cast("int").alias("level"),
    )


eval_nodes = _read(f"{LADDER_PATH}/eval_nodes{_LABEL_SUFFIX}")
ladder_links = ladder_links_fn(
    [_read(f"{LADDER_PATH}/pairs_{v}{_LABEL_SUFFIX}") for v in VIA_LABELS], spark=spark, write_path=f"{PURITY_PATH}/ladder_links"
)

# COMMAND ----------

# MAGIC %md ## 3. Score every multi-node component of every version
# MAGIC One pass per sampled component (applyInPandas). For each version: the
# MAGIC version's links form its components; for each multi-node component, its
# MAGIC size bucket selects the rates; n - 1 links are picked best evidence first
# MAGIC (unrated last) as a maximum spanning tree; tokens = picked links + one node
# MAGIC token per node (`<source set>:<type>`, source set = sources of the node's
# MAGIC links in that version). Output per component: `tokens` (picked links and
# MAGIC nodes, with counts), `start`, `nb_sum`, `ev_best`, `ev_worst`, and the labels
# MAGIC per split (`n_single_*` labelled nodes, `n_afs_*` distinct Affinity persons).

# COMMAND ----------

_SCORE_SCHEMA = T.StructType(
    [
        T.StructField("version", T.IntegerType()),
        T.StructField("vcomp", T.StringType()),
        T.StructField("size", T.LongType()),
        T.StructField("size_bucket", T.StringType()),
        T.StructField("tokens", T.MapType(T.StringType(), T.LongType())),
        T.StructField("start", T.DoubleType()),
        T.StructField("nb_sum", T.DoubleType()),
        T.StructField("ev_best", T.DoubleType()),
        T.StructField("ev_worst", T.DoubleType()),
    ]
    + [f for s in SPLITS for f in (T.StructField(f"n_single_{s}", T.LongType()), T.StructField(f"n_afs_{s}", T.LongType()))]
)


def _make_scorer(evidence, start, global_start):
    def _score_components(pdf):
        comp = str(pdf["component"].iloc[0])
        is_node = pdf["level"] == 0
        nodes_ = list(pdf.loc[is_node, "node_a"])
        afs = {s: dict(zip(pdf.loc[is_node, "node_a"], pdf.loc[is_node, f"afs_{s}"])) for s in SPLITS}
        e = pdf[~is_node]
        edges = list(zip(e["node_a"], e["node_b"], e["level"], e["cls"]))
        out = []
        for v in VERSIONS:
            ev_links = [x for x in edges if x[2] <= v]
            # components of this version
            parent = {n: n for n in nodes_}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            node_src = {}
            for a, b, _, cls in ev_links:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                srcs = cls.split(" ", 1)[0].split("+")
                node_src.setdefault(a, set()).update(srcs)
                node_src.setdefault(b, set()).update(srcs)
            groups, comp_links = {}, {}
            for n in nodes_:
                groups.setdefault(find(n), []).append(n)
            for x in ev_links:
                comp_links.setdefault(find(x[0]), []).append(x)
            for root, members in groups.items():
                if len(members) < 2:
                    continue
                bucket = _py_size_bucket(len(members))
                st = start.get(bucket, global_start)
                # maximum spanning tree: best evidence first, unrated (None) last
                cand = [(evidence.get((f"link {cls}", bucket)), a, b, cls) for a, b, _, cls in comp_links.get(root, [])]
                cand.sort(key=lambda c: 1e9 if c[0] is None else -c[0])
                p2 = {n: n for n in members}

                def find2(x):
                    while p2[x] != x:
                        p2[x] = p2[p2[x]]
                        x = p2[x]
                    return x

                tokens, link_evs = {}, []
                for ev, a, b, cls in cand:
                    ra, rb = find2(a), find2(b)
                    if ra == rb:
                        continue
                    p2[max(ra, rb)] = min(ra, rb)
                    tokens[f"link {cls}"] = tokens.get(f"link {cls}", 0) + 1
                    link_evs.append(0.0 if ev is None else ev)
                node_evs = []
                for n in members:
                    k = f"node {'+'.join(sorted(node_src.get(n, ())))}:{_py_short_type(n)}"
                    tokens[k] = tokens.get(k, 0) + 1
                    node_evs.append(evidence.get((k, bucket), 0.0))
                row = {
                    "version": v, "vcomp": f"{comp}|{root}", "size": len(members), "size_bucket": bucket,
                    "tokens": tokens, "start": st, "nb_sum": st + sum(link_evs) + sum(node_evs),
                    "ev_best": max(link_evs + node_evs), "ev_worst": min(link_evs),
                }
                for s in SPLITS:
                    ids = [afs[s][n] for n in members if isinstance(afs[s][n], str)]
                    row[f"n_single_{s}"] = len(ids)
                    row[f"n_afs_{s}"] = len(set(ids))
                out.append(row)
        return pd.DataFrame(out, columns=[f.name for f in _SCORE_SCHEMA.fields])

    return _score_components


def _score_all(eval_df, links_df, scorer):
    node_rows = eval_df.select(
        "component", F.col("node_id").alias("node_a"), F.col("node_id").alias("node_b"),
        F.lit(0).alias("level"), F.lit(None).cast("string").alias("cls"), *[f"afs_{s}" for s in SPLITS],
    )
    edge_rows = links_df.select(
        "component", "node_a", "node_b", "level", "cls", *[F.lit(None).cast("string").alias(f"afs_{s}") for s in SPLITS]
    )
    sig = lambda c: 1 / (1 + F.exp(-c))
    return (
        node_rows.unionByName(edge_rows).groupBy("component").applyInPandas(scorer, schema=_SCORE_SCHEMA)
        .withColumn("p_raw", sig(F.col("nb_sum")))
        .withColumn("p_best", sig(F.col("start") + F.col("ev_best")))
        .withColumn("p_worst", sig(F.col("start") + F.col("ev_worst")))
        .withColumn("log2_size", F.log2(F.col("size").cast("double")))
    )


@stage_dataframe(write_format="parquet")
def component_scores_fn(eval_df, links_df, spark=None, write_path=None):
    return _score_all(eval_df, links_df, _make_scorer(EVIDENCE, START, _logit(GLOBAL_PRIOR)))


component_scores = component_scores_fn(eval_nodes, ladder_links, spark=spark, write_path=f"{PURITY_PATH}/component_scores")

# COMMAND ----------

# MAGIC %md ## 4. Calibrate (tune), score every component
# MAGIC `p_pure` = logistic regression on (nb_sum, log2 size), fitted on tune
# MAGIC components with REFERENCE_LABELLED labelled nodes.

# COMMAND ----------


def _reference(df, split):
    return df.filter(F.col(f"n_single_{split}") == REFERENCE_LABELLED).withColumn(
        "label", (F.col(f"n_afs_{split}") == 1).cast("double")
    )


_calib_path = f"{PURITY_PATH}/fitted_calibration"
if _path_exists(_calib_path):
    calibration = PipelineModel.load(_calib_path)
else:
    calibration = Pipeline(stages=[
        VectorAssembler(inputCols=["nb_sum", "log2_size"], outputCol="cal_x"),
        LogisticRegression(featuresCol="cal_x", labelCol="label", regParam=LR_REG_PARAM, probabilityCol="cal_prob",
                           rawPredictionCol="cal_raw", predictionCol="cal_pred"),
    ]).fit(_reference(component_scores, "tune"))
    calibration.write().overwrite().save(_calib_path)


@stage_dataframe(write_format="parquet")
def purity_scores_fn(scores_df, spark=None, write_path=None):
    return calibration.transform(scores_df).withColumn("p_pure", vector_to_array("cal_prob")[1]).select(
        "version", "vcomp", "size", "size_bucket", "nb_sum", "p_raw", "p_best", "p_worst", "p_pure",
        *[c for s in SPLITS for c in (f"n_single_{s}", f"n_afs_{s}")],
    )


purity_scores = purity_scores_fn(component_scores, spark=spark, write_path=f"{PURITY_PATH}/purity_scores")

# COMMAND ----------

# MAGIC %md ## 5. Purity vs coverage, and link-class scale in V5
# MAGIC **Curve:** rank a version's multi-node components by `p_pure` and keep the top ones.
# MAGIC At each cut-off: share of V5's multi-node components and of the sample's nodes kept
# MAGIC in them, and % pure of the kept components with REFERENCE_LABELLED labelled nodes
# MAGIC (per split; holdout is the check), and % healthy (pure and no Affinity person with
# MAGIC nodes in another component, singletons included; the ladder's flag). Whole versions
# MAGIC V1..V4 are the points to beat: is the top of V5 purer / healthier than V_k at the
# MAGIC same coverage?
# MAGIC
# MAGIC **Components judged by Affinity (the main table):** every version's multi-node components with
# MAGIC 2+ labelled nodes, as pure (one Affinity person), over-merged (2+ Affinity persons) or healthy
# MAGIC (pure and complete), all as % of V5's multi-node components, so V1..V5 and the curves share one
# MAGIC denominator. The rest are "can't tell" (fewer than 2 labelled nodes). Also by labelled-node bucket.
# MAGIC
# MAGIC **Link-class scale:** per link class (`<sources> <type pair>`) in V5: links (pairs
# MAGIC sharing a key), V5 components holding at least one, and links the purity model picks
# MAGIC (n - 1 per component), each as % of the V5 total.

# COMMAND ----------

# Curve: versions ranked by p_pure; cut-offs keep the top CURVE_STEP_PCT, 2x, ... of the version's components.
CURVE_VERSIONS = [2, 5]
CURVE_STEP_PCT = 10
SWEEP_STEP = 0.01  # V5 vs V2 score cut-off sweep: one row per this step of p_pure


@stage_dataframe(write_format="parquet")
def component_incomplete_fn(vc_df, person_dfs, spark=None, write_path=None):
    # Same flag as the ladder: an Affinity person in the component has nodes in another component
    # (singletons and components outside the evaluated set included). It does not depend on which
    # other components a cut-off keeps: a dropped component's nodes become singletons, still elsewhere.
    out = None
    for s, person_df in zip(SPLITS, person_dfs):
        inc = (
            vc_df.filter(F.size(f"afs_list_{s}") > 0)
            .select("version", "vcomp", F.explode(f"afs_list_{s}").alias("afs_id"))
            .join(person_df.select("version", "afs_id", "n_spread"), on=["version", "afs_id"])
            .groupBy("version", "vcomp")
            .agg(F.max((F.col("n_spread") >= 2).cast("int")).alias(f"incomplete_{s}"))
        )
        out = inc if out is None else out.join(inc, on=["version", "vcomp"], how="full")
    return out.fillna(0)


@stage_dataframe(write_format="parquet")
def purity_health_fn(scores_df, inc_df, spark=None, write_path=None):
    # purity_scores + incomplete_<split> (0 for components without a single-person label).
    return scores_df.join(inc_df, on=["version", "vcomp"], how="left").fillna(0, subset=[f"incomplete_{s}" for s in SPLITS])


@stage_dataframe(write_format="parquet")
def coverage_bins_fn(scores_df, spark=None, write_path=None):
    score_bin = F.least(F.floor(F.col("p_pure") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).cast("int")
    aggs = [F.count("*").alias("n_comps"), F.sum("size").alias("n_nodes")]
    for s in SPLITS:
        ref = F.col(f"n_single_{s}") == REFERENCE_LABELLED
        pure = ref & (F.col(f"n_afs_{s}") == 1)
        aggs += [
            F.sum(ref.cast("long")).alias(f"n_ref_{s}"),
            F.sum(pure.cast("long")).alias(f"n_pure_{s}"),
            F.sum((pure & (F.col(f"incomplete_{s}") == 0)).cast("long")).alias(f"n_healthy_{s}"),
        ]
    return scores_df.groupBy("version", score_bin.alias("bin")).agg(*aggs)


# Labelled-node buckets for the judged-components table: (name, min, max); None = no upper bound.
LABELLED_BUCKETS = [("2", 2, 2), ("3to4", 3, 4), ("5plus", 5, None)]
_LB_NAME = {"2": "2", "3to4": "3-4", "5plus": "5+"}


@stage_dataframe(write_format="parquet")
def judged_bins_fn(scores_df, spark=None, write_path=None):
    # Per (version, score bin), per split and labelled-node bucket: components with 2+ labelled nodes that
    # are pure (one Affinity person), over-merged (2+), and healthy (pure and complete).
    score_bin = F.least(F.floor(F.col("p_pure") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).cast("int")
    aggs = []
    for s in SPLITS:
        n = F.col(f"n_single_{s}")
        for b, lo, hi in LABELLED_BUCKETS:
            in_b = (n >= lo) if hi is None else n.between(lo, hi)
            pure = in_b & (F.col(f"n_afs_{s}") == 1)
            aggs += [
                F.sum(pure.cast("long")).alias(f"n_pure_{s}_{b}"),
                F.sum((in_b & (F.col(f"n_afs_{s}") >= 2)).cast("long")).alias(f"n_over_{s}_{b}"),
                F.sum((pure & (F.col(f"incomplete_{s}") == 0)).cast("long")).alias(f"n_healthy_{s}_{b}"),
            ]
    return scores_df.groupBy("version", score_bin.alias("bin")).agg(*aggs)


@stage_dataframe(write_format="parquet")
def class_scale_fn(links_df, scores_df, spark=None, write_path=None):
    links = links_df.groupBy("cls").agg(
        F.min("level").alias("level"), F.count("*").alias("n_links"), F.countDistinct("component").alias("n_comps")
    )
    picked = (
        scores_df.filter(F.col("version") == 5)
        .select(F.explode("tokens").alias("token", "n"))
        .filter(F.col("token").startswith("link "))
        .groupBy(F.expr("substring(token, 6)").alias("cls"))
        .agg(F.sum("n").alias("n_picked"))
    )
    return links.join(picked, on="cls", how="left").fillna(0, subset=["n_picked"])


component_incomplete = component_incomplete_fn(
    _read(f"{LADDER_PATH}/version_components{_LABEL_SUFFIX}"),
    [_read(f"{LADDER_PATH}/{s}{_LABEL_SUFFIX}/person_versions_v2") for s in SPLITS],
    spark=spark, write_path=f"{PURITY_PATH}/component_incomplete",
)
purity_health = purity_health_fn(purity_scores, component_incomplete, spark=spark, write_path=f"{PURITY_PATH}/purity_health")
coverage_bins = coverage_bins_fn(purity_health, spark=spark, write_path=f"{PURITY_PATH}/coverage_bins_v2")
judged_bins = judged_bins_fn(purity_health, spark=spark, write_path=f"{PURITY_PATH}/judged_bins")

# P(exact): the same score (nb_sum, log2 size) calibrated on exact (homogeneous and complete) instead of homogeneous,
# on the same tune components with REFERENCE_LABELLED labelled nodes.
_calib_exact_path = f"{PURITY_PATH}/fitted_calibration_exact"
_with_log2 = lambda df: df.withColumn("log2_size", F.log2(F.col("size").cast("double")))
if _path_exists(_calib_exact_path):
    calibration_exact = PipelineModel.load(_calib_exact_path)
else:
    calibration_exact = Pipeline(stages=[
        VectorAssembler(inputCols=["nb_sum", "log2_size"], outputCol="cal_x"),
        LogisticRegression(featuresCol="cal_x", labelCol="label", regParam=LR_REG_PARAM, probabilityCol="cal_prob",
                           rawPredictionCol="cal_raw", predictionCol="cal_pred"),
    ]).fit(_with_log2(_reference(purity_health, "tune")).withColumn(
        "label", ((F.col("label") == 1) & (F.col("incomplete_tune") == 0)).cast("double")))
    calibration_exact.write().overwrite().save(_calib_exact_path)


@stage_dataframe(write_format="parquet")
def purity_exact_fn(health_df, spark=None, write_path=None):
    # purity_health + p_exact for every multi-node component.
    return (
        calibration_exact.transform(_with_log2(health_df))
        .withColumn("p_exact", vector_to_array("cal_prob")[1])
        .drop("cal_x", "cal_raw", "cal_prob", "cal_pred", "log2_size")
    )


@stage_dataframe(write_format="parquet")
def expected_bins_fn(exact_df, spark=None, write_path=None):
    # Per (version, p_pure bin): components and summed P(homogeneous) / P(exact) (expected counts on every
    # component); per split, on judged components (2 and 2+ labelled nodes): count, summed scores, actual counts.
    score_bin = F.least(F.floor(F.col("p_pure") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).cast("int")
    aggs = [F.count("*").alias("n_comps"), F.sum("p_pure").alias("e_hom"), F.sum("p_exact").alias("e_exact")]
    for s in SPLITS:
        n = F.col(f"n_single_{s}")
        hom = F.col(f"n_afs_{s}") == 1
        exact = hom & (F.col(f"incomplete_{s}") == 0)
        for b, cond in (("2", n == 2), ("2plus", n >= 2)):
            aggs += [
                F.sum(cond.cast("long")).alias(f"n_j_{s}_{b}"),
                F.sum(F.when(cond, F.col("p_pure")).otherwise(0.0)).alias(f"e_hom_{s}_{b}"),
                F.sum(F.when(cond, F.col("p_exact")).otherwise(0.0)).alias(f"e_exact_{s}_{b}"),
                F.sum((cond & hom).cast("long")).alias(f"a_hom_{s}_{b}"),
                F.sum((cond & exact).cast("long")).alias(f"a_exact_{s}_{b}"),
            ]
    return exact_df.groupBy("version", score_bin.alias("bin")).agg(*aggs)


purity_exact = purity_exact_fn(purity_health, spark=spark, write_path=f"{PURITY_PATH}/purity_exact")
expected_bins = expected_bins_fn(purity_exact, spark=spark, write_path=f"{PURITY_PATH}/expected_bins")
class_scale = class_scale_fn(ladder_links, component_scores, spark=spark, write_path=f"{PURITY_PATH}/class_scale")

# COMMAND ----------

# MAGIC %md ## 6. Trade-off on fixed denominators: people assembled, pairwise precision / recall
# MAGIC Every version holds the same nodes and labels (only links change), so these measures
# MAGIC compare V1..V5 and score cut-offs on one base. Per split:
# MAGIC - **Population:** Affinity persons with 2+ labelled nodes, all of whose components in
# MAGIC   today's graph are in the sample (the others can never be assembled; their count is reported).
# MAGIC - **Assembled:** all the person's labelled nodes in one multi-node component holding no
# MAGIC   other Affinity person. **Merged:** a labelled node of theirs shares a multi-node
# MAGIC   component with another Affinity person. **Split:** neither (spread over 2+ components or
# MAGIC   singletons). The three sum to 100%. **Unlinked** (part of split): every labelled node a singleton.
# MAGIC - **Pairwise**, over all labelled nodes in the sample (evaluation counts only; nothing is
# MAGIC   scored from these pairs): recall = same-person pairs in one multi-node component / all
# MAGIC   same-person pairs (fixed across versions); precision = same-person pairs / all labelled
# MAGIC   pairs sharing a multi-node component; f1.
# MAGIC - **Cut-offs:** keep a version's multi-node components with p_pure >= the cut, dissolve the
# MAGIC   rest into singletons. A whole version = keep everything.

# COMMAND ----------

_PC_SCHEMA = T.StructType(
    [T.StructField("version", T.IntegerType()), T.StructField("vcomp", T.StringType()), T.StructField("size", T.LongType())]
    + [T.StructField(f"afs_counts_{s}", T.MapType(T.StringType(), T.LongType())) for s in SPLITS]
)


def _person_comps(pdf):
    # Same components and ids as the scorer (root = smallest node id), singletons included;
    # emits only components with a labelled node: per split, labelled nodes per Affinity person.
    comp = str(pdf["component"].iloc[0])
    is_node = pdf["level"] == 0
    nodes_ = list(pdf.loc[is_node, "node_a"])
    afs = {s: dict(zip(pdf.loc[is_node, "node_a"], pdf.loc[is_node, f"afs_{s}"])) for s in SPLITS}
    e = pdf[~is_node].sort_values("level")
    elist = list(zip(e["node_a"], e["node_b"], e["level"]))
    parent = {n: n for n in nodes_}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out, i = [], 0
    for v in VERSIONS:
        while i < len(elist) and elist[i][2] <= v:
            a, b, _ = elist[i]
            if a in parent and b in parent:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            i += 1
        groups = {}
        for n in nodes_:
            groups.setdefault(find(n), []).append(n)
        for root, members in groups.items():
            counts = {}
            for s in SPLITS:
                c = {}
                for n in members:
                    if isinstance(afs[s][n], str):
                        c[afs[s][n]] = c.get(afs[s][n], 0) + 1
                counts[s] = c
            if any(counts.values()):
                out.append({"version": v, "vcomp": f"{comp}|{root}", "size": len(members),
                            **{f"afs_counts_{s}": counts[s] for s in SPLITS}})
    return pd.DataFrame(out, columns=[f.name for f in _PC_SCHEMA.fields])


@stage_dataframe(write_format="parquet")
def person_comps_fn(eval_df, links_df, spark=None, write_path=None):
    node_rows = eval_df.select(
        "component", F.col("node_id").alias("node_a"), F.col("node_id").alias("node_b"),
        F.lit(0).alias("level"), *[f"afs_{s}" for s in SPLITS],
    )
    edge_rows = links_df.select(
        "component", "node_a", "node_b", "level", *[F.lit(None).cast("string").alias(f"afs_{s}") for s in SPLITS]
    )
    return node_rows.unionByName(edge_rows).groupBy("component").applyInPandas(_person_comps, schema=_PC_SCHEMA)


@stage_dataframe(write_format="parquet")
def person_rows_fn(pc_df, scores_df, spark=None, write_path=None):
    # One row per (version, split, version component, Affinity person): k = the person's labelled
    # nodes in it, n_afs = Affinity persons in it, bin = its p_pure bin (-1 for singletons).
    score_bin = F.least(F.floor(F.col("p_pure") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).cast("int")
    rows = None
    for s in SPLITS:
        r = pc_df.select(
            "version", "vcomp", "size", F.lit(s).alias("split"), F.size(f"afs_counts_{s}").alias("n_afs"),
            F.explode(f"afs_counts_{s}").alias("afs_id", "k"),
        )
        rows = r if rows is None else rows.unionByName(r)
    bins = scores_df.select("version", "vcomp", score_bin.alias("bin"))
    return rows.join(bins, on=["version", "vcomp"], how="left").fillna(-1, subset=["bin"])


@stage_dataframe(write_format="parquet")
def person_outcomes_fn(rows_df, person_dfs, spark=None, write_path=None):
    # Per (version, split, person): a_bin / m_bin / l_bin = the highest cut at which the person is
    # still assembled / merged / linked (-1 = never). At cut b: assembled if a_bin >= b, etc.
    multi = F.col("size") >= 2
    per = rows_df.groupBy("version", "split", "afs_id").agg(
        F.sum("k").alias("n_labelled"),
        F.count("*").alias("n_vcomps"),
        F.max("n_afs").alias("max_afs"),
        F.max(F.when(multi, F.col("bin"))).alias("l_bin"),
        F.max(F.when(multi & (F.col("n_afs") >= 2), F.col("bin"))).alias("m_bin"),
    )
    assembled = (F.col("n_vcomps") == 1) & (F.col("max_afs") == 1) & F.col("l_bin").isNotNull()
    inside = None
    for s, person_df in zip(SPLITS, person_dfs):
        x = person_df.filter(F.col("version") == 5).select(
            F.lit(s).alias("split"), F.col("afs_id").cast("string").alias("afs_id"),
            (F.col("n_base_total") == F.col("n_base_in")).alias("inside"),
        )
        inside = x if inside is None else inside.unionByName(x)
    return (
        per.withColumn("a_bin", F.when(assembled, F.col("l_bin")).otherwise(F.lit(-1)))
        .fillna(-1, subset=["l_bin", "m_bin"])
        .join(inside, on=["split", "afs_id"], how="left")
        .fillna(False, subset=["inside"])
        .select("version", "split", "afs_id", "n_labelled", "inside", "a_bin", "m_bin", "l_bin")
    )


@stage_dataframe(write_format="parquet")
def pair_bins_fn(rows_df, spark=None, write_path=None):
    # Per (version, split, bin): labelled pairs sharing a multi-node component, and same-person ones.
    per_comp = rows_df.filter(F.col("size") >= 2).groupBy("version", "split", "vcomp", "bin").agg(
        F.sum((F.col("k") * (F.col("k") - 1) / 2).cast("long")).alias("n_same"), F.sum("k").alias("n")
    )
    return per_comp.groupBy("version", "split", "bin").agg(
        F.sum("n_same").alias("n_same_pairs"), F.sum((F.col("n") * (F.col("n") - 1) / 2).cast("long")).alias("n_pairs")
    )


person_comps = person_comps_fn(eval_nodes, ladder_links, spark=spark, write_path=f"{PURITY_PATH}/person_comps")
person_rows = person_rows_fn(person_comps, purity_scores, spark=spark, write_path=f"{PURITY_PATH}/person_rows")
person_outcomes = person_outcomes_fn(
    person_rows, [_read(f"{LADDER_PATH}/{s}{_LABEL_SUFFIX}/person_versions_v2") for s in SPLITS],
    spark=spark, write_path=f"{PURITY_PATH}/person_outcomes",
)
pair_bins = pair_bins_fn(person_rows, spark=spark, write_path=f"{PURITY_PATH}/pair_bins")


# COMMAND ----------

# MAGIC %md ## 7. Component-level fit / eval split: rates, calibration and expected counts without leakage
# MAGIC Sections 1-6 take their rates from notebook A's tune split, which splits Affinity PERSONS: holdout is then
# MAGIC judged on the same components that set the rates. Here every V5 component goes to a fit or an eval half
# MAGIC (hash of its id); V1..V4 components sit inside V5's and inherit it. Labels use ALL Affinity persons (tune
# MAGIC and holdout are disjoint, so counts add). Fit half only: size prior, link-class rates (all links, as
# MAGIC provided), node-token rates (same smoothing as section 1), and the calibrations of P(homogeneous) and
# MAGIC P(exact). Every component is re-scored with these rates. Reported on the eval half: calibration check (2 and
# MAGIC 3+ labelled nodes), expected counts on EVERY component (summed P), and V5 cut-offs vs V2: same mean
# MAGIC P(homogeneous), same expected mixed, and best value E[homogeneous] - c x E[mixed] for c in VALUE_COSTS
# MAGIC (calibrated P: best cut-off = c / (1 + c)).

# COMMAND ----------

SPLIT_SALT = "fit-eval-v1"
VALUE_COSTS = [1, 2, 3]
SPLIT_PATH = f"{LADDER_PATH}/purity_split{_LABEL_SUFFIX}"
# vcomp = "<V5 component>|<root>": strip the last "|<root>".
_comp_of_vcomp = F.expr("substring(vcomp, 1, length(vcomp) - length(substring_index(vcomp, '|', -1)) - 1)")
_half_of_comp = F.when(F.pmod(F.xxhash64(F.concat(F.lit(SPLIT_SALT), F.col("component"))), F.lit(2)) == 0, "fit").otherwise("eval")


@stage_dataframe(write_format="parquet")
def split_labels_fn(scores_df, inc_df, spark=None, write_path=None):
    # Per component of every version: half (from its V5 component) and labels from all Affinity persons.
    return (
        scores_df.select("version", "vcomp", "size", "size_bucket", "tokens",
                         *[c for s in SPLITS for c in (f"n_single_{s}", f"n_afs_{s}")])
        .join(inc_df, on=["version", "vcomp"], how="left").fillna(0, subset=[f"incomplete_{s}" for s in SPLITS])
        .withColumn("component", _comp_of_vcomp)
        .withColumn("half", _half_of_comp)
        .withColumn("n_single_all", sum(F.col(f"n_single_{s}") for s in SPLITS))
        .withColumn("n_afs_all", sum(F.col(f"n_afs_{s}") for s in SPLITS))
        .withColumn("incomplete_all", F.greatest(*[F.col(f"incomplete_{s}") for s in SPLITS]))
        .select("version", "vcomp", "component", "half", "size", "size_bucket", "tokens",
                "n_single_all", "n_afs_all", "incomplete_all")
    )


def _fit_judged(labels_df):
    # Fit-half V5 components with 2+ labelled nodes; over = 2+ Affinity persons.
    return labels_df.filter((F.col("version") == 5) & (F.col("half") == "fit") & (F.col("n_single_all") >= 2)).withColumn(
        "over", (F.col("n_afs_all") >= 2).cast("long"))


@stage_dataframe(write_format="parquet")
def fit_link_health_fn(labels_df, links_df, spark=None, write_path=None):
    # Per link class (every link, as provided) x size bucket: fit-half judged V5 components containing it.
    comps = _fit_judged(labels_df).select("component", "size_bucket", "over")
    return (
        links_df.select("component", "cls").distinct().join(comps, on="component")
        .groupBy(F.col("cls").alias("token"), "size_bucket")
        .agg(F.count("*").alias("n_judgeable"), F.sum("over").alias("n_over_merged"))
    )


@stage_dataframe(write_format="parquet")
def fit_node_health_fn(labels_df, spark=None, write_path=None):
    # Per node token (<source set>:<type>) x size bucket: fit-half judged V5 components containing it.
    return (
        _fit_judged(labels_df).select("size_bucket", "over", F.explode(F.map_keys("tokens")).alias("token"))
        .filter(F.col("token").startswith("node ")).withColumn("token", F.expr("substring(token, 6)"))
        .groupBy("token", "size_bucket").agg(F.count("*").alias("n_judgeable"), F.sum("over").alias("n_over_merged"))
    )


split_labels = split_labels_fn(component_scores, component_incomplete, spark=spark, write_path=f"{SPLIT_PATH}/split_labels")
fit_link_health = fit_link_health_fn(split_labels, ladder_links, spark=spark, write_path=f"{SPLIT_PATH}/fit_link_health")
fit_node_health = fit_node_health_fn(split_labels, spark=spark, write_path=f"{SPLIT_PATH}/fit_node_health")


def _fit_rates():
    sp = _fit_judged(split_labels).groupBy("size_bucket").agg(
        F.count("*").alias("n"), F.sum("over").alias("n_over")).toPandas().set_index("size_bucket")
    sp["over_rate"] = sp["n_over"] / sp["n"]
    sp["prior"] = 1 - sp["over_rate"]
    g = 1 - sp["n_over"].sum() / sp["n"].sum()
    rates = pd.concat([
        _token_size_rates(fit_link_health.toPandas(), "link ", sp["over_rate"]),
        _token_size_rates(fit_node_health.toPandas(), "node ", sp["over_rate"]),
    ], ignore_index=True)
    rates["prior"] = rates["size_bucket"].map(sp["prior"])
    rates["evidence"] = [_logit(r) - _logit(p) for r, p in zip(rates["rate"], rates["prior"])]
    return sp.reset_index(), g, rates


split_priors_pd, SPLIT_GLOBAL_PRIOR, split_rates_pd = _fit_rates()
SPLIT_EVIDENCE = {(t, b): e for t, b, e in zip(split_rates_pd["token"], split_rates_pd["size_bucket"], split_rates_pd["evidence"])}
SPLIT_START = {b: _logit(p) for b, p in zip(split_priors_pd["size_bucket"], split_priors_pd["prior"])}


@stage_dataframe(write_format="parquet")
def component_scores_split_fn(eval_df, links_df, spark=None, write_path=None):
    return _score_all(eval_df, links_df, _make_scorer(SPLIT_EVIDENCE, SPLIT_START, _logit(SPLIT_GLOBAL_PRIOR)))


component_scores_split = component_scores_split_fn(
    eval_nodes, ladder_links, spark=spark, write_path=f"{SPLIT_PATH}/component_scores")
_split_scored = component_scores_split.select("version", "vcomp", "nb_sum", "log2_size").join(
    split_labels.drop("tokens"), on=["version", "vcomp"])


def _split_calibration(target):
    path = f"{SPLIT_PATH}/fitted_calibration_{target}"
    if _path_exists(path):
        return PipelineModel.load(path)
    hom = F.col("n_afs_all") == 1
    label = hom if target == "homogeneous" else hom & (F.col("incomplete_all") == 0)
    ref = _split_scored.filter((F.col("half") == "fit") & (F.col("n_single_all") == REFERENCE_LABELLED)).withColumn(
        "label", label.cast("double"))
    model = Pipeline(stages=[
        VectorAssembler(inputCols=["nb_sum", "log2_size"], outputCol="cal_x"),
        LogisticRegression(featuresCol="cal_x", labelCol="label", regParam=LR_REG_PARAM, probabilityCol="cal_prob",
                           rawPredictionCol="cal_raw", predictionCol="cal_pred"),
    ]).fit(ref)
    model.write().overwrite().save(path)
    return model


split_calibration = {t: _split_calibration(t) for t in ("homogeneous", "exact")}
_CAL_COLS = ["cal_x", "cal_raw", "cal_prob", "cal_pred"]


@stage_dataframe(write_format="parquet")
def split_scores_fn(scored_df, spark=None, write_path=None):
    out = scored_df
    for t, col in (("homogeneous", "p_hom"), ("exact", "p_exact")):
        out = split_calibration[t].transform(out).withColumn(col, vector_to_array("cal_prob")[1]).drop(*_CAL_COLS)
    return out.select("version", "vcomp", "half", "size", "p_hom", "p_exact", "n_single_all", "n_afs_all", "incomplete_all")


@stage_dataframe(write_format="parquet")
def split_bins_fn(sc_df, spark=None, write_path=None):
    # Per (version, half, P(homogeneous) bin): components, nodes, summed P (expected counts on every component);
    # judged components (2 and 3+ labelled nodes): count, summed P, actual homogeneous / exact.
    score_bin = F.least(F.floor(F.col("p_hom") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).cast("int")
    n = F.col("n_single_all")
    hom = F.col("n_afs_all") == 1
    exact = hom & (F.col("incomplete_all") == 0)
    aggs = [F.count("*").alias("n_comps"), F.sum("size").alias("n_nodes"),
            F.sum("p_hom").alias("e_hom"), F.sum("p_exact").alias("e_exact")]
    for b, cond in (("2", n == 2), ("3plus", n >= 3)):
        aggs += [
            F.sum(cond.cast("long")).alias(f"n_j_{b}"),
            F.sum(F.when(cond, F.col("p_hom")).otherwise(0.0)).alias(f"e_hom_{b}"),
            F.sum(F.when(cond, F.col("p_exact")).otherwise(0.0)).alias(f"e_exact_{b}"),
            F.sum((cond & hom).cast("long")).alias(f"a_hom_{b}"),
            F.sum((cond & exact).cast("long")).alias(f"a_exact_{b}"),
        ]
    return sc_df.groupBy("version", "half", score_bin.alias("bin")).agg(*aggs)


split_scores = split_scores_fn(_split_scored, spark=spark, write_path=f"{SPLIT_PATH}/split_scores")
split_bins = split_bins_fn(split_scores, spark=spark, write_path=f"{SPLIT_PATH}/split_bins")

# COMMAND ----------

# MAGIC %md ## Results
# MAGIC
# MAGIC **Glossary**
# MAGIC
# MAGIC | column | meaning |
# MAGIC |---|---|
# MAGIC | **terms** | **homogeneous**: one Affinity person among the labelled nodes (stored as pure). **exact**: homogeneous and complete, no Affinity person in it has nodes in another component, singletons included (stored as healthy). **mixed**: 2+ Affinity persons (stored as over / over-merged). **fragmented**: spread over 2+ components (stored as split / incomplete). **unverifiable**: fewer than 2 labelled nodes |
# MAGIC | `p_exact` | the same score calibrated on exact instead of homogeneous (tune, REFERENCE_LABELLED labelled nodes) |
# MAGIC | `exp_homogeneous`, `exp_mixed`, `exp_exact` | expected on EVERY component: summed p_homogeneous, its complement, summed p_exact, as % of V5's multi-node components |
# MAGIC | `mean_p_*`, `actual_*` | expected vs actual: mean score vs actual share on judged components (2 / 2+ labelled nodes) |
# MAGIC | SPLIT tables (section 7) | eval half only unless marked; labels = all Affinity persons; rates and calibration from the fit half |
# MAGIC | `exp_homogeneous`, `exp_mixed`, `exp_exact` (SPLIT) | sum of P(homogeneous), of 1 - P(homogeneous), of P(exact) over every kept eval component (counts) |
# MAGIC | `value_c<c>` | exp_homogeneous - c x exp_mixed; with calibrated P the best V5 cut-off is c / (1 + c) (`theory_cut`) |
# MAGIC | `n_judged`, `judged_homogeneous_share` (SPLIT) | kept eval components with 2+ labelled nodes, and the % of them that are homogeneous (measured) |
# MAGIC | `pred_*`, `actual_*`, `auc_hom_*` (SPLIT) | judged components with 2 / 3+ / 2+ labelled nodes: mean P vs actual share, and AUC of P(homogeneous) |
# MAGIC | `comps_x_V2`, `exp_homogeneous_x_V2` | ratio of the row's components / expected homogeneous to V2's |
# MAGIC | `token` | `link <sources> <type pair>` or `node <source set>:<type>` |
# MAGIC | `prior` (size bucket) | A: share of judgeable components of that size that are homogeneous |
# MAGIC | token `rate` | A: share of judgeable components of that size containing the token that are homogeneous (`rate_source`: own cell, or lift fallback) |
# MAGIC | `evidence` | logit(rate) - logit(size prior); tokens without a rate add 0 |
# MAGIC | `p_raw` | 1 / (1 + e^-nb_sum), nb_sum = logit(size prior) + evidence of the n - 1 picked links and every node |
# MAGIC | `p_best`, `p_worst` | from logit(size prior) + the strongest single token / the weakest picked link |
# MAGIC | `p_homogeneous` (stored as `p_pure`) | calibrated P(homogeneous) from (nb_sum, log2 size) |
# MAGIC | `auc` | holdout AUC on components with REFERENCE_LABELLED labelled nodes (0.5 = chance); the second table scores the same components against exact instead of homogeneous |
# MAGIC | `homogeneous_2+`, `exact_3-4`, ... (AUC table) | holdout AUC of p_homogeneous on components with that many labelled nodes (2+ = all judged), against homogeneous or exact; `n_*` = components |
# MAGIC | `predicted`, `actual` | mean p_homogeneous vs actual share homogeneous, holdout, per 10% band |
# MAGIC | band rows | share of ALL multi-node components of the version whose p_homogeneous falls in the band (PURITY_BAND_WIDTH wide, 0 to 1) |
# MAGIC | `comps_pct` | kept multi-node components as % of V5's multi-node components |
# MAGIC | `nodes_pct` | nodes in the kept components as % of the sample's nodes (all are in V5's multi-node components) |
# MAGIC | `homogeneous_<tune/holdout>` | % of kept components with REFERENCE_LABELLED labelled nodes that hold one Affinity person |
# MAGIC | `exact_<tune/holdout>` | % of the same components that are homogeneous and complete (no Affinity person of theirs has nodes in another component, singletons included) |
# MAGIC | `judged` | components with 2+ labelled nodes, as % of V5's judged components (V5 = 100) |
# MAGIC | `homogeneous` (judged table) | components with 2+ labelled nodes holding one Affinity person, as % of V5's judged components |
# MAGIC | `mixed` | components with 2+ labelled nodes holding 2+ Affinity persons, as % of V5's judged components |
# MAGIC | `net` | homogeneous - mixed (% of V5's judged components) |
# MAGIC | `judged_rate` | judged components as % of the version's (or kept) own multi-node components |
# MAGIC | sweep `cleaner_than_V2`, `net_vs_V2` | top of V5 at that cut: mixed share no worse than V2's; net minus V2's net |
# MAGIC | `exact` (judged table) | homogeneous and complete (no Affinity person of theirs has nodes in another component), as % of V5's judged components |
# MAGIC | `mixed_share` | mixed / (homogeneous + mixed): share of judged components that are mixed |
# MAGIC | `exact_share` | exact / (homogeneous + mixed): share of judged components that are exact |
# MAGIC | `mixed_per_homogeneous` | change vs the previous version: mixed components added per homogeneous component added |
# MAGIC | population (people) | Affinity persons with 2+ labelled nodes, all of whose components in today's graph are in the sample; the same people for every version |
# MAGIC | `assembled` | % of the population with all labelled nodes in one multi-node component holding no other Affinity person |
# MAGIC | `mixed` | % of the population with a labelled node in a multi-node component that holds another Affinity person |
# MAGIC | `fragmented` | % of the population neither assembled nor mixed (spread over 2+ components or singletons); assembled + mixed + fragmented = 100 |
# MAGIC | `unlinked` | % of the population with every labelled node a singleton (part of fragmented) |
# MAGIC | `precision` | same-person pairs / all labelled-node pairs sharing a multi-node component |
# MAGIC | `recall` | same-person pairs sharing a multi-node component / all same-person labelled pairs in the sample (fixed) |
# MAGIC | `f1` | 2 x precision x recall / (precision + recall) |
# MAGIC | `keep_pct`, `p_homogeneous_min` | curve: top share of the version's own components kept, and the lowest p_homogeneous kept |
# MAGIC | `n_links`, `links_pct` | class scale: links of the class in V5 (pairs sharing a key), % of all V5 links |
# MAGIC | `n_comps`, `comps_pct` (class) | V5 multi-node components holding at least one link of the class, % of all (a component counts under each class it holds) |
# MAGIC | `n_picked`, `picked_pct` | links of the class the purity model picks in V5 (n - 1 per component), % of all picked |

# COMMAND ----------

pd.set_option("display.width", 250)

print("=== component prior per size bucket (A, tune, judgeable components) ===")
print(size_priors_pd[["size_bucket", "n", "prior"]].round(3).pipe(_label).to_string(index=False))
print()
for _kind in ("link", "node"):
    _r = rates_pd[rates_pd["token"].str.startswith(_kind + " ")]
    print(f"=== {_kind} rates from notebook A: P(homogeneous | token) per size bucket (tune) ===")
    print(_r.pivot(index="token", columns="size_bucket", values="rate").round(3).pipe(_label).to_string())
    print(f"(lift fallback used in {int((_r['rate_source'] == 'lift fallback').sum())} of {len(_r)} cells)")
    print()


def _hist(df, p_col, split, by, target="pure"):
    rows = _reference(df, split)
    if target == "healthy":
        rows = rows.withColumn("label", ((F.col("label") == 1) & (F.col(f"incomplete_{split}") == 0)).cast("double"))
    return (
        rows.groupBy(*by, F.least(F.floor(F.col(p_col) * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).alias("bin"))
        .agg(F.count("*").alias("n"), F.sum("label").alias("n_pos"), F.sum(p_col).alias("sum_p"))
        .toPandas()
    )


_rows = []
for _p in ("p_pure", "p_raw", "p_best", "p_worst"):
    _h = _hist(purity_scores, _p, "holdout", ["version"])
    _rows.append({"score": _p, "version": "all", "auc": _auc(_h.groupby("bin", as_index=False)[["n", "n_pos"]].sum())})
    for _v, _g in _h.groupby("version"):
        _rows.append({"score": _p, "version": _v, "auc": _auc(_g)})
_n_ref = _reference(purity_scores, "holdout").groupBy("version").count().toPandas().set_index("version")["count"]
_aucs = pd.DataFrame(_rows).pivot(index="version", columns="score", values="auc")
_aucs["n"] = [int(_n_ref.sum()) if v == "all" else int(_n_ref.get(v, 0)) for v in _aucs.index]
print(f"=== holdout AUC (holdout components with {REFERENCE_LABELLED} labelled nodes) ===")
print(_aucs[["n", "p_pure", "p_raw", "p_best", "p_worst"]].round(4).pipe(_label).to_string())
print()
_rows = []
for _p in ("p_pure", "p_raw", "p_best", "p_worst"):
    _h = _hist(purity_health, _p, "holdout", ["version"], target="healthy")
    _rows.append({"score": _p, "version": "all", "auc": _auc(_h.groupby("bin", as_index=False)[["n", "n_pos"]].sum())})
    for _v, _g in _h.groupby("version"):
        _rows.append({"score": _p, "version": _v, "auc": _auc(_g)})
_aucs_h = pd.DataFrame(_rows).pivot(index="version", columns="score", values="auc")
_aucs_h["n"] = _aucs["n"]
print("=== holdout AUC for EXACT (homogeneous and complete; same components) ===")
print(_aucs_h[["n", "p_pure", "p_raw", "p_best", "p_worst"]].round(4).pipe(_label).to_string())
print()


def _judged_hist(df, split, lo, hi, target):
    # Holdout components with lo..hi labelled nodes (hi None = no bound); label = pure or healthy.
    n = F.col(f"n_single_{split}")
    pure = F.col(f"n_afs_{split}") == 1
    label = pure if target == "pure" else pure & (F.col(f"incomplete_{split}") == 0)
    return (
        df.filter((n >= lo) if hi is None else n.between(lo, hi))
        .groupBy("version", F.least(F.floor(F.col("p_pure") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).alias("bin"))
        .agg(F.count("*").alias("n"), F.sum(label.cast("long")).alias("n_pos"))
        .toPandas()
    )


# AUC of p_pure on the components the judged table counts: 2+ labelled nodes, and by labelled-node bucket.
_cols = {}
for _b, _lo, _hi in [("2+", 2, None)] + [(_LB_NAME[b], lo, hi) for b, lo, hi in LABELLED_BUCKETS]:
    for _t in ("pure", "healthy"):
        _h = _judged_hist(purity_health, "holdout", _lo, _hi, _t)
        _all = _h.groupby("bin", as_index=False)[["n", "n_pos"]].sum()
        if _t == "pure":
            _cols[f"n_{_b}"] = {**_h.groupby("version")["n"].sum().to_dict(), "all": _all["n"].sum()}
        _cols[f"{_t}_{_b}"] = {**{v: _auc(g) for v, g in _h.groupby("version")}, "all": _auc(_all)}
_aucs_j = pd.DataFrame(_cols).reindex(VERSIONS + ["all"])
_aucs_j.index.name = "version"
print("=== holdout AUC of p_homogeneous on components with 2+ labelled nodes (and by labelled nodes 2 / 3-4 / 5+): homogeneous, exact ===")
print(_aucs_j.round(4).pipe(_label).to_string())
print()
_h = _hist(purity_scores, "p_pure", "holdout", [])
_cal = _h.assign(band=_h["bin"] * 10 // N_SCORE_BINS).groupby("band")[["n", "n_pos", "sum_p"]].sum()
_cal["predicted"] = (_cal["sum_p"] / _cal["n"]).round(3)
_cal["actual"] = (_cal["n_pos"] / _cal["n"]).round(3)
print("=== holdout calibration of p_homogeneous, by 10% band ===")
print(_cal[["n", "predicted", "actual"]].pipe(_label).to_string())
print()

_n_bands = int(round(1 / PURITY_BAND_WIDTH))
_band_i = F.least(F.floor(F.col("p_pure") / PURITY_BAND_WIDTH), F.lit(_n_bands - 1)).cast("int")
_pd = purity_scores.groupBy("version", _band_i.alias("band_i")).agg(F.count("*").alias("n")).toPandas()
_pd["pct"] = 100 * _pd["n"] / _pd.groupby("version")["n"].transform("sum")
_labels = [f"{i * PURITY_BAND_WIDTH:.2f}-{(i + 1) * PURITY_BAND_WIDTH:.2f}" for i in range(_n_bands)]
_dist = _pd.pivot(index="band_i", columns="version", values="pct").reindex(range(_n_bands)).fillna(0).round(1)
_dist.index = pd.Index(_labels, name="p_pure band")
_mean = (
    purity_scores.groupBy("version").agg(
        F.count("*").alias("n_multi_node"), F.avg("p_pure").alias("mean_p_pure"),
        F.avg("p_best").alias("mean_p_best"), F.avg("p_worst").alias("mean_p_worst"),
    ).toPandas().set_index("version").sort_index()
)
print("=== predicted P(homogeneous) of ALL multi-node components: % per p_homogeneous band, by version ===")
print(_dist.pipe(_label).to_string())
print(_label(_mean.round(3)).T.to_string())
print()

_cb = coverage_bins.toPandas()
_cnt = ["n_comps", "n_nodes"] + [f"n_{k}_{s}" for s in SPLITS for k in ("ref", "pure", "healthy")]
_tot_comps = int(_cb.loc[_cb["version"] == 5, "n_comps"].sum())
_tot_nodes = int(_cb.loc[_cb["version"] == 5, "n_nodes"].sum())


def _coverage(c):
    """c: counts per row (n_comps, n_nodes, n_ref_*, n_pure_*) -> coverage vs V5 and % pure per split."""
    out = pd.DataFrame(index=c.index)
    out["comps_pct"] = 100 * c["n_comps"] / _tot_comps
    out["nodes_pct"] = 100 * c["n_nodes"] / _tot_nodes
    for s in SPLITS:
        for k in ("pure", "healthy"):
            out[f"{k}_{s}"] = 100 * c[f"n_{k}_{s}"] / c[f"n_ref_{s}"].where(c[f"n_ref_{s}"] > 0)
    out["n_ref_holdout"] = c["n_ref_holdout"]
    return out


def _round1(df):
    return df.round({c: 1 for c in df.columns if c != "p_pure_min"})


_points = _coverage(_cb.groupby("version")[_cnt].sum())
print(f"=== whole versions: coverage vs V5 ({_tot_comps:,} multi-node components, {_tot_nodes:,} nodes) and % homogeneous ===")
print(_round1(_points).pipe(_label).to_string())
print()

_curves = {}
for _v in CURVE_VERSIONS:
    _g = _cb[_cb["version"] == _v].sort_values("bin", ascending=False).reset_index(drop=True)
    _cum = _g[_cnt].cumsum()
    _c = _coverage(_cum)
    _c.insert(0, "keep_pct", 100 * _cum["n_comps"] / _g["n_comps"].sum())
    _c.insert(1, "p_pure_min", _g["bin"] / N_SCORE_BINS)
    _curves[_v] = _c
    _steps = pd.DataFrame([_c[_c["keep_pct"] >= k].iloc[0] for k in range(CURVE_STEP_PCT, 101, CURVE_STEP_PCT)])
    print(f"=== V{_v} ranked by p_homogeneous: keep the top components (cut-offs every {CURVE_STEP_PCT}% of V{_v}'s components) ===")
    print(_round1(_steps).pipe(_label).to_string(index=False))
    print()

if 5 in _curves:
    _rows = []
    for _v in [v for v in VERSIONS if v < 5]:
        for _m in ("nodes_pct", "comps_pct"):
            _at = _curves[5][_curves[5][_m] >= _points.loc[_v, _m]].iloc[0]
            _rows.append({
                "version": f"V{_v}", "matched_on": _m, "coverage_Vk": _points.loc[_v, _m], "coverage_V5_top": _at[_m],
                **{f"{k}_{s}_{w}": (_points.loc[_v] if w == "Vk" else _at)[f"{k}_{s}"]
                   for k in ("pure", "healthy") for s in ("holdout", "tune") for w in ("Vk", "V5_top")},
            })
    _match = pd.DataFrame(_rows)
    print("=== V_k vs the top of V5 (by p_homogeneous) at the same coverage ===")
    print(_match.round(1).pipe(_label).to_string(index=False))
    print()

_cs = class_scale.toPandas()
_cs["links_pct"] = 100 * _cs["n_links"] / _cs["n_links"].sum()
_cs["comps_pct"] = 100 * _cs["n_comps"] / _tot_comps
_cs["picked_pct"] = 100 * _cs["n_picked"] / _cs["n_picked"].sum()
_cs = _cs.sort_values("n_links", ascending=False)[
    ["cls", "level", "n_links", "links_pct", "n_comps", "comps_pct", "n_picked", "picked_pct"]
]
print(f"=== link classes in V5: {int(_cs['n_links'].sum()):,} links, {int(_cs['n_picked'].sum()):,} picked, {_tot_comps:,} components ===")
print(_cs.round(2).pipe(_label).to_string(index=False))
print()

# Trade-off on fixed denominators (section 6). Rows run from the top score bin down; the last row
# (cut 0) is the whole version.
_grid = pd.Index(range(N_SCORE_BINS - 1, -1, -1), name="bin")
_po = person_outcomes.filter(F.col("n_labelled") >= 2)
_pop = _po.groupBy("split", "version", "inside").count().toPandas()
_hists = {
    c: _po.filter(F.col("inside")).groupBy("version", "split", F.col(c).alias("bin")).count().toPandas()
    for c in ("a_bin", "m_bin", "l_bin")
}
_rec_den = (
    person_outcomes.groupBy("version", "split")
    .agg(F.sum((F.col("n_labelled") * (F.col("n_labelled") - 1) / 2).cast("long")).alias("d"))
    .toPandas()
)
_pb = pair_bins.toPandas()
_REC_DEN = {(v, s): d for v, s, d in _rec_den[["version", "split", "d"]].itertuples(index=False)}
_N_POP = {(v, s): n for v, s, n in _pop.loc[_pop["inside"], ["version", "split", "count"]].itertuples(index=False)}
_MEASURES = ["assembled", "merged", "split", "unlinked", "precision", "recall", "f1"]


def _desc_cum(df, v, s, val):
    d = df[(df["version"] == v) & ((df["split"] == s) if s is not None else True)]
    return d.groupby("bin")[val].sum().reindex(_grid, fill_value=0).cumsum()


def _tradeoff(v, s):
    t = pd.DataFrame(index=_grid)
    comps = _desc_cum(_cb, v, None, "n_comps")
    t["keep_pct"] = 100 * comps / comps.iloc[-1]
    t["p_pure_min"] = t.index / N_SCORE_BINS
    t["comps_pct"] = 100 * comps / _tot_comps
    t["nodes_pct"] = 100 * _desc_cum(_cb, v, None, "n_nodes") / _tot_nodes
    n_pop = _N_POP[(v, s)]
    for k, c in (("assembled", "a_bin"), ("merged", "m_bin"), ("linked", "l_bin")):
        t[k] = 100 * _desc_cum(_hists[c], v, s, "count") / n_pop
    t["split"] = 100 - t["assembled"] - t["merged"]
    t["unlinked"] = 100 - t["linked"]
    same, pairs = _desc_cum(_pb, v, s, "n_same_pairs"), _desc_cum(_pb, v, s, "n_pairs")
    t["precision"] = 100 * same / pairs.where(pairs > 0)
    t["recall"] = 100 * same / _REC_DEN[(v, s)]
    t["f1"] = 2 * t["precision"] * t["recall"] / (t["precision"] + t["recall"])
    return t.drop(columns="linked").reset_index(drop=True)


_trade = {(v, s): _tradeoff(v, s) for v in VERSIONS for s in SPLITS}

_pop_t = _pop[_pop["version"] == 5].pivot(index="split", columns="inside", values="count").fillna(0).astype(int)
_pop_t.index.name = "labels"
_pop_t.columns = ["excluded (a component outside the sample)" if not c else "population" for c in _pop_t.columns]
print("=== people: Affinity persons with 2+ labelled nodes in the sample ===")
print(_pop_t.pipe(_label).to_string())
_den = _rec_den.pivot(index="version", columns="split", values="d").rename_axis(columns="labels")
if (_den.nunique() > 1).any():
    print("WARNING: same-person pair totals differ across versions (they should not):")
    print(_den.pipe(_label).to_string())
print()

_whole = pd.DataFrame(
    [{"version": v, "labels": s, **_trade[(v, s)].iloc[-1][["comps_pct", "nodes_pct"] + _MEASURES].to_dict()}
     for s in SPLITS for v in VERSIONS]
)
print("=== whole versions: scale and people / pairwise quality, same denominators for V1..V5 (%) ===")
print(_whole.round(1).pipe(_label).to_string(index=False))
print()

for _v in CURVE_VERSIONS:
    for _s in SPLITS:
        _t = _trade[(_v, _s)]
        _steps = pd.DataFrame([_t[_t["keep_pct"] >= k].iloc[0] for k in range(CURVE_STEP_PCT, 101, CURVE_STEP_PCT)])
        print(f"=== [{_s}] V{_v} ranked by p_homogeneous, rest dissolved into singletons: people and pairs (%) ===")
        print(_round1(_steps[["keep_pct", "p_pure_min", "comps_pct", "nodes_pct"] + _MEASURES]).pipe(_label).to_string(index=False))
        print()

if 5 in CURVE_VERSIONS:
    _rows = []
    for _s in SPLITS:
        for _v in [v for v in VERSIONS if v < 5]:
            _vk = _trade[(_v, _s)].iloc[-1]
            _top = _trade[(5, _s)]
            _at = _top[_top["nodes_pct"] >= _vk["nodes_pct"]].iloc[0]
            _row = {"labels": _s, "version": f"V{_v}", "nodes_pct_Vk": _vk["nodes_pct"], "nodes_pct_V5_top": _at["nodes_pct"]}
            for _m in ("assembled", "merged", "split", "precision", "recall"):
                _row[f"{_m}_Vk"], _row[f"{_m}_V5_top"] = _vk[_m], _at[_m]
            _rows.append(_row)
    _match_people = pd.DataFrame(_rows)
    print("=== V_k vs the top of V5 (by p_homogeneous) at the same node coverage: people and pairs (%) ===")
    print(_match_people.round(1).pipe(_label).to_string(index=False))

# Components judged by Affinity. Scale (comps_pct, nodes_pct) is % of V5's multi-node components / nodes;
# judged, homogeneous, mixed, exact and net are % of V5's judged components (V5 judged = 100).
_jb = judged_bins.toPandas()
_LB = [b for b, _, _ in LABELLED_BUCKETS]


def _v5_judged(s, buckets):
    v5 = _jb[_jb["version"] == 5]
    return sum(v5[f"n_{k}_{s}_{b}"].sum() for k in ("pure", "over") for b in buckets)


def _comp_curve(v, s, buckets=_LB):
    t = pd.DataFrame(index=_grid)
    comps = _desc_cum(_cb, v, None, "n_comps")
    t["keep_pct"] = 100 * comps / comps.iloc[-1]
    t["p_pure_min"] = t.index / N_SCORE_BINS
    t["comps_pct"] = 100 * comps / _tot_comps
    t["nodes_pct"] = 100 * _desc_cum(_cb, v, None, "n_nodes") / _tot_nodes
    for k in ("pure", "over", "healthy"):
        t[f"n_{k}"] = sum(_desc_cum(_jb, v, None, f"n_{k}_{s}_{b}") for b in buckets)
    base = _v5_judged(s, buckets)
    judged = t["n_pure"] + t["n_over"]
    t["judged"] = 100 * judged / base
    t["pure"] = 100 * t["n_pure"] / base
    t["over_merged"] = 100 * t["n_over"] / base
    t["healthy"] = 100 * t["n_healthy"] / base
    t["net"] = t["pure"] - t["over_merged"]
    t["over_share"] = 100 * t["n_over"] / judged.where(judged > 0)
    t["healthy_share"] = 100 * t["n_healthy"] / judged.where(judged > 0)
    t["judged_rate"] = 100 * judged / comps.where(comps > 0)
    return t.reset_index(drop=True)


_COMP_COLS = ["comps_pct", "nodes_pct", "judged", "pure", "over_merged", "healthy", "net", "over_share",
              "healthy_share", "judged_rate"]
_COMP_UNITS = "comps / nodes: % of V5's; judged / homogeneous / mixed / exact / net: % of V5's judged components"
_ccurve = {(v, s): _comp_curve(v, s) for v in VERSIONS for s in SPLITS}

_rows = []
for _s in SPLITS:
    _prev = None
    for _v in VERSIONS:
        _w = _ccurve[(_v, _s)].iloc[-1]
        _row = {"labels": _s, "version": f"V{_v}", **_w[_COMP_COLS].to_dict(), "n_pure": _w["n_pure"], "n_over": _w["n_over"]}
        if _prev is not None:
            _dp, _do = _w["n_pure"] - _prev["n_pure"], _w["n_over"] - _prev["n_over"]
            _row["over_per_pure"] = _do / _dp if _dp > 0 else float("nan")
        _rows.append(_row)
        _prev = _w
_comp_whole = pd.DataFrame(_rows)
print(f"=== COMPONENTS: whole versions ({_COMP_UNITS}; V5: {_tot_comps:,} components, {int(_v5_judged('tune', _LB)):,} judged tune) ===")
print(_comp_whole.round({c: 2 for c in _COMP_COLS + ["over_per_pure"]}).astype({"n_pure": int, "n_over": int}).pipe(_label).to_string(index=False))
print()

_rows = []
for _s in SPLITS:
    for _v in VERSIONS:
        _row = {"labels": _s, "version": f"V{_v}"}
        for _b in _LB:
            _t = _comp_curve(_v, _s, [_b])
            _w = _t.iloc[-1]
            _row[f"pure_{_LB_NAME[_b]}"], _row[f"over_{_LB_NAME[_b]}"] = _w["pure"], _w["over_merged"]
            _row[f"over_share_{_LB_NAME[_b]}"] = _w["over_share"]
        _rows.append(_row)
_comp_bucket = pd.DataFrame(_rows)
print("=== COMPONENTS by labelled nodes (2 / 3-4 / 5+): homogeneous and mixed as % of V5's judged components in that bucket, mixed_share % ===")
print(_comp_bucket.round(2).pipe(_label).to_string(index=False))
print()

for _v in CURVE_VERSIONS:
    for _s in SPLITS:
        _t = _ccurve[(_v, _s)]
        _steps = pd.DataFrame([_t[_t["keep_pct"] >= k].iloc[0] for k in range(CURVE_STEP_PCT, 101, CURVE_STEP_PCT)])
        print(f"=== COMPONENTS [{_s}] V{_v} ranked by p_homogeneous, rest dissolved ({_COMP_UNITS}) ===")
        print(_steps[["keep_pct", "p_pure_min"] + _COMP_COLS].round(2).pipe(_label).to_string(index=False))
        print()

if 5 in CURVE_VERSIONS:
    _rows = []
    for _s in SPLITS:
        _top = _ccurve[(5, _s)]
        for _v in [v for v in VERSIONS if v < 5]:
            _vk = _ccurve[(_v, _s)].iloc[-1]
            for _on in ("comps_pct", "nodes_pct"):
                _hit = _top[_top[_on] >= _vk[_on]]
                _at = _hit.iloc[0] if len(_hit) else _top.iloc[-1]  # V_k can exceed V5 in components (splits)
                _row = {"labels": _s, "version": f"V{_v}", "matched_on": _on, "Vk": _vk[_on], "V5_top": _at[_on]}
                for _m in ("pure", "over_merged", "healthy", "over_share"):
                    _row[f"{_m}_Vk"], _row[f"{_m}_V5_top"] = _vk[_m], _at[_m]
                _rows.append(_row)
    _comp_match = pd.DataFrame(_rows)
    print(f"=== COMPONENTS: V_k vs the top of V5 (by p_homogeneous) at the same coverage ({_COMP_UNITS}) ===")
    print(_comp_match.round(2).pipe(_label).to_string(index=False))
    print()

    # Same quality, more scale? The largest top of V5 whose share of judged components that are over-merged
    # (or healthy) is at least as good as V_k's.
    _rows = []
    for _s in SPLITS:
        _top = _ccurve[(5, _s)]
        for _v in [v for v in VERSIONS if v < 5]:
            _vk = _ccurve[(_v, _s)].iloc[-1]
            for _q, _ok in (("over_share", _top["over_share"] <= _vk["over_share"]),
                            ("healthy_share", _top["healthy_share"] >= _vk["healthy_share"])):
                _hit = _top[_ok.fillna(False)]
                _at = _hit.loc[_hit["comps_pct"].idxmax()] if len(_hit) else None
                _row = {"labels": _s, "version": f"V{_v}", "quality": {"over_share": "mixed_share", "healthy_share": "exact_share"}[_q], "quality_Vk": _vk[_q],
                        "quality_V5_top": _at[_q] if _at is not None else float("nan")}
                for _m in ("comps_pct", "nodes_pct", "pure", "healthy"):
                    _row[f"{_m}_Vk"], _row[f"{_m}_V5_top"] = _vk[_m], (_at[_m] if _at is not None else float("nan"))
                _rows.append(_row)
    _comp_scale = pd.DataFrame(_rows)
    print(f"=== COMPONENTS: largest top of V5 at least as clean as V_k (mixed_share <= / exact_share >=) ({_COMP_UNITS}) ===")
    print(_comp_scale.round(2).pipe(_label).to_string(index=False))
    print()

    # Score cut-off sweep, V5 vs V2: keep V5's components with p_pure >= cut (rest dissolved), one row per
    # SWEEP_STEP where the kept set changes; then the crossings: last cut as clean as V2, and the cut with max net.
    _rows, _summ = [], []
    for _s in SPLITS:
        _top, _v2 = _ccurve[(5, _s)], _ccurve[(2, _s)].iloc[-1]
        _prev_c = None
        for _c in np.round(np.arange(1, -1e-9, -SWEEP_STEP), 6):
            _b = min(int(round(_c * N_SCORE_BINS)), N_SCORE_BINS - 1)
            _w = _top.iloc[N_SCORE_BINS - 1 - _b]
            if _w["comps_pct"] == 0 or _w["comps_pct"] == _prev_c:
                continue
            _prev_c = _w["comps_pct"]
            _rows.append({"labels": _s, "p_pure_min": _b / N_SCORE_BINS, **_w[_COMP_COLS].to_dict(),
                          "cleaner_than_V2": bool(_w["over_share"] <= _v2["over_share"]),
                          "net_vs_V2": _w["net"] - _v2["net"]})
        _clean = _top[_top["over_share"] <= _v2["over_share"]]
        _picks = [("V2 (whole)", _v2),
                  ("V5 top: last cut as clean as V2", _clean.loc[_clean["comps_pct"].idxmax()] if len(_clean) else None),
                  ("V5 top: max net", _top.loc[_top.loc[_top["comps_pct"] > 0, "net"].idxmax()]),
                  ("V5 (whole)", _top.iloc[-1])]
        for _name, _w in _picks:
            _summ.append({"labels": _s, "row": _name,
                          **({"p_pure_min": _w["p_pure_min"], **_w[_COMP_COLS].to_dict()} if _w is not None else {})})
    _sweep = pd.DataFrame(_rows)
    _sweep_summary = pd.DataFrame(_summ)
    for _s in SPLITS:
        print(f"=== COMPONENTS [{_s}] V5 score cut-off sweep vs V2 ({_COMP_UNITS}) ===")
        print(_sweep[_sweep["labels"] == _s].drop(columns="labels").round(2).pipe(_label).to_string(index=False))
        print()
    print(f"=== COMPONENTS: V5 vs V2 crossings ({_COMP_UNITS}) ===")
    print(_sweep_summary.round(3).pipe(_label).to_string(index=False))
    print()

# Expected on EVERY component (summed P(homogeneous) / P(exact)), % of V5's multi-node components.
_eb = expected_bins.toPandas()


def _exp_curve(v):
    t = pd.DataFrame(index=_grid)
    comps = _desc_cum(_eb, v, None, "n_comps")
    t["keep_pct"] = 100 * comps / comps.iloc[-1]
    t["p_pure_min"] = t.index / N_SCORE_BINS
    t["comps_pct"] = 100 * comps / _tot_comps
    t["nodes_pct"] = 100 * _desc_cum(_cb, v, None, "n_nodes") / _tot_nodes
    e_hom, e_exact = _desc_cum(_eb, v, None, "e_hom"), _desc_cum(_eb, v, None, "e_exact")
    t["exp_pure"] = 100 * e_hom / _tot_comps
    t["exp_over_merged"] = t["comps_pct"] - t["exp_pure"]
    t["exp_healthy"] = 100 * e_exact / _tot_comps
    t["mean_p_pure"] = e_hom / comps.where(comps > 0)
    t["mean_p_exact"] = e_exact / comps.where(comps > 0)
    return t.reset_index(drop=True)


_EXP_COLS = ["comps_pct", "nodes_pct", "exp_pure", "exp_over_merged", "exp_healthy", "mean_p_pure", "mean_p_exact"]
_ecurve = {v: _exp_curve(v) for v in VERSIONS}
_rows = [{"version": f"V{v}", **_ecurve[v].iloc[-1][_EXP_COLS].to_dict()} for v in VERSIONS]
if 5 in CURVE_VERSIONS and 2 in VERSIONS:
    _top = _ecurve[5]
    _v2 = _ecurve[2].iloc[-1]
    _cut_q = _comp_scale[(_comp_scale["labels"] == "tune") & (_comp_scale["version"] == "V2")
                         & (_comp_scale["quality"] == "mixed_share")]["comps_pct_V5_top"].iloc[0]
    for _name, _on, _x in (("V5 top, V2's components", "comps_pct", _v2["comps_pct"]),
                           ("V5 top, V2's mixed share (tune)", "comps_pct", _cut_q)):
        _hit = _top[_top[_on] >= _x - 1e-9]
        _rows.append({"version": _name, **(_hit.iloc[0] if len(_hit) else _top.iloc[-1])[_EXP_COLS].to_dict()})
_exp_whole = pd.DataFrame(_rows)
print(f"=== EXPECTED on every component (summed scores), % of V5's {_tot_comps:,} multi-node components ===")
print(_exp_whole.round({c: 2 for c in _EXP_COLS[:5]} | {c: 3 for c in _EXP_COLS[5:]}).pipe(_label).to_string(index=False))
print()
for _v in CURVE_VERSIONS:
    _t = _ecurve[_v]
    _steps = pd.DataFrame([_t[_t["keep_pct"] >= k].iloc[0] for k in range(CURVE_STEP_PCT, 101, CURVE_STEP_PCT)])
    print(f"=== EXPECTED: V{_v} ranked by p_homogeneous, rest dissolved, % of V5's components ===")
    print(_steps[["keep_pct", "p_pure_min"] + _EXP_COLS].round(3).pipe(_label).to_string(index=False))
    print()

# Do the expected counts track reality? Judged components: mean score vs actual share.
_rows = []
for _s in SPLITS:
    for _v in VERSIONS:
        _g = _eb[_eb["version"] == _v]
        for _b, _bn in (("2", "2"), ("2plus", "2+")):
            _n = _g[f"n_j_{_s}_{_b}"].sum()
            _rows.append({
                "labels": _s, "version": f"V{_v}", "labelled": _bn, "n": _n,
                "mean_p_pure": _g[f"e_hom_{_s}_{_b}"].sum() / _n if _n else float("nan"),
                "actual_pure": _g[f"a_hom_{_s}_{_b}"].sum() / _n if _n else float("nan"),
                "mean_p_exact": _g[f"e_exact_{_s}_{_b}"].sum() / _n if _n else float("nan"),
                "actual_healthy": _g[f"a_exact_{_s}_{_b}"].sum() / _n if _n else float("nan"),
            })
_exp_check = pd.DataFrame(_rows)
print("=== EXPECTED vs ACTUAL on judged components (share of components; calibrated on tune, 2 labelled nodes) ===")
print(_exp_check.round(3).pipe(_label).to_string(index=False))
print()

_h = (purity_exact.filter(F.col("n_single_holdout") >= 2)
      .groupBy("version", F.least(F.floor(F.col("p_exact") * N_SCORE_BINS), F.lit(N_SCORE_BINS - 1)).alias("bin"))
      .agg(F.count("*").alias("n"), F.sum(((F.col("n_afs_holdout") == 1) & (F.col("incomplete_holdout") == 0))
                                         .cast("long")).alias("n_pos"))
      .toPandas())
_auc_exact = pd.Series({**{v: _auc(g) for v, g in _h.groupby("version")},
                        "all": _auc(_h.groupby("bin", as_index=False)[["n", "n_pos"]].sum())}, name="auc_p_exact")
print("=== holdout AUC of p_exact for exact, components with 2+ labelled nodes ===")
print(_auc_exact.round(4).to_frame().T.pipe(_label).to_string())

# Section 7: component-level fit / eval split. Everything below is on the EVAL half unless marked.
_sb = split_bins.toPandas()
for _b in ("n_j", "e_hom", "e_exact", "a_hom", "a_exact"):
    _sb[f"{_b}_2plus"] = _sb[f"{_b}_2"] + _sb[f"{_b}_3plus"]
_SB = ("2", "3plus", "2plus")
_SB_NAME = {"2": "2", "3plus": "3+", "2plus": "2+"}


def _sb_cum(v, half, col):
    d = _sb[(_sb["version"] == v) & (_sb["half"] == half)]
    return d.groupby("bin")[col].sum().reindex(_grid, fill_value=0).cumsum()


_ev5 = _sb[(_sb["version"] == 5) & (_sb["half"] == "eval")]
_EV_COMPS, _EV_NODES = int(_ev5["n_comps"].sum()), int(_ev5["n_nodes"].sum())


def _split_curve(v, half="eval"):
    t = pd.DataFrame(index=_grid)
    comps = _sb_cum(v, half, "n_comps")
    t["p_homogeneous_min"] = t.index / N_SCORE_BINS
    t["n_comps"] = comps
    t["comps_pct"] = 100 * comps / _EV_COMPS
    t["n_nodes"] = _sb_cum(v, half, "n_nodes")
    t["nodes_pct"] = 100 * t["n_nodes"] / _EV_NODES
    t["exp_homogeneous"] = _sb_cum(v, half, "e_hom")
    t["exp_mixed"] = comps - t["exp_homogeneous"]
    t["exp_exact"] = _sb_cum(v, half, "e_exact")
    t["mean_p_homogeneous"] = t["exp_homogeneous"] / comps.where(comps > 0)
    for c in VALUE_COSTS:
        t[f"value_c{c}"] = t["exp_homogeneous"] - c * t["exp_mixed"]
    nj, ah = _sb_cum(v, half, "n_j_2plus"), _sb_cum(v, half, "a_hom_2plus")
    t["n_judged"] = nj
    t["judged_homogeneous_share"] = 100 * ah / nj.where(nj > 0)
    return t.reset_index(drop=True)


_scurve = {v: _split_curve(v) for v in VERSIONS}
_S_COLS = ["n_comps", "comps_pct", "n_nodes", "nodes_pct", "exp_homogeneous", "exp_mixed", "exp_exact",
           "mean_p_homogeneous"] + [f"value_c{c}" for c in VALUE_COSTS] + ["n_judged", "judged_homogeneous_share"]
_S_ROUND = {"comps_pct": 2, "nodes_pct": 2, "mean_p_homogeneous": 4, "judged_homogeneous_share": 1, "p_homogeneous_min": 3}
_s_show = lambda df: df.round(_S_ROUND).round({c: 0 for c in df.columns if c.startswith(("n_", "exp_", "value_")) and not c.endswith("_x_V2")})

_sizes = _sb.groupby(["version", "half"])[["n_comps", "n_j_2plus"]].sum().unstack("half")
_sizes.columns = [f"{a}_{b}" for a, b in _sizes.columns]
print(f"=== SPLIT: components per half (salt {SPLIT_SALT!r}; labels = all Affinity persons; judged = 2+ labelled nodes) ===")
print(_sizes.rename(columns=lambda c: c.replace("n_j_2plus", "n_judged")).to_string())
# Both the sample and the halves keep whole V5 components, so component counts scale linearly to the full graph.
FULL_X = _sizes.loc[5, ["n_comps_eval", "n_comps_fit"]].sum() / _sizes.loc[5, "n_comps_eval"] * 100 / SAMPLE_PCT
print(f"full-graph scale: eval-half components x {FULL_X:.3f} (both halves, then / {SAMPLE_PCT}% sample)")
print(f"(fit-half rates: {len(split_rates_pd)} token x size cells, lift fallback in "
      f"{int((split_rates_pd['rate_source'] == 'lift fallback').sum())}; fit prior over all sizes {SPLIT_GLOBAL_PRIOR:.4f})")
print()

_rows = []
for _half in ("eval", "fit"):
    for _v in VERSIONS + ["all"]:
        _d = _sb[(_sb["half"] == _half) & ((_sb["version"] == _v) if _v != "all" else True)]
        _row = {"half": _half, "version": _v}
        for _b in _SB:
            _n = _d[f"n_j_{_b}"].sum()
            _row[f"n_{_SB_NAME[_b]}"] = int(_n)
            _row[f"pred_hom_{_SB_NAME[_b]}"] = _d[f"e_hom_{_b}"].sum() / _n if _n else np.nan
            _row[f"actual_hom_{_SB_NAME[_b]}"] = _d[f"a_hom_{_b}"].sum() / _n if _n else np.nan
            _row[f"pred_exact_{_SB_NAME[_b]}"] = _d[f"e_exact_{_b}"].sum() / _n if _n else np.nan
            _row[f"actual_exact_{_SB_NAME[_b]}"] = _d[f"a_exact_{_b}"].sum() / _n if _n else np.nan
            _g = _d.groupby("bin", as_index=False)[[f"n_j_{_b}", f"a_hom_{_b}"]].sum().rename(
                columns={f"n_j_{_b}": "n", f"a_hom_{_b}": "n_pos"})
            _row[f"auc_hom_{_SB_NAME[_b]}"] = _auc(_g)
        _rows.append(_row)
_split_cal = pd.DataFrame(_rows)
print("=== SPLIT: calibration on judged components, predicted (mean P) vs actual share, and AUC of P(homogeneous) ===")
print(_split_cal.round(4).to_string(index=False))
print()

_band = (_sb["bin"] * 20 // N_SCORE_BINS) / 20
_rows = []
for _b in ("2", "3plus"):
    _d = _sb[_sb["half"] == "eval"].assign(band=_band).groupby("band")[[f"n_j_{_b}", f"e_hom_{_b}", f"a_hom_{_b}"]].sum()
    _d = _d[_d[f"n_j_{_b}"] > 0]
    for _bd, _r in _d.iterrows():
        _rows.append({"labelled": _SB_NAME[_b], "p_band": f"{_bd:.2f}-{_bd + 0.05:.2f}", "n": int(_r[f"n_j_{_b}"]),
                      "predicted": _r[f"e_hom_{_b}"] / _r[f"n_j_{_b}"], "actual": _r[f"a_hom_{_b}"] / _r[f"n_j_{_b}"]})
_split_bands = pd.DataFrame(_rows)
print("=== SPLIT: eval calibration of P(homogeneous) by 0.05 band (all versions) ===")
print(_split_bands.round(3).to_string(index=False))
print()

_split_whole = pd.DataFrame([{"version": f"V{v}", **_scurve[v].iloc[-1][_S_COLS].to_dict()} for v in VERSIONS])
print(f"=== SPLIT: whole versions, EXPECTED on every eval component (V5 eval: {_EV_COMPS:,} components, {_EV_NODES:,} nodes) ===")
print(_s_show(_split_whole).to_string(index=False))
print()

_top5 = _scurve[5]
_rows, _prev = [], None
for _c in np.round(np.arange(1, -1e-9, -SWEEP_STEP), 6):
    _w = _top5.iloc[N_SCORE_BINS - 1 - min(int(round(_c * N_SCORE_BINS)), N_SCORE_BINS - 1)]
    if _w["n_comps"] == 0 or _w["n_comps"] == _prev:
        continue
    _prev = _w["n_comps"]
    _rows.append({"p_homogeneous_min": _w["p_homogeneous_min"], **_w[_S_COLS].to_dict()})
_split_sweep = pd.DataFrame(_rows)
print("=== SPLIT: V5 ranked by P(homogeneous), keep P >= cut-off (rest dissolved), eval half ===")
print(_s_show(_split_sweep).to_string(index=False))
print()

_v2 = _scurve[2].iloc[-1]
_ne = _top5[_top5["n_comps"] > 0]
_ok_mean = _ne[_ne["mean_p_homogeneous"] >= _v2["mean_p_homogeneous"]]
_ok_mixed = _ne[_ne["exp_mixed"] <= _v2["exp_mixed"]]
_picks = [("V2 (whole)", _v2, None),
          ("V5 top: same mean P as V2", _ok_mean.iloc[-1] if len(_ok_mean) else None, None),
          ("V5 top: same expected mixed as V2", _ok_mixed.iloc[-1] if len(_ok_mixed) else None, None)]
_picks += [(f"V5 top: max value, c={c}", _ne.loc[_ne[f"value_c{c}"].idxmax()], c / (1 + c)) for c in VALUE_COSTS]
_picks += [("V5 (whole)", _top5.iloc[-1], None)]
_rows = []
for _name, _w, _theory in _picks:
    _row = {"row": _name, "theory_cut": _theory}
    if _w is not None:
        _row.update({"p_homogeneous_min": _w["p_homogeneous_min"], **_w[_S_COLS].to_dict(),
                     "comps_x_V2": _w["n_comps"] / _v2["n_comps"],
                     "exp_homogeneous_x_V2": _w["exp_homogeneous"] / _v2["exp_homogeneous"]})
    _rows.append(_row)
_split_decision = pd.DataFrame(_rows)
print("=== SPLIT: DECISION, V5 at a P(homogeneous) cut-off vs V2 (eval half; x_V2 = ratio to V2) ===")
print(_s_show(_split_decision).round({"comps_x_V2": 2, "exp_homogeneous_x_V2": 2, "theory_cut": 3}).to_string(index=False))
_dom = _ne[(_ne["exp_homogeneous"] > _v2["exp_homogeneous"]) & (_ne["exp_mixed"] < _v2["exp_mixed"])]
if len(_dom):
    _best = _dom.loc[_dom["exp_homogeneous"].idxmax()]
    print(f"V5 beats V2 on both (more expected homogeneous AND less expected mixed) for cut-offs "
          f"{_dom['p_homogeneous_min'].min():.3f} to {_dom['p_homogeneous_min'].max():.3f}; most expected homogeneous "
          f"at {_best['p_homogeneous_min']:.3f}: {_best['n_comps']:,.0f} comps, {_best['n_nodes'] / _best['n_comps']:.2f} nodes "
          f"per comp, E[hom] {_best['exp_homogeneous']:,.0f}, E[mixed] {_best['exp_mixed']:,.0f}")
else:
    print("No V5 cut-off beats V2 on both expected homogeneous and expected mixed")
print()

_full_rows = [(f"V{v} (whole)", _scurve[v].iloc[-1]) for v in VERSIONS]
_full_rows += [(r, _split_decision.set_index("row").loc[r]) for r in
               ("V5 top: same expected mixed as V2", "V5 top: same mean P as V2", "V5 top: max value, c=1")]
_split_full = pd.DataFrame([{
    "row": _name, "p_homogeneous_min": _w["p_homogeneous_min"] if "(whole)" not in _name else np.nan,
    "comps_M": _w["n_comps"] * FULL_X / 1e6, "comps_pct": _w["comps_pct"],
    "exp_homogeneous_M": _w["exp_homogeneous"] * FULL_X / 1e6, "exp_mixed_M": _w["exp_mixed"] * FULL_X / 1e6,
    "mean_p_homogeneous": _w["mean_p_homogeneous"]} for _name, _w in _full_rows])
print(f"=== SPLIT: FULL-GRAPH estimates, millions of components (eval half x {FULL_X:.3f}; comps_pct = % of V5) ===")
print(_split_full.round({"p_homogeneous_min": 3, "comps_M": 1, "comps_pct": 0, "exp_homogeneous_M": 1, "exp_mixed_M": 1,
                         "mean_p_homogeneous": 3}).to_string(index=False))

# COMMAND ----------

# MAGIC %md ## SPLIT plots: V5 cut-off curves vs V1-V5 (full-graph estimates: eval half x FULL_X)
# MAGIC 1. Expected homogeneous vs expected mixed for every V5 cut-off, V1-V5 whole as dots. Shaded box = beats V2
# MAGIC    on both; dashed line = V2's mean P.
# MAGIC 2. Expected homogeneous and mixed against the cut-off, V2 as dashed lines; shaded band = cut-offs beating V2.
# MAGIC 3. Mean P of the kept components against the cut-off, V2's mean P dashed.

# COMMAND ----------

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PLOT_P_MIN = 0.30  # cut-off axis starts here; below it the counts barely change
_PUR, _ORG, _INK, _MUT, _LAV = "#590094", "#C2410C", "#20262A", "#6B7480", "#F1E7F8"
_M = 1e6 / FULL_X  # plotted counts are full-graph millions
_c = _ne.sort_values("p_homogeneous_min")
_dec = _split_decision.set_index("row")
_marks = [(_dec.loc[r], lab) for r, lab in [("V5 top: same mean P as V2", "same mean P as V2"),
                                             ("V5 top: max value, c=1", "max value, c=1")]
          if r in _dec.index and pd.notna(_dec.loc[r, "p_homogeneous_min"])]
_band = (_dom["p_homogeneous_min"].min(), _dom["p_homogeneous_min"].max()) if len(_dom) else None
_v2h, _v2m, _v2p = _v2["exp_homogeneous"] / _M, _v2["exp_mixed"] / _M, _v2["mean_p_homogeneous"]

_fig, _ax = plt.subplots(1, 3, figsize=(22, 6.5))

# 1. E[hom] vs E[mixed]
_a = _ax[0]
_xs = _c.sort_values("exp_mixed")
_xmax = 1.05 * _scurve[5].iloc[-1]["exp_mixed"] / _M
_ymax = 1.05 * _scurve[5].iloc[-1]["exp_homogeneous"] / _M
_a.add_patch(Rectangle((0, _v2h), _v2m, _ymax - _v2h, color=_LAV, zorder=0))
_a.text(0.02 * _xmax, 0.95 * _ymax, "beats V2 on both", color=_PUR, fontweight="bold", va="top")
_a.plot([0, _xmax], [0, _xmax * _v2h / _v2m], ls="--", color=_MUT, lw=1, label=f"mean P = {_v2p:.3f} (V2)")
_a.plot([0, *(_xs["exp_mixed"] / _M)], [0, *(_xs["exp_homogeneous"] / _M)], color=_PUR, lw=2, label="V5 kept at P >= cut-off")
if len(_dom):
    _d = _dom.sort_values("exp_mixed")
    _a.plot(_d["exp_mixed"] / _M, _d["exp_homogeneous"] / _M, color=_PUR, lw=6, solid_capstyle="round")
    _a.scatter([_best["exp_mixed"] / _M], [_best["exp_homogeneous"] / _M], color=_PUR, zorder=5)
    _a.annotate(f"optimal: cut {_best['p_homogeneous_min']:.3f}\n{_best['exp_homogeneous'] / _M:.2f}M hom. / "
                f"{_best['exp_mixed'] / _M:.2f}M mixed", (_best["exp_mixed"] / _M, _best["exp_homogeneous"] / _M),
                xytext=(0.02 * _xmax, 0.62 * _ymax), color=_PUR, arrowprops={"arrowstyle": "-", "color": _PUR})
for _w, _lab in _marks:
    _a.scatter([_w["exp_mixed"] / _M], [_w["exp_homogeneous"] / _M], color=_PUR, zorder=5)
    _a.annotate(f"cut {_w['p_homogeneous_min']:.3f} · {_lab}", (_w["exp_mixed"] / _M, _w["exp_homogeneous"] / _M),
                xytext=(-8, 8), textcoords="offset points", ha="right", color=_INK)
_vpts = []  # [x, y, label]; versions within 2% of the axes share one label ("V2, V3")
for _v in VERSIONS:
    _w = _scurve[_v].iloc[-1]
    _x, _y = _w["exp_mixed"] / _M, _w["exp_homogeneous"] / _M
    _a.scatter([_x], [_y], color=_INK, zorder=6)
    _near = [p for p in _vpts if abs(p[0] - _x) < 0.02 * _xmax and abs(p[1] - _y) < 0.02 * _ymax]
    if _near:
        _near[0][2] += f", V{_v}"
    else:
        _vpts.append([_x, _y, f"V{_v}"])
for _x, _y, _lab in _vpts:
    _a.annotate(_lab, (_x, _y), xytext=(8, -12), textcoords="offset points", color=_INK)
_a.set(xlim=(0, _xmax), ylim=(0, _ymax), xlabel="Expected mixed components (M, full graph est.)",
       ylabel="Expected homogeneous components (M, full graph est.)", title="Every V5 cut-off, against V1-V5")
_a.legend(loc="lower right", frameon=False)

# 2. E[hom] and E[mixed] by cut-off
_a = _ax[1]
_cp = _c[_c["p_homogeneous_min"] >= PLOT_P_MIN]
_pmax = _cp["p_homogeneous_min"].max() + 0.005
if _band:
    _a.axvspan(*_band, color=_LAV, zorder=0)
_a.plot(_cp["p_homogeneous_min"], _cp["exp_homogeneous"] / _M, color=_PUR, lw=2, label="E[homogeneous], V5 kept")
_a.plot(_cp["p_homogeneous_min"], _cp["exp_mixed"] / _M, color=_ORG, lw=2, label="E[mixed], V5 kept")
_a.axhline(_v2h, color=_PUR, ls="--", lw=1.5, label=f"V2 E[homogeneous] {_v2h:.2f}")
_a.axhline(_v2m, color=_ORG, ls="--", lw=1.5, label=f"V2 E[mixed] {_v2m:.2f}")
for _w, _lab in _marks:
    _a.axvline(_w["p_homogeneous_min"], color=_INK, ls=":", lw=1)
    _a.text(_w["p_homogeneous_min"] + 0.002, 0.97 * _ymax, f"{_w['p_homogeneous_min']:.3f}", va="top", color=_INK)
_a.set(xlim=(PLOT_P_MIN, _pmax), ylim=(0, _ymax), xlabel="Cut-off: keep V5 components with P(homogeneous) >= this",
       ylabel="Expected components (M, full graph est.)", title="Expected homogeneous and mixed, by cut-off (shaded: beats V2)")
_a.legend(loc="center left", frameon=False)

# 3. Mean P by cut-off
_a = _ax[2]
if _band:
    _a.axvspan(*_band, color=_LAV, zorder=0)
_a.plot(_cp["p_homogeneous_min"], _cp["mean_p_homogeneous"], color=_PUR, lw=2, label="mean P, V5 kept")
_a.axhline(_v2p, color=_INK, ls="--", lw=1, label=f"V2 mean P {_v2p:.3f}")
for _w, _lab in _marks:
    _a.axvline(_w["p_homogeneous_min"], color=_INK, ls=":", lw=1)
_a.set(xlim=(PLOT_P_MIN, _pmax), xlabel="Cut-off: keep V5 components with P(homogeneous) >= this",
       ylabel="Mean P of kept components", title="Mean P of what is kept, by cut-off")
_a.legend(loc="upper left", frameon=False)

for _a in _ax:
    _a.spines[["top", "right"]].set_visible(False)
    _a.grid(color="#DCE0E5", lw=0.8)
    _a.set_axisbelow(True)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## STATES model: exact, fragmented, mixed, or both?
# MAGIC Multinomial logistic regression, one row per component, four states from its labelled nodes:
# MAGIC **exact** (one Affinity person, none of them has nodes in another component), **fragmented** (one person,
# MAGIC spread over 2+ components), **mixed** (2+ persons, none spread), **both** (2+ persons, at least one spread).
# MAGIC Fit on fit-half V5 components with 2+ labelled nodes (the only ones where mixed can be seen); features =
# MAGIC the component's token counts (spanning-tree link classes and node tokens, as scored above) + log2 size.
# MAGIC Every component gets the four probabilities; expected counts = summed probabilities.
# MAGIC P(mixed) = p_mixed + p_both, P(fragmented) = p_fragmented + p_both.

# COMMAND ----------

from pyspark.ml.functions import array_to_vector

STATES_PATH = f"{SPLIT_PATH}/states_model"
_STATES = ["exact", "fragmented", "mixed", "both"]
_fit5 = split_labels.filter((F.col("version") == 5) & (F.col("half") == "fit") & (F.col("n_single_all") >= 2))
_vocab = sorted(
    _fit5.select(F.explode(F.map_keys("tokens")).alias("token")).groupBy("token").count()
    .filter(F.col("count") >= MIN_TOKEN_COMPONENTS).toPandas()["token"]
)
print(f"states model: {len(_vocab)} tokens (in {MIN_TOKEN_COMPONENTS}+ fit-half judged V5 components) + log2 size")


def _states_features(df):
    counts = F.array(*[F.coalesce(F.col("tokens")[t], F.lit(0)).cast("double") for t in _vocab])
    state = 2 * (F.col("n_afs_all") >= 2).cast("int") + (F.col("incomplete_all") > 0).cast("int")  # 0..3 = _STATES
    return (
        df.withColumn("tok_x", array_to_vector(counts))
        .withColumn("log2_size", F.log2(F.col("size").cast("double")))
        .withColumn("state", state.cast("double"))
    )


if _path_exists(STATES_PATH):
    states_model = PipelineModel.load(STATES_PATH)
else:
    states_model = Pipeline(stages=[
        VectorAssembler(inputCols=["tok_x", "log2_size"], outputCol="st_x"),
        LogisticRegression(featuresCol="st_x", labelCol="state", family="multinomial", regParam=LR_REG_PARAM,
                           probabilityCol="st_prob", rawPredictionCol="st_raw", predictionCol="st_pred"),
    ]).fit(_states_features(_fit5))
    states_model.write().overwrite().save(STATES_PATH)


@stage_dataframe(write_format="parquet")
def states_scores_fn(labels_df, spark=None, write_path=None):
    # state is only meaningful where n_single_all >= 2 (judged).
    prob = vector_to_array("st_prob")
    return states_model.transform(_states_features(labels_df)).select(
        "version", "vcomp", "half", "size", "n_single_all", "state",
        *[prob[i].alias(f"p_{k}") for i, k in enumerate(_STATES)],
    )


states_scores = states_scores_fn(split_labels, spark=spark, write_path=f"{SPLIT_PATH}/states_scores")

_judged = F.col("n_single_all") >= 2
_sg = states_scores.filter(F.col("half") == "eval").groupBy("version").agg(
    F.count("*").alias("n_comps"),
    *[F.sum(f"p_{k}").alias(f"exp_{k}") for k in _STATES],
    F.sum(_judged.cast("long")).alias("n_judged"),
    *[F.sum(F.when(_judged, F.col(f"p_{k}")).otherwise(0.0)).alias(f"jexp_{k}") for k in _STATES],
    *[F.sum((_judged & (F.col("state") == i)).cast("long")).alias(f"jact_{k}") for i, k in enumerate(_STATES)],
).toPandas().sort_values("version")

_states_check = pd.DataFrame({"version": [f"V{v}" for v in _sg["version"]], "n_judged": _sg["n_judged"].values,
                              **{f"{c}_{k}": 100 * _sg[f"j{c}_{k}"].values / _sg["n_judged"].values
                                 for k in _STATES for c in ("exp", "act")}})
print("=== STATES: eval half, judged components (2+ labelled): predicted vs actual share, % of judged ===")
print(_states_check.round(1).to_string(index=False))
print()

_states_full = pd.DataFrame({"version": [f"V{v}" for v in _sg["version"]],
                             "comps_M": _sg["n_comps"].values * FULL_X / 1e6,
                             **{f"exp_{k}_M": _sg[f"exp_{k}"].values * FULL_X / 1e6 for k in _STATES},
                             **{f"exp_{k}_pct": 100 * _sg[f"exp_{k}"].values / _sg["n_comps"].values for k in _STATES}})
print(f"=== STATES: every component, expected counts, FULL-GRAPH millions (eval half x {FULL_X:.3f}) and % of the version ===")
print(_states_full.round(1).to_string(index=False))
print()

_band = F.least(F.floor(F.col("p_c") * 20), F.lit(19)) / 20
_rows = []
for _i, _k in enumerate(_STATES):
    _cb = (states_scores.filter((F.col("half") == "eval") & (F.col("version") == 5) & _judged)
           .withColumn("p_c", F.col(f"p_{_k}")).groupBy(_band.alias("band"))
           .agg(F.count("*").alias("n"), F.avg("p_c").alias("predicted"),
                F.avg((F.col("state") == _i).cast("double")).alias("actual")).toPandas().sort_values("band"))
    _rows += [{"state": _k, "p_band": f"{b:.2f}-{b + 0.05:.2f}", "n": int(n), "predicted": pr, "actual": ac}
              for b, n, pr, ac in zip(_cb["band"], _cb["n"], _cb["predicted"], _cb["actual"])]
_states_cal = pd.DataFrame(_rows)
print("=== STATES: V5 eval judged components, each state's probability by 0.05 band (predicted vs actual share) ===")
print(_states_cal.round(3).to_string(index=False))

# Stacked bars: expected components per state, full-graph millions (same as the slide).
_SCOL = ["#590094", "#B48FD9", "#F2A65A", "#C2410C"]
_fig, _a = plt.subplots(figsize=(11, 4.5))
_left = np.zeros(len(_states_full))
_ys = np.arange(len(_states_full))[::-1]
for _k, _col in zip(_STATES, _SCOL):
    _w = _states_full[f"exp_{_k}_M"].values
    _a.barh(_ys, _w, left=_left, color=_col, edgecolor="white", linewidth=2, label=_k)
    for _y, _x0, _wi in zip(_ys, _left, _w):
        if _wi >= 0.08 * _states_full["comps_M"].max():
            _a.text(_x0 + _wi / 2, _y, f"{_wi:.0f}", ha="center", va="center",
                    color="white" if _col in ("#590094", "#C2410C") else "#20262A")
    _left += _w
for _y, _c in zip(_ys, _states_full["comps_M"]):
    _a.text(_c * 1.01, _y, f"{_c:.1f}M", va="center", color="#4A535F")
_a.set_yticks(_ys, _states_full["version"])
_a.set_xlim(0, 1.15 * _states_full["comps_M"].max())
_a.set_xlabel("Expected components (M, full graph est.)")
_a.set_title("What each version is made of: exact / fragmented / mixed / both", pad=30)
_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=False)
_a.spines[["top", "right"]].set_visible(False)
_a.grid(axis="x", color="#DCE0E5", lw=0.8)
_a.set_axisbelow(True)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## Full tables as CSV (paste back to save locally)

# COMMAND ----------

print("# rates (token x size bucket)")
print(rates_pd[["token", "size_bucket", "n_judgeable", "rate", "rate_source", "evidence"]].pipe(_label).to_csv(index=False))
print("# predicted P(homogeneous) distribution (% per band, columns = version)")
print(_dist.pipe(_label).to_csv())
print("# means per version")
print(_mean.pipe(_label).to_csv())
print("# whole versions: coverage and % homogeneous")
print(_points.pipe(_label).to_csv())
for _v, _c in _curves.items():
    print(f"# curve V{_v} (one row per score bin, top first)")
    print(_c.pipe(_label).to_csv(index=False))
print("# link classes in V5")
print(_cs.pipe(_label).to_csv(index=False))
print("# holdout AUC of p_homogeneous, components with 2+ labelled nodes and by bucket")
print(_aucs_j.pipe(_label).to_csv())
print("# COMPONENTS: whole versions, % of V5's multi-node components")
print(_comp_whole.pipe(_label).to_csv(index=False))
print("# COMPONENTS by labelled nodes, % of V5's multi-node components")
print(_comp_bucket.pipe(_label).to_csv(index=False))
if 5 in CURVE_VERSIONS:
    print("# COMPONENTS: V_k vs top of V5 at the same coverage")
    print(_comp_match.pipe(_label).to_csv(index=False))
    print("# COMPONENTS: largest top of V5 at least as clean as V_k")
    print(_comp_scale.pipe(_label).to_csv(index=False))
    print("# COMPONENTS: V5 score cut-off sweep vs V2")
    print(_sweep.pipe(_label).to_csv(index=False))
    print("# COMPONENTS: V5 vs V2 crossings")
    print(_sweep_summary.pipe(_label).to_csv(index=False))
for _v in CURVE_VERSIONS:
    for _s in SPLITS:
        print(f"# COMPONENTS: V{_v} [{_s}] full curve, one row per score bin where the kept set changes")
        _t = _ccurve[(_v, _s)].drop_duplicates(subset=["comps_pct"])
        print(_t[["keep_pct", "p_pure_min", "n_pure", "n_over", "n_healthy"] + _COMP_COLS].pipe(_label).to_csv(index=False))
print("# EXPECTED on every component, % of V5's multi-node components")
print(_exp_whole.pipe(_label).to_csv(index=False))
print("# EXPECTED vs ACTUAL on judged components")
print(_exp_check.pipe(_label).to_csv(index=False))
print("# SPLIT: fit-half rates (token x size bucket)")
print(split_rates_pd[["token", "size_bucket", "n_judgeable", "rate", "rate_source", "evidence"]].to_csv(index=False))
print("# SPLIT: calibration and AUC on judged components")
print(_split_cal.to_csv(index=False))
print("# SPLIT: eval calibration by band")
print(_split_bands.to_csv(index=False))
print("# SPLIT: whole versions, expected on every eval component")
print(_split_whole.to_csv(index=False))
print("# SPLIT: V5 cut-off sweep (eval)")
print(_split_sweep.to_csv(index=False))
print("# SPLIT: decision table")
print(_split_decision.to_csv(index=False))
print(f"# SPLIT: full-graph estimates, millions (eval half x {FULL_X:.4f})")
print(_split_full.to_csv(index=False))
print("# STATES: eval judged, predicted vs actual share")
print(_states_check.to_csv(index=False))
print("# STATES: every component, expected counts (full-graph millions)")
print(_states_full.to_csv(index=False))
print("# STATES: V5 eval calibration by band")
print(_states_cal.to_csv(index=False))
for _v in (2, 5):
    print(f"# SPLIT: V{_v} full curve (eval), one row per score bin where the kept set changes")
    print(_scurve[_v].drop_duplicates(subset=["n_comps"]).to_csv(index=False))
print("# whole versions: people and pairwise (%)")
print(_whole.pipe(_label).to_csv(index=False))
if 5 in CURVE_VERSIONS:
    print("# V_k vs top of V5 at the same node coverage: people and pairwise (%)")
    print(_match_people.pipe(_label).to_csv(index=False))
