# Component purity model (naive Bayes): P(homogeneous) and P(exact)

**Terms (renamed 2026-12-01):** *homogeneous* (was pure) = one Affinity person among the labelled nodes;
*exact* (was healthy) = homogeneous and holding all that person's labelled nodes; *mixed* (was over-merged) =
2+ Affinity persons; *fragmented* (was split / incomplete) = a person spread over 2+ components; *unverifiable*
(was can't tell) = fewer than 2 labelled nodes. Scores: P(homogeneous) (stored as `p_pure`), P(exact).


Status: built 2026-11-17, run on the 15% sample; trade-off sections added and run 2026-12-01 (results: `IDGraph-local/results/idgraph5_component_quality_sample15_2026-11-09.md`, last two sections). Owner: Ravi.
Notebook: `python-databricks/IDGraph/IDGraph_Ladder_Purity_Databricks.py`.

## What it does

For every multi-node component of an ID graph, the model predicts **P(homogeneous)**:
the probability that all the nodes in the component belong to one Affinity
person. We use it to compare graph versions V1 to V5 (see "Graph versions"),
including the many components Affinity can't check directly.

The model uses only graph information as input. Affinity is used to measure the
rates the model looks up (tune split) and to check the predictions (holdout
split). It is never used to build a graph.

## Terms

| Term | Meaning |
| --- | --- |
| Node | One ID in the graph, with a type: HEM, IDFA, AAID, TTD, ID5_UID or ST |
| Source | Where a link comes from: id5, liid or tapad |
| Link | Two nodes that share a key (a group of 2 to 16 nodes) in a source |
| Source set | Every source that links a given pair of nodes (e.g. `liid+tapad`), or every source that links a given node |
| Link class | A link's source set x the two node types it joins, e.g. `liid+tapad HEM-IDFA` |
| Node token | A node's source set x its type, e.g. `liid+tapad:HEM`, `tapad:TTD` |
| Component | A set of nodes connected by links; a singleton is a component of one node |
| Affinity person | A person in the Affinity crosswalk |
| Labelled node | A node that Affinity matches to exactly one Affinity person (only HEM, IDFA, AAID can be) |
| Judgeable component | A component with 2 or more labelled nodes, so we can tell whether it holds one Affinity person or several |
| Homogeneous | A component whose labelled nodes (2 or more) all belong to one Affinity person; completeness ignored. The score is calibrated on components with exactly 2 |
| Mixed | A component whose labelled nodes belong to 2+ Affinity persons |
| Fragmented | An Affinity person whose labelled nodes are spread over 2+ components, singletons included |
| Unverifiable | A component with fewer than 2 labelled nodes |
| Exact | Homogeneous and complete: no Affinity person in it has nodes in another component, singletons included |
| People population | Affinity persons with 2+ labelled nodes whose components all lie in the sample; the same people for V1 to V5 |
| Assembled / merged / split | Per person: all labelled nodes in one component with no other person / sharing a component with another person / neither |
| Precision / recall | Pairwise over labelled nodes: same-person pairs as a share of all labelled pairs in multi-node components / of all same-person pairs |
| Tune / holdout | Affinity persons are split 70% / 30%; rates are measured on tune, predictions checked on holdout |

## Graph versions

Each version keeps the links of the one before, plus the next class of links:

| Version | Links kept |
| --- | --- |
| V1 | links seen in 2+ sources (any node types) |
| V2 | V1 + single-source classes with a pair-level same-Affinity-person rate of at least 60%: tapad HEM-HEM, liid HEM-IDFA, tapad IDFA-IDFA |
| V3 | V2 + liid IDFA-IDFA, liid AAID-HEM (50-60%) |
| V4 | V3 + the remaining rated single-source classes (below 50%) |
| V5 | every link: today's graph |

**Note: the ladder and this model use different link measures.** The ladder's
cut-offs were set with **pair-level** rates: the share of labelled pairs in a
link class that are the same Affinity person. Those exist only for links whose
two nodes can be labelled (HEM, IDFA, AAID), which is why every single-source
link touching TTD, ID5_UID or ST sits in V5. This model scores components with
**component-level** rates (below), which exist for every link class. We keep
the ladder as built for now; rebuilding it on the component-level measure is a
possible later step.

## Inputs: rates from notebook A (tune)

The model learns no rates of its own. Everything comes from notebook A, tune
split, judgeable components, per component size bucket (2, 3-4, 5-8, 9-16,
17-32, 33-64, 65-128, 129-1000).

| Rate | What it is | Notebook A table |
| --- | --- | --- |
| Size prior | share of judgeable components of that size that are homogeneous | component summary |
| Link rate | share of judgeable components of that size containing a link of the class that are homogeneous | pair table (`graph_pair_health`) |
| Node rate | share of judgeable components of that size containing the node token that are homogeneous | token table (`token_health`) |

Link and node rates are looked up at the bucket matching the component's size.
If a cell has fewer than 50 judgeable components, the rate falls back to the
token's over-merge lift across all sizes x that size's over-merge rate.

Every link class and node token has a rate this way, including those touching
TTD, ID5_UID and ST: the rate comes from the labelled nodes around them, so the
nodes themselves don't need to be labelled.

**Assumption: all rates are measured on today's graph (V5).** Notebook A
measures them on the 15% sample of today's multi-node components, and the model
applies the same rates to V1 to V4. Link rates could instead be measured
directly on all labelled pairs, independent of any graph; node rates could be
measured on each version's own components. For now everything comes from
notebook A; the holdout check, reported per version, shows whether the rates
carry over.

## Which links count

Links are counted as the sources provided them, never expanded into every
possible pair of a group.

1. **Candidate links:** every pair of nodes that share a key in some source,
   labelled with all the sources that put them together. A pair inside both a
   tapad group and a liid group is one link of class `liid+tapad ...`, never
   two links.
2. **Pick n - 1 links** for a component of n nodes (the minimum that connects
   it), best-rated first. Links seen in 2+ sources usually rate highest, so they
   are picked first. When source groups don't overlap, this is k - 1 links for
   a group of k nodes.
3. **Each picked link adds its evidence once.**

Example: tapad provides the group {H1, I1, I2, A1} and liid provides the pair
{H1, I1}. Candidates: H1-I1 as `liid+tapad HEM-IDFA`, plus 5 tapad-only pairs.
Picked (4 nodes, 3 links): H1-I1 first, then the 2 best tapad links that join
I2 and A1. The second source appears once, in H1-I1's class.

## How a component is scored

Naive Bayes adds up evidence on the log-odds scale, where
logit(p) = ln(p / (1 - p)). Every rate is taken at the component's size.

1. **Start** at logit(size prior).
2. **Each picked link** adds logit(link rate) - logit(size prior).
3. **Each node** adds logit(node rate) - logit(size prior).
4. **Convert:** P(homogeneous) = 1 / (1 + e^(-sum)). This is `p_raw`, the naive
   Bayes score.
5. **Recalibrate** (`p_pure`): the same naive Bayes score, passed through a
   small logistic calibration on (sum, log2 size). The rates are unchanged; the
   calibration only corrects over-confidence, because naive Bayes treats tokens
   as independent and big components pile up evidence. Then **check on
   holdout**: AUC and predicted vs actual share homogeneous, per version.

Two diagnostic scores sit next to it:

| Score | Built from | Reads as |
| --- | --- | --- |
| `p_best` | start + the single strongest token (link or node) | optimistic ceiling: the best evidence the component has |
| `p_worst` | start + the weakest picked link | pessimistic floor: a component is only as good as the weakest link it needs |

One wrong link is enough to join two Affinity persons, so `p_worst` is the more
telling of the two.

## Worked examples

The rates below are illustrative, of the size notebook A reports. Real values
come from notebook A's tables.

### Example 1: a 4-node V2 component

Nodes: HEM h1, HEM h2, IDFA i1, IDFA i2. Size bucket 3-4, size prior 0.65.
Links: h1-i1 seen in liid and tapad; h1-h2 and i1-i2 seen in tapad. That is 3
links for 4 nodes, so all 3 are picked. Node source sets: h1 and i1 are linked
by liid and tapad, h2 and i2 by tapad only.

| Step | Rate at size 3-4 | Evidence |
| --- | --- | --- |
| Start: logit(0.65) | | +0.62 |
| link liid+tapad HEM-IDFA (h1-i1) | 0.72 | +0.33 |
| link tapad HEM-HEM (h1-h2) | 0.68 | +0.13 |
| link tapad IDFA-IDFA (i1-i2) | 0.66 | +0.04 |
| node liid+tapad:HEM (h1) | 0.63 | -0.09 |
| node liid+tapad:IDFA (i1) | 0.60 | -0.21 |
| node tapad:HEM (h2) | 0.68 | +0.13 |
| node tapad:IDFA (i2) | 0.64 | -0.04 |
| **Sum** | | **+0.91** |
| **P(homogeneous)** = 1 / (1 + e^-0.91) | | **0.71** |
| p_best (start + strongest token, the two-source link +0.33) | | 0.72 |
| p_worst (start + weakest picked link, tapad IDFA-IDFA +0.04) | | 0.66 |

### Example 2: two sources beat one

A 2-node component, HEM and IDFA, size prior 0.70. The same pair, linked by
both sources or by tapad only:

| Step | Linked by liid and tapad | Linked by tapad only |
| --- | --- | --- |
| Start: logit(0.70) | +0.85 | +0.85 |
| Link | liid+tapad HEM-IDFA, rate 0.80: +0.54 | tapad HEM-IDFA, rate 0.66: -0.18 |
| HEM node | liid+tapad:HEM, rate 0.69: -0.05 | tapad:HEM, rate 0.71: +0.05 |
| IDFA node | liid+tapad:IDFA, rate 0.66: -0.18 | tapad:IDFA, rate 0.70: 0.00 |
| **Sum** | **+1.16** | **+0.71** |
| **P(homogeneous)** | **0.76** | **0.67** |

The second source lifts the component from 0.67 to 0.76, through the link.

### Example 3: a link between unlabelled types, and why rates are size-adjusted

A 2-node component: HEM H1 and ST ST1, linked by tapad and liid. ST can't be
labelled, but the link class `liid+tapad HEM-ST` still has a component-level
rate: it comes from judgeable components containing such a link.

| Step | Rates at the component's size | Raw rates (all sizes mixed) |
| --- | --- | --- |
| Start | prior for 2-node components 0.70: +0.85 | prior over all sizes 0.46: -0.16 |
| link liid+tapad HEM-ST | rate at size 2 = 0.75: +0.25 | raw rate 0.237: -1.01 |
| node liid+tapad:HEM (H1) | rate at size 2 = 0.694: -0.03 | raw rate 0.246: -0.96 |
| node liid+tapad:ST (ST1) | rate at size 2 = 0.691: -0.04 | raw rate 0.227: -1.06 |
| **Sum** | **+1.03** | **-3.19** |
| **P(homogeneous)** | **0.74** | **0.04** |

Raw rates mostly describe big components, which are rarely homogeneous; used raw,
they would make a small 2-node component look 4% homogeneous. Taking every rate at the
component's own size avoids counting size twice: tokens then only say whether
the component is purer or less homogeneous than its size predicts.

## What is not scored

- **Singletons.** A one-node component can't hold two Affinity persons, so
  purity doesn't apply. Singletons are counted separately; whether they belong
  in another component is a different question (a planned reattach model).
- **Tokens with no rate** (a class or token notebook A never saw in a judgeable
  component) add no evidence.

## Output

Per version V1 to V5:

- the share of all multi-node components in each `p_pure` band (at least 0.9,
  0.7-0.9, 0.5-0.7, below 0.5), and the means of `p_pure`, `p_best`, `p_worst`
- holdout AUC of `p_pure`, `p_raw`, `p_best` and `p_worst` on holdout components
  with 2 labelled nodes, and the holdout calibration of `p_pure`

## Known limits

- Naive Bayes assumes tokens are independent. Tokens that usually appear
  together (e.g. `liid+tapad:HEM` nodes with `liid+tapad ...` links) double-count
  shared information; the size recalibration and the holdout check guard
  against over-confident scores.
- Component-level rates also reflect the other links a class tends to appear
  with.
- Node tokens are per source set (`liid+tapad:HEM`), so a node gives one token.
- All rates come from a 15% sample of today's multi-node components (V5).
- The ladder (V1 to V5) was built with pair-level rates, a different measure
  from the component-level rates used here.

## How it was checked

On toy data, every number was recomputed independently from notebook A's raw
tables and the ladder's pair lists: rates, the n - 1 picked links, nb_sum,
`p_best` and `p_worst` matched exactly.

## Where things live

- Rates: notebook A, `python-databricks/IDGraph/IDGraph_Component_Quality_Databricks.py`
  (component summary, pair table, token table).
- Graph versions: `python-databricks/IDGraph/IDGraph_Ladder_Databricks.py`.
- This model: `python-databricks/IDGraph/IDGraph_Ladder_Purity_Databricks.py`
  (writes under `IDGraph5_ladder/sample15/purity_v2/`).

## First results (15% sample, run 2026-11-17)

| Version | Multi-node components | Mean p_pure | Mean p_best / p_worst | Holdout AUC of p_pure |
| --- | --- | --- | --- | --- |
| V1 | 3.2M | 0.675 | 0.700 / 0.688 | 0.57 |
| V2 | 14.0M | 0.641 | 0.647 / 0.636 | 0.62 |
| V3 | 14.1M | 0.638 | 0.644 / 0.633 | 0.63 |
| V4 | 17.4M | 0.606 | 0.623 / 0.605 | 0.62 |
| V5 (today) | 46.5M | 0.611 | 0.628 / 0.607 | 0.65 |

- The ordering matches the measured purity (V1 > V2 ~ V3 > V4 ~ V5).
- Holdout AUC 0.64 overall: the model ranks components only modestly.
- No component scores above 0.70, the purity of 2-node components: scores stay
  close to the size prior, and links and nodes move them only a little.
- On holdout, predicted is about 0.15 below actual in every band: holdout holds
  30% of Affinity persons, so fewer over-merges are visible there. The ranking
  is unaffected.

## Does the score help pick components? (run 2026-12-01)

Definitions are in "Terms". Homogeneous and exact count components, so their denominator changes by version.
Assembled, merged and split count a fixed set of people (tune 154,630, holdout 66,112).

- Holdout AUC: homogeneous 0.64, exact 0.56. The score barely ranks completeness.
- Keeping the top of V5 by `p_pure` and dissolving the rest into singletons:
  - At V2's node coverage, it beats V2 on component purity (83.1 vs 77.7 holdout) and exact (26.3 vs 23.7).
  - But it assembles only 4.8% of people vs 62.5% for V2 (tune), with recall 2.6 vs 55.8.
  - The top 30% of V5 are all size-2 components (scores tie at 0.692): a size cut.
- Whole versions, people (tune): assembled V2 62.5, V4 68.2, V5 65.9; merged 16.0, 23.7, 28.2;
  pairwise F1 60.3, 63.8, 59.7.
- Use: the score flags likely mixed components. Don't use it to filter: dissolving
  components splits the people in them. Tightening links (the ladder) keeps people together.

## Components on V5's denominator (run 2026-12-01, commit 1f319e5)

Scale as % of V5's 46.5M multi-node components; judged / homogeneous / mixed as % of V5's judged components (V5 = 100). Judged = 2+ labelled nodes. Mixed share = mixed / judged.

- Holdout AUC of `p_pure`, 2+ labelled nodes: homogeneous V1 0.56, V2 0.61, V3 0.62, V4 0.62, V5 0.66 (all 0.64);
  exact 0.53 to 0.58 (all 0.57).
- V2 vs V5 (tune, % of V5's judged components): judged 69.5 vs 100, homogeneous 41.7 vs 46.0, mixed 27.8 vs 54.0, mixed share 40 vs 54.
- The largest top of V5 that is as clean as V2 keeps 84.8% of components and 55% of nodes. But 99.4% of it
  can't be judged, so the score's quality there is unverified.

## V5 cut by P(homogeneous) vs V2, component-level split (run 2026-12-02, commit 5ac52c6)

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
