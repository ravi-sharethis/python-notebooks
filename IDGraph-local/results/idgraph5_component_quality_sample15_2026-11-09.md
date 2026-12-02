# IDGraph5 (16/6) component quality: sample run, 2026-11-09

Run: 3-task job (A tune, A holdout, B). The header prints **15% of components**
(409,270,401 of 2,728,350,341 = 15.0%), so SAMPLE_PCT was 15, not 5.
The full raw output is in the chat transcript. Only the key tables are kept here.

## A: headline (tune)
- components 409,270,401; % over-merged (components) 47.11 (judgeable 95.97)
- % over-merged (IDs) 96.4; % incomplete 91.32; % people split 94.13

### by_size (tune)
| size | n | class1 | class2 | %over-merged | %incomplete |
|---|---|---|---|---|---|
| 1 | 362,757,488 | 5,647,716 | 4,485,898 | 44.27 | 92.63 |
| 2 | 16,262,615 | 91,730 | 59,990 | 39.54 | 82.97 |
| 3-4 | 12,397,270 | 265,923 | 208,180 | 43.91 | 84.27 |
| 5-8 | 9,373,258 | 512,105 | 512,227 | 50.01 | 86.69 |
| 9-16 | 6,345,121 | 624,056 | 786,198 | 55.75 | 89.09 |
| 17-32 | 1,623,775 | 253,022 | 363,523 | 58.96 | 89.37 |
| 33-64 | 419,928 | 78,613 | 181,135 | 69.73 | 91.79 |
| 65-128 | 78,909 | 10,566 | 57,040 | 84.37 | 95.36 |
| 129-1000 | 12,036 | 494 | 11,207 | 95.78 | 98.68 |
| giant | 1 (697,176,027 IDs) | 0 | 1 | 100 | 100 |

### by_id_types (tune)
| id_types | n | %class0 | %over-merged | %incomplete |
|---|---|---|---|---|
| HEM only | 33,180,782 | 86.41 | 24.59 | 82.72 |
| HEM+MAID | 8,028,934 | 57.08 | 55.85 | 88.11 |
| MAID only | 156,454,325 | 96.04 | 58.64 | 99.38 |
| neither | 211,606,360 | 100 | - | - |

## B: holdout AUC (LR)
| stratum | over_merged n / base / AUC | incomplete n / base / AUC |
|---|---|---|
| all | 3,032,135 / 0.949 / 0.882 | 6,349,113 / 0.894 / 0.742 |
| 1 | 1,920,790 / 1.000 / - | 4,342,519 / 0.915 / 0.792 |
| 2-4 | 132,021 / 0.849 / 0.741 | 284,421 / 0.811 / 0.628 |
| 5-16 | 655,720 / 0.850 / 0.633 | 1,195,099 / 0.848 / 0.579 |
| 17-128 | 315,081 / 0.889 / 0.584 | 517,016 / 0.867 / 0.560 |
| 129+ | 8,523 / 0.972 / 0.467 | 10,058 / 0.943 / 0.566 |

Calibration: lookup and LR are within about 3 points in every band. nb_sum is badly
calibrated below 0.8 (it predicts 0.48-0.66 where the actual rate is 0.93-1.0).

## Findings
1. **Single-node multi-person matches dominate class 2.** 4.49M of the 10.13M matched
   singletons are class 2: one node maps to 2+ AFS persons. That is 58.8% of MAID
   singletons and 24.0% of HEM singletons. This is Affinity multiplicity (shared
   devices, households), not graph merging. It inflates over_merged everywhere,
   including multi-node components that contain such a node.
2. **The giant component holds 91% of the IDs in matched components** (697.2M of
   766.2M). Excluding it, % over-merged (IDs) is 60.1% (41.5M / 69.1M), not 96.4%.
   NB token counts are node-weighted, so the giant drives every token rate to about 0.99.
3. **B's overall over_merged AUC (0.88) is inflated.** 63% of holdout rows are
   judgeable singletons, and all of them are positive. On multi-node components,
   LR AUC is 0.74 / 0.63 / 0.58 / 0.47 by stratum, and lift beyond size is weak.
4. **Multi-node components only:** class1 1.84M, class2 2.18M, so 54.3% over-merged.
   We can't split this into graph error and finding 1 until the labels are fixed.
5. **ID5_UID, ST and TTD never get labels on their own** (id5-only, ST-only and
   TTD-only components are 100% class 0), as expected.
6. **Most singletons are cap casualties.** source_group shows most singletons are
   nodes whose groups were dropped at sizes 17-128 (tapad, liid). Dropped HEM
   singletons are about 84% incomplete: the person has nodes elsewhere.

---
# Rerun 2026-11-10: single-person-node labels (commit 2092656), 15% sample

## A: tune, by_size
| size | class1 | class2 | %over-merged | %over-merged (judgeable) | %incomplete | %multi-AFS nodes |
|---|---|---|---|---|---|---|
| 1 | 5,647,716 | 0 | 0 | - | 83.4 | 44.3 |
| 2 | 97,234 | 3,116 | 3.1 | 30.0 | 70.2 | 35.0 |
| 3-4 | 301,022 | 21,528 | 6.7 | 35.2 | 71.2 | 34.6 |
| 5-8 | 624,795 | 79,206 | 11.3 | 43.5 | 73.4 | 35.7 |
| 9-16 | 816,652 | 145,093 | 15.1 | 52.6 | 76.1 | 38.2 |
| 17-32 | 349,575 | 77,874 | 18.2 | 58.4 | 76.1 | 39.1 |
| 33-64 | 133,073 | 60,329 | 31.2 | 73.5 | 78.8 | 40.2 |
| 65-128 | 26,246 | 30,119 | 53.4 | 87.9 | 84.1 | 41.2 |
| 129-1000 | 2,310 | 8,603 | 78.8 | 95.8 | 92.2 | 42.1 |
| giant | 0 | 1 | 100 | 100 | 100 | 41.5 |

- Totals: 5.1% of matched components over-merged (15.3% of multi-node ones,
  54.0% of judgeable ones). IDs over-merged excluding the giant: 23.1%
  (11.16M / 48.25M).
- id_types: HEM only 0.56%, MAID only 0.12%, HEM+MAID 16.7%. Over-merging happens
  where HEM and MAID are joined.
- Same size, different sources (9-16): liid 6.5%, id5+liid+tapad 11.5%,
  id5+tapad 12.3%, liid+tapad 14.2%, tapad 16.9%. At size 2: tapad 3.1%, liid 0%.
- About 35-44% of matched nodes map to 2+ AFS people at every size. That is a
  property of the Affinity crosswalk.

## B: holdout
- over_merged (judgeable, all multi-node): n 276,387, base 0.345. LR AUC 0.670
  overall; by stratum 0.516 (2-4), 0.581 (5-16), 0.666 (17-128), 0.648 (129+).
  All models over-predict by 0.1-0.2. This is the expected tune (70% of people)
  vs holdout (30%) gap in visible over-merges: tune judgeable rate 54% vs holdout 34.5%.
- incomplete: LR AUC 0.662 overall, 0.569 on 2+, 0.691 on singletons. Lookup and
  LR are well calibrated; nb_sum is not.
- Conclusion: little lift beyond size. The descriptive tables are the useful output.

## Rerun: source x group size, has-type, holdout (2026-11-10)
CSVs: `idgraph5_cq15_tune_source_group_size.csv`, `idgraph5_cq15_tune_has_type_size.csv`.

**Split-size correction checks out.** Tune and holdout over-merge rates differ only
because a split holds 70% vs 30% of people. If two nodes belong to different people,
both are visible with probability s^2; if they are the same person, with probability s.
So observed odds = true odds x s. Correcting:
- size-2 judgeable: tune 30.0% -> 38.0%, holdout 15.8% -> 38.4%
- all judgeable: tune 54.0% -> 62.7%, holdout 34.5% -> 63.7%

So about 38% of 2-node components whose two nodes each match one person hold two
different AFS people. That is likely household-level linking (devices and emails
shared in a home), not random error.

**Largest-group size vs over-merge, at the same component size (judgeable base):**
- tapad: rises with group size. 5-8 components: 30.9 (group 3), 34.3 (4),
  40.9 (5-6), 46.4 (7-8). 9-16 components: 42.9 (5-6), 44.9 (7-8), 51.3 (9-12),
  57.2 (13-16).
- liid: flat. 9-16 components: 49.9 / 50.1 / 50.3 / 48.5 / 51.6 / 53.6 / 52.1.
- id5: flat, slightly falling. 9-16 components: 50.3 -> 44.8.
- So a tighter cap is justified for tapad only (around 6-8). liid and id5 at 16
  show no per-group penalty.

**Presence of TTD / ID5_UID / ST at the same size (judgeable base):** no consistent
effect. Slightly lower below 17 nodes, slightly higher at 33-64, where the
comparison group is tiny. These types matter by growing components (they bridge
into the giant), not by making a given component worse.
- HEM-free multi-node components are mostly MAID-only; few are judgeable.

**Holdout headline:** 2.56% over-merged (judgeable 34.49%); IDs excluding the giant
13.09%; people split 90.87% (6.22M of 6.85M); multi-AFS nodes 41.6%.

**B LR coefficients (over_merged):** log2_size +0.69 and share_hem +0.67 are the
largest; source shares are negative relative to the baseline. Consistent with
"size plus HEM-MAID joins". The models add little; the A tables carry the signal.

**Correction (2026-11-10, while writing the report):** the tapad group-size effect is
weaker than stated above. It is clear only in 5-8-node components (30.9 -> 46.4).
At 9-16 nodes it's U-shaped (52.4 at group 3, 42.9 at 5-6, 57.2 at 13-16). From 17
nodes up, no source shows a group-size effect. So a tapad cap of about 8 is worth
testing, but expect a modest gain; component size is the strong signal. Also, on the
judgeable base the sources are similar at a fixed size (about 48-54% at 9-16 nodes).
The earlier "liid cleanest" reading was detection bias.
Full report: `IDGraph-local/reports/idgraph5_component_quality_report.html`.

## B: LR coefficients and NB token rates, tune (pasted 2026-11-12)
over_merged LR (intercept -2.179): log2_size +0.686, share_hem +0.669,
has_group_tapad +0.311, share_maid +0.223, has_hem_and_maid +0.146,
log2_max_group_liid +0.114, has_group_id5 +0.109, log2_max_group_tapad -0.100,
share_tapad -0.376, share_other -0.675, share_id5 -0.863, share_liid -0.954.

incomplete LR (intercept 1.616): share_maid +0.935, is_singleton +0.183,
log2_max_group_liid +0.108, log2_size +0.072, alone_tapad -0.475,
has_hem_and_maid -0.453, share_tapad -0.435, share_id5 -0.530, share_hem -0.848,
share_liid -1.224.

over_merged NB token rates (shrunk): tapad:* 0.54-0.60; id5:ID5_UID 0.64;
liid:* 0.71-0.78; liid+tapad:HEM 0.75, liid+tapad:IDFA 0.82, liid+tapad:AAID 0.83.
incomplete: dropped MAID singletons 0.93-0.96 (tapad, liid, both); dropped HEM
singletons 0.66-0.76; singleton[tapad:alone]:IDFA 0.94, :HEM 0.61;
dropped_size buckets 17-24 .. 129-256: 0.80-0.86 (flat); multi-node tokens 0.74-0.84.

Reading: token rates track component size (multi-source and liid nodes sit in
bigger components), so they rank liid+tapad nodes worst even though liid+tapad
pairs agree best at pair level (journal 13). Not usable as node/source weights.
LR, which holds size fixed, says the opposite for sources: more liid/id5 share
-> less over-merge than tapad share. MAID-heavy components are the incomplete ones;
dropped MAID singletons almost always belong to a person found elsewhere.

---
# Rerun 2026-11-12: healthy tables (A) and node/pair count models (B), 15% sample
Commits dd5889d / 59f6b79. LABEL_SET=all (HEM+IDFA+AAID). Summary doc: https://claude.ai/artifact/1PwFmSBdb7x7VSeTE4H7Vu

## Links: % same person (labelled pairs, tune / holdout)
- by source set: liid+tapad 74.6 / 86.5; tapad only 58.7 / 76.8; liid only 54.7 / 73.1.
- by type pair, liid+tapad vs tapad only (tune): AAID-IDFA 69 vs 36; HEM-IDFA 71 vs 42;
  AAID-HEM 72 vs 44; AAID-AAID 84 vs 41; IDFA-IDFA 88 vs 62 (+26..+43 pts; +7..+34 vs liid only).
  Holdout: liid+tapad 85-92 vs tapad only 57-78.
- best single-source: tapad HEM-HEM 67 / 82. Worst type pair: AAID-IDFA 36 / 56.
- liid+tapad pairs are rare: 354K of ~82M pairs in judgeable components (tune); 2,180 labelled.

## Components (A): healthy lift at fixed size, all near 1
- source x node type: 0.78-1.07 (tune), 0.83-1.08 (holdout). Lowest both splits: liid+tapad
  IDFA/AAID (0.78-0.84), liid HEM/AAID/IDFA (0.81-0.92). Highest: liid+tapad TTD/HEM, id5+tapad ID5.
- source set x type pair: 0.78-1.23. Highest both: liid+tapad HEM-TTD 1.13/1.13, id5+tapad
  ID5-ID5 1.13/1.08. Lowest: single-source liid MAID pairs 0.85-0.92.
- incomplete lift 0.98-1.02 everywhere.

## Models (B, models_v2): holdout LR AUC
- over_merged 0.672 (2-4 0.52, 5-16 0.58, 17-128 0.67, 129+ 0.64) -- same as before.
- healthy 0.593 (0.56 / 0.56 / 0.60 / 0.56). incomplete 2+ 0.562, singletons 0.685.
- coefficients: 2-source pair_AAID_IDFA -0.67 over / +0.32 healthy; pair_IDFA_IDFA -0.33 / +0.33;
  node_HEM +0.53 over, -0.98 incomplete; node_IDFA +0.66, node_AAID +0.52 incomplete.
- 15.3% of components with a 2-source pair (372K / 2.43M) mix source sets (split-feature caveat).

## Reading
Signal is at link level (2-source links far more often right), diluted at component level.
B adds nothing beyond size. Next: graph variants that drop weak single-source links
(V1 AAID-IDFA; V2 + MAID-MAID and liid-only MAID; V3 all single-source MAID) built from
clique pairs, evaluated with notebook A (healthy, over-merged, people split, giant breakup).

---
# Link-class ladder V1..V5 + dropped singletons (runs 2026-11-15/16, commits c01c769..7080c5f)
Ladder = IDGraph_Ladder_Databricks.py, 15% sample of today's multi-node components (giant excluded),
270M nodes. V1 = 2+ source links; V2 += tapad HEM-HEM, liid HEM-IDFA, tapad IDFA-IDFA; V3 += liid
IDFA-IDFA, liid AAID-HEM; V4 += the 6 rated classes <50%; V5 += single-source TTD/ID5_UID/ST = today.

## Scale
| version | links | multi-node comps | nodes in multi-node (%) | singletons | max size |
|---|---|---|---|---|---|
| V1 | 6.5M | 3.2M | 3.0 | 262M | 22 |
| V2 | 61M | 14.0M | 17.0 | 224M | 72 |
| V3 | 72M | 14.1M | 17.8 | 222M | 132 |
| V4 | 219M | 17.4M | 30.4 | 188M | 156 |
| V5 | 917M | 46.5M | 100 | 0 | 649 |

## Quality at the same number of labelled nodes (judgeable, 2 labelled nodes; tune / holdout)
| version | judgeable (tune) | % pure | % healthy_multi |
|---|---|---|---|
| V1 | 2,131 | 70.2 / 82.1 | 35.5 / 42.7 |
| V2 | 413,861 | 61.1 / 77.7 | 30.2 / 38.5 |
| V3 | 421,465 | 60.4 / 77.0 | 29.8 / 38.0 |
| V4 | 541,825 | 52.9 / 71.0 | 24.7 / 33.2 |
| V5 | 545,938 | 49.9 / 67.3 | 23.6 / 31.7 |
Same ordering at 3-4 and 5-8 labelled nodes (5-8 tune pure: V2 45.4, V4 32.3, V5 20.7).
By component size the ordering looked reversed (V2-V4 less pure than V5): detection bias, since
versions without TTD/ID5/ST links hold more labelled nodes per component of a given size.
Overall multi-node (tune/holdout): % pure V1 71/83, V2 60/78, V4 50/70, V5 46/66.

## Dropped singletons (notebook A, tune, keys 17..1024)
5.60M labelled dropped singletons, 4.68M incomplete; Affinity person in a co-member component: 55.9%;
in the component with most co-members: 33.5%. MAID dropped by liid+tapad: 61-64% any, 41-43% top;
avg 27-236 candidate components.

## Reading
Link-class quality carries to components: each step down the ladder raises purity (+3 drop
TTD/ID5/ST single-source, +7 drop the <50% classes, ~0 V3->V2, +9 two-source only), at a large
cost in linked nodes. V2 is the best balance so far; reattaching the rest = incomplete model (#4).

---
# Ladder purity model run (2026-11-17, commits df23143 / 43bc42d)
Naive Bayes with notebook A's size-adjusted rates (see IDGraph-local/reports/ladder_purity_model.md).
| version | multi-node comps | mean p_pure | mean p_best | mean p_worst | holdout AUC p_pure |
|---|---|---|---|---|---|
| V1 | 3.20M | 0.675 | 0.700 | 0.688 | 0.575 |
| V2 | 14.03M | 0.641 | 0.647 | 0.636 | 0.618 |
| V3 | 14.06M | 0.638 | 0.644 | 0.633 | 0.629 |
| V4 | 17.39M | 0.606 | 0.623 | 0.605 | 0.617 |
| V5 | 46.51M | 0.611 | 0.628 | 0.607 | 0.648 |
All AUC 0.638 (p_raw 0.623, p_best 0.635, p_worst 0.634); n = 708K holdout comps with 2 labelled nodes.
No component above 0.70 (= size-2 prior); scores ~ size prior + small token shifts. Holdout
calibration ~0.15 below actual in every band (tune vs holdout split effect). Ordering matches
measured purity (V1 > V2 ~ V3 > V4 ~ V5). Lift fallback: 163/513 link cells, 53/198 node cells.

---
**Terms (renamed 2026-12-01):** *homogeneous* (was pure) = one Affinity person among the labelled nodes;
*exact* (was healthy) = homogeneous and holding all that person's labelled nodes; *mixed* (was over-merged) =
2+ Affinity persons; *fragmented* (was split / incomplete) = a person spread over 2+ components; *unverifiable*
(was can't tell) = fewer than 2 labelled nodes. Scores: P(homogeneous) (stored as `p_pure`), P(exact).

# Exact (was healthy), purity vs coverage, and people on fixed denominators (runs 2026-12-01, commits 4ef3fd9..91bbe1b)
Purity notebook sections 5 and 6 (`IDGraph_Ladder_Purity_Databricks.py`), 15% sample.

**Definitions**
- **Homogeneous**: a component with exactly 2 labelled nodes that belong to one Affinity person. Ignores completeness.
- **Exact**: homogeneous and complete: no Affinity person in it has nodes in another component (singletons included).
- Homogeneous and exact are per component, so their denominator (components with 2 labelled nodes) changes by version.
- **People (fixed denominator)**: Affinity persons with 2+ labelled nodes whose today-components all lie in the sample:
  tune 154,630, holdout 66,112 (450,521 / 193,984 excluded). Same people for V1..V5.
  - **Assembled**: all their labelled nodes in one multi-node component holding no other person.
  - **Merged**: a node of theirs shares a multi-node component with another person.
  - **Split**: neither (includes **unlinked**: every labelled node a singleton).
- **Precision / recall / F1** (pairwise, labelled nodes): precision = same-person pairs / all labelled pairs in multi-node
  components; recall = same-person pairs together / all same-person pairs in the sample (same total for every version, checked).

## Whole versions: component purity (2 labelled nodes; tune / holdout)
| version | comps (% V5) | nodes (% V5) | homogeneous | exact |
|---|---|---|---|---|
| V1 | 6.9 | 3.0 | 70.2 / 82.1 | 10.0 / 14.3 |
| V2 | 30.2 | 17.0 | 61.1 / 77.7 | 18.5 / 23.7 |
| V3 | 30.2 | 17.8 | 60.4 / 77.0 | 18.3 / 23.4 |
| V4 | 37.4 | 30.4 | 52.9 / 71.0 | 15.2 / 20.4 |
| V5 | 100 | 100 | 49.9 / 67.3 | 14.5 / 19.6 |
Holdout AUC of p_pure: homogeneous 0.64 (V1 .57, V2 .62, V3 .63, V4 .62, V5 .65); exact 0.56 (0.51-0.57).

## Whole versions: people and pairs, same denominators (%; tune / holdout)
| version | assembled | merged | split | unlinked | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| V1 | 0.1 / 0.2 | 0.1 / 0.0 | 99.8 / 99.8 | 97.8 / 97.8 | 72.7 / 84.1 | 0.2 / 0.2 | 0.3 / 0.3 |
| V2 | 62.5 / 68.2 | 16.0 / 7.3 | 21.5 / 24.6 | 2.2 / 2.3 | 65.6 / 81.6 | 55.8 / 55.7 | 60.3 / 66.2 |
| V3 | 62.9 / 68.7 | 16.4 / 7.5 | 20.7 / 23.8 | 2.0 / 2.1 | 64.7 / 81.0 | 56.6 / 56.5 | 60.4 / 66.6 |
| V4 | 68.2 / 77.9 | 23.7 / 11.3 | 8.1 / 10.9 | 0.1 / 0.1 | 56.6 / 75.2 | 73.1 / 73.0 | 63.8 / 74.1 |
| V5 | 65.9 / 77.3 | 28.2 / 14.2 | 6.0 / 8.5 | 0.0 / 0.0 | 49.4 / 69.4 | 75.5 / 75.4 | 59.7 / 72.3 |

## Keeping only the top of V5 by p_pure (rest dissolved into singletons), tune
| V5 kept (% comps) | nodes (% V5) | homogeneous (holdout) | exact (holdout) | assembled | merged | split | recall |
|---|---|---|---|---|---|---|---|
| 30.1 (all size 2, ties at 0.692) | 10.4 | 87.0 | 33.0 | 1.4 | 0.0 | 98.6 | 0.5 |
| 51.7 | 20.8 | 83.1 | 26.3 | 4.8 | 0.4 | 94.8 | 2.6 |
| 80.4 | 48.0 | 79.9 | 24.3 | 20.4 | 3.6 | 76.0 | 15.5 |
| 100 | 100 | 67.3 | 19.6 | 65.9 | 28.2 | 6.0 | 75.5 |
At V2's node coverage (17% vs 20.8%): top of V5 wins on component purity (83.1 vs 77.7 holdout) and exact
(26.3 vs 23.7), but assembles 4.8% of people vs 62.5% (recall 2.6 vs 55.8). Cutting V2 itself by p_pure also loses
people fast (top 60% of V2: assembled 29.6%).

## Link classes in V5 (917M links, 46.5M multi-node components)
2-source links 0.7% of links; single-source links touching TTD / ID5_UID / ST 76%; id5 ID5_UID-ID5_UID alone 25% of
links, in 68% of components. Rated V2 classes: tapad HEM-HEM 3.1% of links (12.7% of comps), tapad IDFA-IDFA 2.6% (9.2%).

## Reading
- (People view, kept as backup; the decision uses components, see the next section.) Per person, V4 is best: most people assembled (68.2 / 77.9) and best F1 (63.8 / 74.1). It beats V5 on every
  people measure but split (fewer merged: 23.7 vs 28.2).
- V2 merges fewer people (16.0 vs 23.7) and has higher precision, but splits 21.5% (V4 8.1%). V2 vs V4 is a choice
  between mixing and splitting. V3 = V2. V1 links almost no one.
- Per component (homogeneous / exact), V2 is best. Homogeneous and exact count components, not people, and their
  denominators change by version, so they can't settle the trade-off on their own.
- Filtering components by p_pure doesn't work: dissolving components splits people. Tighten links (the ladder)
  instead. p_pure is a flag, not a filter (AUC 0.64 homogeneous, 0.56 exact).
- Caveat: the population needs all of a person's components in the 15% component sample. That favours people that V5
  keeps in one component, so split is understated for every version (V1..V4 components sit inside V5's).

---
# Components on V5's denominator (run 2026-12-01, commit 1f319e5)
Everything as % of V5's 46,512,912 multi-node components (15% sample), so V1..V5 and the score cut-offs share
one denominator. **Judged** = 2+ labelled nodes (1.7% of V5). **Homogeneous** = all one Affinity person;
**mixed** = 2+ Affinity persons; **exact** = homogeneous and complete; **unverifiable** = fewer than 2 labelled nodes.
**Mixed share** = mixed / judged; **exact share** = exact / judged.

## Whole versions (tune; holdout in brackets)
| version | comps | nodes | homogeneous | mixed | exact | unverifiable | mixed share | exact share |
|---|---|---|---|---|---|---|---|---|
| V1 | 6.88 | 2.96 | 0.00 | 0.00 | 0.00 | 6.88 | 29.4 (17.3) | 9.9 (13.7) |
| V2 | 30.17 | 16.96 | 0.71 | 0.47 | 0.21 | 28.99 | 40.1 (22.4) | 17.7 (23.0) |
| V3 | 30.22 | 17.80 | 0.71 | 0.49 | 0.21 | 29.02 | 40.9 (23.1) | 17.4 (22.8) |
| V4 | 37.39 | 30.36 | 0.81 | 0.80 | 0.23 | 35.77 | 49.6 (29.7) | 14.0 (19.7) |
| V5 | 100 | 100 | 0.78 | 0.92 | 0.22 | 98.31 | 54.0 (34.5) | 12.9 (18.5) |
Counts (tune): homogeneous V2 328,235 vs V5 362,210; mixed 219,308 vs 425,868. Mixed added per homogeneous added:
V3 3.8, V4 3.0 (vs previous version); V4 -> V5 loses homogeneous. Same order at 2, 3-4 and 5+ labelled nodes; the gap grows
with labelled nodes (mixed share 5+: V2 54.5, V5 79.9 tune).

## Holdout AUC of p_pure, components with 2+ labelled nodes
| | V1 | V2 | V3 | V4 | V5 | all |
|---|---|---|---|---|---|---|
| n | 803 | 195,989 | 199,679 | 261,791 | 276,386 | 934,648 |
| homogeneous | 0.565 | 0.610 | 0.621 | 0.617 | 0.663 | 0.644 |
| exact | 0.530 | 0.547 | 0.552 | 0.556 | 0.581 | 0.569 |
By labelled nodes (all versions): homogeneous 2: 0.638, 3-4: 0.653, 5+: 0.681.

## Top of V5 by p_pure vs V2
- At V2's quality (largest top of V5 with mixed share <= V2's): 84.8% of components, 55.2% of nodes (V2: 30.2%, 17.0%);
  holdout 86.2% / 57.4%. Exact share gives the same cut (85.2%).
- But it holds fewer judged components: homogeneous 0.30 vs 0.71, mixed 0.20 vs 0.47. 99.4% of its components can't
  be judged (V2: 96.1%); these are mostly TTD / ID5_UID / ST components, so their quality is unverified.
- At V2's coverage (30% of components) the top of V5 is all size-2 components with almost nothing judged.

## Reading
- V2 is cleaner than V5: it keeps 91% of V5's homogeneous components and 51% of its mixed ones (mixed share 40 vs 54
  tune, 22 vs 34 holdout). Exact share agrees (17.7 vs 12.9). V3 = V2; V4 sits between; V1 has no scale.
- Metric: mixed share (homogeneous vs mixed) is primary because mixing is the costly error; exact share also
  marks splits (cheaper) and the score barely predicts it (AUC 0.57).
- Scale: a scored V5 can match V2's quality at 85% of components, but almost all of that extra scale is in
  components Affinity can't check. V2's gains are verified; the scored V5's are an extrapolation.

## Rebased: V5's judged components = 100 (2026-12-01)
Comps = % of V5's 46.5M multi-node components (scale). Judged (2+ labelled nodes), homogeneous, mixed and net
(homogeneous - mixed) = % of V5's judged components (tune 788,078; holdout 276,386).
| version | comps (% V5) | judged | homogeneous | mixed | net | mixed share | judged (holdout) | homogeneous / mixed (holdout) |
|---|---|---|---|---|---|---|---|---|
| V1 | 6.9 | 0.3 | 0.2 | 0.1 | +0.1 | 29.4 | 0.3 | 0.2 / 0.1 |
| V2 | 30.2 | 69.5 | 41.7 | 27.8 | +13.9 | 40.1 | 70.9 | 55.1 / 15.9 |
| V3 | 30.2 | 71.0 | 42.0 | 29.0 | +13.0 | 40.9 | 72.3 | 55.6 / 16.6 |
| V4 | 37.4 | 95.3 | 48.0 | 47.2 | +0.8 | 49.6 | 94.7 | 66.6 / 28.1 |
| V5 | 100 | 100 | 46.0 | 54.0 | -8.1 | 54.0 | 100 | 65.5 / 34.5 |
| top of V5, last cut as clean as V2 (p >= 0.534) | 84.8 | ~29.5 | ~17.7 | ~11.8 | ~+5.9 | 40.0 | | |
~ = from rounded output; the next run (V5 score cut-off sweep) gives exact values.
- V2 -> V4: +50K homogeneous, +153K mixed (3 mixed per homogeneous). V4 -> V5: -16K homogeneous, +54K mixed.
- V4 beats V2 only if a mixed component costs less than ~1/3 of a homogeneous one's value.
- The 85% cut is the crossing point (the last p_homogeneous cut-off where V5's mixed share is no worse than V2's).
  It has 2.8x V2's components but ~0.4x its judged / homogeneous components.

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
