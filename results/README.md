# Results

Run `python3 scripts/summarize.py` from the repository root to recalculate these summaries from the saved tables. Macro-F1 averages the F1 scores across the classes being evaluated. The experiments use different labels and test sets, so compare methods within an experiment.

## OneK1K to AIDA

[Population scores](atlas/population_scores.csv) · [Atlas notebook](../02_transcriptformer_frozen_baseline.ipynb)

We trained the classifier on OneK1K and tested it on AIDA. These are the mean macro-F1 scores across six AIDA populations in setting B.

| Features | Logistic regression | 10 nearest neighbors |
|---|---:|---:|
| scGPT | 0.672 | 0.591 |
| TF-Sapiens | 0.761 | 0.838 |
| Principal components | 0.826 | — |

The CSV preserves the rounded per-population scores saved in the TranscriptFormer notebook. We weight each population equally, including Singaporean Indian donors. We report the India site separately because only three classes retained harmonized labels. Pooling all test cells or including the seventh population changes the score.

Setting A trains and tests within OneK1K. Setting C trains and tests within AIDA. Setting D holds out one AIDA population at a time. All use disjoint training and test donors. These comparisons combine differences in cohorts, assays and annotations.

## Thai B-cell subtypes

[UMAP figure](thai/aida_bcell_umap_1200_5panel_thai18_heldout_pred.png) · [Scores by subtype](thai/aida_bcell_umap_1200_5panel_thai18_heldout_summary.csv)

The figure shows the 1,200-token experiment with 20 labeled Thai training donors and 18 separate test donors. The first panel uses reference labels. The next four use predicted labels. The first two panels share coordinates because fitting logistic regression leaves the frozen embedding unchanged. In this run, macro-F1 was 0.805 for frozen scGPT with logistic regression and 0.832 for attention LoRA. The [visualization notebook](../notebooks/thai_b_cells.ipynb) uses a different training schedule from the [support sweep](../notebooks/thai_support_sweep.ipynb).

## Donor-level lupus classification

[Scores by draw](lupus/metrics_by_draw.csv) · [Means](lupus/metrics_summary.csv) · [Paired differences](lupus/paired_donor_deltas.csv) · [Selected checkpoints](lupus/selected_checkpoints.csv)

We tested on the same 10 cases and 10 controls throughout. The fitted logistic classifier and each of the three encoder updates had the same mean scores at the two available support levels. At zero support, macro-F1 was 0.850 and AUROC was 0.980. At 20 support donors, the three draws averaged 0.883 and 0.973, respectively. Seven of the 12 adapter fits selected the initial checkpoint.

Use `target_query` for the 20 held-out donors and `source_test` for the separate eight-donor source test. Draw −1 denotes the source-only fit. The classification threshold was 0.50. The paired intervals resample donors within diagnosis. The sample size limits conclusions about equivalence.

The [classifier comparison](lupus/frozen_probe_comparison.png) and [AUROC by draw](lupus/fixed_head_auroc_by_draw.csv) also examine classifier training and input size. Some of those comparisons change more than one setting.

## COVID-19 cell annotation

[100 runs](covid/runs.csv) · [Per-class F1 with all training labels](covid/all_labels_f1.csv) · [Cell counts by cartridge](covid/cell_counts.csv)

The notebook retained 15,843 cells after filtering and sampling. Of these, 12,737 belonged to the five classes used for adaptation. We trained on B3 and tested on B7, then reversed the direction. The table compares methods that used only the COVID-19 cohort.

| Training labels per class | B3 → B7 frozen | B3 → B7 LoRA | B7 → B3 frozen | B7 → B3 LoRA |
|---|---:|---:|---:|---:|
| 10 | 0.595 | 0.719 | 0.701 | 0.777 |
| 50 | 0.659 | 0.738 | 0.676 | 0.806 |
| 200 | 0.715 | 0.742 | 0.818 | 0.889 |
| All | 0.749 | 0.752 | 0.858 | 0.916 |

The run table preserves the three-decimal macro-F1 values printed in the executed notebook. Each numeric budget has three draws per direction, with equal numbers of validation and training cells per class. The full-data condition uses one 85/15 split per direction. That gives 20 paired settings per method. The mean paired improvement was 0.079. The test cartridges are reused, so the draws are dependent.

These runs use labeled target cells. The separate zero-label experiment with two reference cohorts and the original atlas scVI run are outside this release.
