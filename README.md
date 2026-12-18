# ML4FG · Immune Cell Annotation Across Cohorts

We built ML4FG to test how well a model trained on one group of people can identify immune cell types in another. We compared scGPT and TranscriptFormer using **330,681 cells from 1,600 donors** in OneK1K and the Asian Immune Diversity Atlas (AIDA).

Fine-tuning scGPT helped distinguish cell types in the COVID-19 cohort. For lupus classification, a simple classifier trained on frozen scGPT features performed just as well in our matched comparisons.

### Explore the results

[Open the scGPT notebook in Colab](https://colab.research.google.com/github/raagakarumanchi/ML4FG/blob/main/01_scgpt_frozen_baseline.ipynb) · [Browse the results](results/README.md) · [View the notebook guide](notebooks/README.md)

[![Reference B-cell subtypes and four models’ predictions for 18 held-out Thai donors](results/thai/aida_bcell_umap_1200_5panel_thai18_heldout_pred.png)](results/thai/aida_bcell_umap_1200_5panel_thai18_heldout_pred.png)

*We held out 18 Thai donors for testing. Each dot represents one B cell. The first panel shows the reference subtypes. The other four show the subtypes each model predicted.*

## Getting Started

To check the saved results, run these commands with Python 3.9 or later. You don't need a GPU or any additional packages.

```bash
git clone https://github.com/raagakarumanchi/ML4FG.git
cd ML4FG
python3 scripts/summarize.py
```

To run the models, start with the [scGPT baseline](01_scgpt_frozen_baseline.ipynb) in Google Colab. Choose a GPU runtime and set `QUICK = True` in the first configuration cell for a smaller run. The [setup guide](notebooks/README.md) lists the inputs for each experiment.

## About the Project

- **Cell types across cohorts.** We compared [scGPT and principal component analysis](01_scgpt_frozen_baseline.ipynb) with [TranscriptFormer](02_transcriptformer_frozen_baseline.ipynb) on the same donor splits. TranscriptFormer with 10 nearest neighbors achieved the highest mean macro-F1 across six AIDA populations (0.838).
- **Thai donors.** We tested whether [fine-tuning scGPT](notebooks/thai_b_cells.ipynb) helped distinguish four B-cell subtypes and varied [how many Thai donors supplied training labels](notebooks/thai_support_sweep.ipynb).
- **Lupus.** We used classical monocytes to [classify lupus status](notebooks/lupus_classification.ipynb) in 20 held-out donors. We compared three ways to fine-tune scGPT with a classifier trained on frozen features.
- **COVID-19.** We [trained on one cartridge and tested on the other](notebooks/covid_cell_annotation.ipynb). Low-rank adaptation (LoRA) improved macro-F1 over frozen scGPT in all 20 paired comparisons using COVID-19 training cells alone.

The [datasets and access guide](notebooks/README.md#datasets-and-access) explains which experiments need separately prepared inputs.

## Team

Raagavalli Karumanchi, Saksham Bhutani and Ananya Chavadhal

Machine Learning for Functional Genomics · Columbia University
