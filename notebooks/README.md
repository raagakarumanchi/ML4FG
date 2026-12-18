# Running the experiments

If you want to inspect the results without training a model, run `python3 scripts/summarize.py` from the repository root. For training, start each notebook in a fresh runtime with internet access. Keep counts, donor assignments, embeddings and predictions in private storage.

## 1. Start with the atlas benchmark

[scGPT and PCA](../01_scgpt_frozen_baseline.ipynb) · [Open in Colab](https://colab.research.google.com/github/raagakarumanchi/ML4FG/blob/main/01_scgpt_frozen_baseline.ipynb)

Choose a GPU runtime. The setup cells install the Python packages and download the human scGPT checkpoint. Allow Drive access if you want the results to persist. Both atlas notebooks pin the CELLxGENE Census release to `2025-11-08` so that the cell identifiers line up.

1. Set `QUICK = True` before running the configuration cell for a small test. For the full benchmark, start a fresh session with `QUICK = False`.
2. Run the cells in order. Record the output folder printed during setup. With Drive mounted, the default is `/content/drive/MyDrive/ML4FG/scgpt_baseline/quick` or `/content/drive/MyDrive/ML4FG/scgpt_baseline/full`.
3. Check the counts for a full run. The retained cohort contains 981 OneK1K donors and 619 AIDA donors across 19 labels. The held-out test splits contain 44,100 OneK1K cells and 55,618 AIDA cells.

[TranscriptFormer](../02_transcriptformer_frozen_baseline.ipynb) · [Open in Colab](https://colab.research.google.com/github/raagakarumanchi/ML4FG/blob/main/02_transcriptformer_frozen_baseline.ipynb)

Use a new GPU runtime, preferably an L4 or A100. Match the first notebook's `QUICK` setting. The setup cell should report that it found the scGPT run. If needed, set `SCGPT_RUN_DIR` to the folder printed by the first notebook. Comparative scoring uses `data/splits.csv`, `embeddings/scgpt_cls_embeddings.npy` and `results/predictions.csv.gz`. The training-dataset supplement after Section 12 is optional.

## 2. Choose a follow-up experiment

### Thai B-cell annotation

Use a fresh Kaggle GPU session for either experiment. Both use four B-cell subtype labels, which are more specific than the broad atlas labels in notebook 01.

- [B-cell visualization](thai_b_cells.ipynb) uses 20 labeled Thai training donors, 18 held-out Thai donors and up to 1,200 tokens per cell. Open the [figure and scores](../results/thai/) to see the held-out results.
- [Support sweep](thai_support_sweep.ipynb) varies the number of labeled Thai donors in training. This earlier experiment uses 0, 1, 5 and 20 donors and up to 256 tokens per cell. The output table separates the Thai test set from the full test set of 178 donors. The later 0, 5, 10 and 20 donor experiment used a different protocol.

| Input | How to provide it |
|---|---|
| B-cell metadata | Attach `b4_evaluation_obs.parquet` or set `AIDA_OBS_PATH`. Required columns are `observation_joinid`, `donor_id`, `author_cell_type`, `population` and `split`. |
| Training donors | Attach `support_donor_draws.json` or set `AIDA_DRAWS_PATH`. Each draw maps a string key to an ordered list of Thai training donor IDs. |
| Expression counts | Attach `aida_v2.h5ad`, set `AIDA_COUNTS_PATH` or let the notebook download the matching CELLxGENE file. |
| scGPT checkpoint | Set `SCGPT_CHECKPOINT` to the directory containing `args.json`, `vocab.json` and `best_model.pt`, or allow the notebook to download them. |

The first two inputs are specific to the project and are excluded from this repository. The notebooks check donor separation and sample sizes before fitting the models.

### Lupus case classification

[Matched scGPT experiments](lupus_classification.ipynb) · [Open in Colab](https://colab.research.google.com/github/raagakarumanchi/ML4FG/blob/main/notebooks/lupus_classification.ipynb)

Use a Colab GPU runtime. In the configuration cell, set `BASELINE` to the original prepared lupus folder, `ORIGINAL_MODEL` to the human scGPT checkpoint and `OUTPUT_ROOT` to a private output folder. The input validation function lists the required files under `data/`, `results/` and `embeddings/`. These include the selected monocytes, split assignments, support draws, reference predictions and embedding metadata. They are separate from the atlas cache.

This notebook starts from a prepared study cohort. For the matched comparison, use up to 24 classical monocytes per donor and 256 tokens per cell. The [saved results](../results/lupus/) cover 0 and 20 labeled support donors. The final download contains aggregate tables. Keep individual predictions and checkpoints private.

### COVID-19 cell annotation

[Cross-cartridge experiments](covid_cell_annotation.ipynb) · [Open in Colab](https://colab.research.google.com/github/raagakarumanchi/ML4FG/blob/main/notebooks/covid_cell_annotation.ipynb)

Choose a GPU and run the cells in order. The notebook downloads the COVID-19 data from GEO. It also needs the full atlas run for the two methods that use AIDA.

- **Colab.** Point `SCGPT_RUN_DIR` to notebook 01's full output folder. It must contain `data/splits.csv`, `data/counts_subset.h5ad` and `embeddings/scgpt_cls_embeddings.npy`.
- **Kaggle.** Attach the split table as `scgpt_splits.csv` beside `scgpt_cls_embeddings.npy` and attach a single matching counts file named `counts_subset.h5ad`.

Keep `QUICK = False` to preserve clustering. Set `TRIAL = True` for a short test or `TRIAL = False` for the full 100 runs. Use a fresh `WORK_DIR` when changing inputs. Completed runs are reused. The full workflow writes `results/ft_runs.csv` and `results/ft_per_class_all.csv` under that directory.

## Datasets and access

| Study | Source | Use in this project |
|---|---|---|
| OneK1K | [Study website](https://onek1k.org/about) · [Census](https://cellxgene.cziscience.com/census) | Reference atlas |
| Asian Immune Diversity Atlas | [Phase 1 Data Freeze v2](https://prabhakarlab.github.io/AIDA.html) | Population comparisons and immune-cell subtypes |
| Perez et al. | [GSE174188](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174188) · [Paper](https://doi.org/10.1126/science.abf1970) | Lupus status |
| Chattopadhyay et al. | [GSE201088](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE201088) | Cell annotation in the Indian COVID-19 cohort |

Follow each provider's access terms. Public source data alone do not recreate the exact prepared inputs for the Thai and lupus experiments. The [aggregate tables](../results/README.md) are available without those inputs.
