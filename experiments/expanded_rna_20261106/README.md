# ML4FG expanded RNA rerun code

See DATA_STATUS.md for verified execution and access limitations. This archive contains code, not completed model results. The live notebook already has jobs running; do not start duplicate workers.

Original repository commit: 4b3b46034e97e671c1f332cc57acfa5abe7226c2.

The original two notebooks have saved outputs removed. run_baselines.py executes their selected scientific cells into fresh output folders. run_brisc.py creates the completed exploratory workflow; 03_brisc_exploratory.ipynb is a readable companion. Brisc's joint PCA does not replace train-only PCA in the classification benchmark.

For recovery in a fresh Colab GPU runtime, mount Drive, unpack this archive into /content/ml4fg_code and install dependencies with setup_env.py. Also install remotezip in /content/ml4fg_env for the Japanese reader. TranscriptFormer uses its own /content/tf_venv with transcriptformer==0.6.1. Both environments must pass CUDA checks. Scripts assume /content and the existing notebook configuration.

Run run_baselines.py --model scgpt --run-root <fresh-root> first, then --model tf with the same root. Scientific input caches and checkpoints can be reused, but validate row identities and do not mix outputs from different cohort definitions. Running the same root may reuse source embeddings; use a new root to force a fresh rerun.

prepare_cima.py takes a fully downloaded CIMA RNA H5AD and an output H5AD. prepare_japanese.py takes Japanese_catalog_RNA_manifest.json and an output H5AD, with --cap 300 --workers 3. It streams sample TARs from the outer archive and resumes validated donor subsets next to the output.

Once source baselines and an external raw-count subset are complete, run run_cima_scgpt.py or run_cima_tf.py with arguments <run-root> <external-counts.h5ad> <dataset>, where dataset is CIMA or Japanese_catalog. Run GPU jobs sequentially. External classifiers use source training/validation donors only, with target labels used for evaluation.

No OASIS RNA is included. It requires approved controlled access and a separate validated RNA/annotation loader. Do not use its EGA genotype data in RNA encoders.

All Python files compile. Only the runtime stages in DATA_STATUS.md have been verified; the full expanded benchmark remains in progress.
