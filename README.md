# Trust, Safety and Ethics in Agentic AI-Driven Communication Systems

Code, data splits and results for the paper *Trust, Safety and Ethics in Agentic AI-Driven Communication Systems* (K. N. Mabika, M. S. Ally, M. Al-Hubaishi, Haliç University).

The study re-analyses the public **MAST-Data** corpus of LLM multi-agent execution traces. It covers:

- an evidence audit;
- a behavioural trust assessment derived from failure patterns;
- communication-level safety analysis with interaction graphs reconstructed from agent logs;
- accountability and privacy audits of the logs;
- task-disjoint detection of failure modes, with linear models and a frozen ModernBERT baseline.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Analysis scripts (Python) |
| `run_all.sh` | Runs the whole pipeline in the correct order |
| `requirements.txt` | Python package versions used |
| `colab/transformer_baseline.ipynb` | ModernBERT baseline notebook (Google Colab, T4 GPU), as run for the paper |
| `colab/metagpt_folds.csv` | Task-grouped cross-validation folds (430 MetaGPT traces, 3 repetitions × 5 folds) |
| `colab/transformer_predictions.csv` | Out-of-fold predictions of the ModernBERT baseline |
| `colab/Transformer_Baseline_Experiment_Report.docx` | Record of the Colab run |
| `results/` | All result tables (CSV), `key_numbers.json`, figures, out-of-fold predictions and the LaTeX tables used in the paper |
| `data/` | Empty; place `MAD_full_dataset.json` here (see below) |

## Data

The dataset is **not** redistributed here. Download `MAD_full_dataset.json` from Hugging Face, [mcemri/MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data), and put it in `data/`. The dataset is licensed CC BY 4.0 by its authors (Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, NeurIPS 2025 Datasets and Benchmarks).

## Reproducing the results

```bash
pip install -r requirements.txt
bash run_all.sh data/MAD_full_dataset.json
```

The full run takes about 12 minutes on two CPU cores. Random seeds are fixed in every script, and every number in the paper is generated from the files in `results/`. A complete re-run from a clean copy of this repository reproduced every table and every number reported in the paper exactly. The linear SVM's solver (liblinear) is slightly non-deterministic, so its decision scores can differ in the last digits between runs; in our re-run this changed only one bootstrap interval endpoint that is not reported in the paper, by 0.001.

`src/review_extras.py` adds three analyses requested in review: task-clustered bootstrap intervals for Magentic (`results/T_magentic_cluster_bootstrap.csv`), distinct local user names per framework, counted but never printed or stored (`results/T_privacy_usernames_by_framework.csv`), and leave-one-model-out transfer within each benchmark version (`results/T_ml_leave_one_model_out.csv`).

To re-run the transformer baseline, open `colab/transformer_baseline.ipynb` in Google Colab with a GPU runtime and upload `colab/metagpt_folds.csv` when asked. Then place the downloaded `transformer_predictions.csv` in `colab/` and run `run_all.sh` again.

## Analysis decisions

- **Deduplication:** exact-duplicate trajectories are removed, keeping the first occurrence. 1,537 of 1,638 labelled traces remain.
- **Task identifier:** a hash of the normalised task statement extracted from each trajectory. In MetaGPT, `trace_id` does not identify the task.
- **Splits:** all cross-validation is grouped by task, so no task appears in both training and test data.
- **Communication analysis:** all measures come from application-level agent logs. No network traffic, bandwidth or latency was measured.
- **Trust:** a behavioural assessment derived from annotated failure patterns (subjective logic, W = 2, base rate 0.5). It is not a measurement of trust between agents.
- **Privacy audit:** counts only. Matched strings are never printed or stored.

## Citation

If you use this code, please cite the paper **[AUTHORS: add the full reference once published]** and the MAST-Data paper.

## Licence

The code is released under the MIT License (see `LICENSE`). MAST-Data is not included and remains under its own CC BY 4.0 licence.
