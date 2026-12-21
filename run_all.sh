#!/usr/bin/env bash
# Reproduce every result in the paper. Usage: bash run_all.sh path/to/MAD_full_dataset.json
set -euo pipefail
DATA=${1:-data/MAD_full_dataset.json}
mkdir -p results
python src/parse.py "$DATA" results      # one record per trace, parsed messages, task identifiers
python src/stats.py                      # evidence audit, co-occurrence, length, task-matched comparisons
python src/dup_detail.py                 # label consistency of duplicated traces, by configuration
python src/network.py                    # interaction graphs and communication overhead
python src/sensitivity.py                # matched comparison without the duplicated stratum
python src/ml.py                         # detection experiments (about 10 minutes on 2 CPU cores)
python src/supp_extra.py                 # all 52 length comparisons and 21 framework pairs
python src/trust_safety.py               # behavioural trust assessment and safety indicators
python src/ethics.py                     # accountability and privacy audits (counts only)
python src/review_extras.py              # review: Magentic clustered bootstrap, user names per framework, leave-one-model-out
python src/export_folds.py               # writes colab/metagpt_folds.csv (used by the transformer notebook)
python src/ingest_transformer.py colab/transformer_predictions.csv   # adds the ModernBERT baseline
python src/summary_repmean.py            # one aggregation for all detectors (mean of 3 repetitions)
python src/aggregation_check.py          # Supplementary Table S11
python src/figures.py
python src/make_tables.py                # LaTeX tables and number macros in results/latex_tables
echo "Done. Results are in results/."
