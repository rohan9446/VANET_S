# vanet-federated-nextgen

Code and results for **"RSU-Aware Federated Learning for V2X Misbehavior Detection on VeReMi NextGen"** (Journal of Data Science and Intelligent Systems, JDSIS-12314, revised version). The code of the first submission is kept under the tag `v1.3-submission`.

The VeReMi NextGen data are not redistributed here. They are available from the dataset authors: https://github.com/VeReMi-dataset/VeReMi-NextGen (Zenodo record 19665762).

## Contents

| Path | Contents |
|---|---|
| `code/local_reduce.py` | Stage 1: one row per message from the multi-receiver logs, with RSU-local reception records (Sections 3.1 and 4.1) |
| `code/stage2_build.py` | Stage 2: fit/tune cut, in-area and new-area hold-outs, features, virtual RSU grid, training clients, sampling, weights, B1 routing, LSTM windows (Sections 4.1–4.4) |
| `code/s3lib.py`, `code/stage3_trees.py` | B1–B4, pipeline ablation, receiver availability, client partitions, cross-scenario and leave-one-attack-out tests, permutation importance (Sections 4.5, 4.7.1, 5.2 and 5.6) |
| `code/stage3_fl.py`, `code/run_fl150.py`, `code/run_x8_lstm150.py` | B2-nn, FedAvg, FedProx and B5 (Flower FedXgbBagging), with the 150-round runs (Sections 4.7.2 and 4.7.3) |
| `code/stage3_multiclass.py` | Three- and six-class attack classification (Section 4.8) |
| `code/stage4_report.py` | Metrics, paired vehicle-level bootstrap intervals, learning communication and timing (Section 4.9) |
| `code/fallback_share.py`, `code/fedprox_selection.py` | B1 fallback share; FedProx μ selected on the tune set |
| `code/figure1.py`, `code/figures.py` | Figure 1; Figures 3–6 |
| `configs/` | Hyperparameters selected on the tune set: XGBoost depth and number of trees per scenario (`hparams/`, including the leave-one-attack-out selections) and for the multi-class schemes (`hparams_mc/`) |
| `results/` | Result tables behind the manuscript (see below) |
| `requirements.txt` | Python 3.11 package versions used for the runs |

## Running

Seeds 0–4; scenarios `highway_2`, `highway_7`, `urban_2`, `urban_7`; radii R = 300 m and 500 m. All commands run from `code/`.

```bash
python local_reduce.py --raw <VeReMi NextGen zip folder> --out stage1 --resume
python stage2_build.py --in stage1 --out stage2
python stage2_build.py --in stage1 --out stage2 --windows-only

python stage3_trees.py --stage2 stage2 --out results_v111 --exp hparams X7 X3 X2 X5 X6 X9
python stage3_fl.py --stage2 stage2 --out results_v111 --exp X8 B5 --threads 8
python run_fl150.py          # 150-round federated MLP runs  -> results_fl150
python run_x8_lstm150.py     # 150-round federated LSTM runs -> results_x8_lstm150
python stage3_multiclass.py --stage2 stage2 --out results_mc --exp hparams_mc mc filecheck --threads 8

python stage4_report.py --stage2 stage2 --out report
python fallback_share.py --stage2 stage2 --report report --out fallback
python fedprox_selection.py --report report --out fedprox
python figure1.py figures 84
python figures.py --report report --stage2 stage2 --out figures
```

To reuse the selected hyperparameters instead of selecting them again, copy `configs/hparams/` to `results_v111/hparams/` and `configs/hparams_mc/` to `results_mc/hparams_mc/` before the Stage 3 runs.

## Where each table and figure comes from

| Manuscript | File in `results/` |
|---|---|
| Table 1 | `message_counts.csv`, `client_counts.csv` |
| Table 4 | `report/tables/X7_new_area.csv` (in-area results: `X7_in_area.csv`) |
| Table 5 | `report/tables/X2_new_area.csv` |
| Table 6 | `report/tables/X8_new_area.csv`, `B5_new_area.csv`, `X7_new_area.csv`; μ selection: `fedprox_selection.csv` |
| Table 7 | `report/tables/X13_classification.csv`, `X13_classification_intervals.csv`, `X13_per_class.csv` |
| Table 8 | `report/tables/X13_confusion.csv` |
| Table 9 | `report/costs.csv` |
| Table 10 | `report/tables/X6_new_area.csv` |
| Table 11 | `report/tables/X5_new_area.csv` |
| Table 12 | `report/tables/X9_loao.csv` |
| Figure 4 | `report/tables/X3_permutation.csv` |
| Figure 5 | `report/figdata/learning_curves.csv`, `report/tables/all_metrics_long.csv` |
| Figure 6 | `report/tables/X7_per_attack.csv` |
| Paired comparisons in the text | `report/paired/` |
| FedProx loss terms (Section 5.3) | `report/figdata/fedprox_diagnostics.csv` |
| Cross-scenario transfer (Section 5.6) | `report/tables/X9_cross.csv` |
| B1 fallback share (Section 4.5) | `fallback_share_summary.csv` |
| Training time per run, scoring time per message | `report/costs.csv` (`train_seconds`, `inference_us_per_message`) |
| Training clients and their training messages per scenario, radius and seed | `client_counts.csv` |

Figure 2 is a diagram of the dataset's log structure; Figure 3 is drawn from the stage-2 tables.
