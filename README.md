# HST-RefNet

Implementation and pretrained checkpoints accompanying [A Hierarchical Spatio-Temporal Refinement Network with residual temporal convolutional networks and closed-form calibration for national-scale short-term load forecasting](https://doi.org/10.1016/j.compeleceng.2026.111567), *Computers and Electrical Engineering*, 141, 111567, 2027.

## Introduction

HST-RefNet combines two temporal convolutional forecasting stages with a closed-form random-feature calibrator for national-scale short-term electricity-load forecasting. The supplied NTDC/NASA POWER windows use 48 historical hours, six forecast horizons, and a six-hour stride.

## Overall architecture

![Architecture from the paper](figures/architecture.png)

The implementation preserves the supplied training procedure. The first TCN fits load targets. Its training errors determine sample weights for the second TCN, which also fits load targets. The calibrator combines the historical load window with both TCN outputs and estimates output weights in closed form. Model components are in [models/hst_refnet.py](models/hst_refnet.py).

## Installation

Create and activate the main environment, then install the dependencies from the repository root.

~~~bash
conda create -n hst-refnet python=3.12 -y
conda activate hst-refnet
pip install -r requirements.txt
~~~

The TCN checkpoints use TensorFlow 2.12. Create its environment once, then return to the main environment.

~~~bash
conda create -n hst-refnet-tf python=3.10 -y
conda activate hst-refnet-tf
pip install -r requirements-tf.txt
conda activate hst-refnet
~~~

The reproduction command finds the hst-refnet-tf Conda environment automatically. Observed package versions are recorded under [environment](environment).

## Data and pretrained models

The **data/** folder contains normalized chronological train, validation, and test arrays and scaling_stats.json. Weather arrays retain masked cells outside the country. Sequence baselines average weather fields with nanmean before sanitizing missing values. The TCN stages flatten weather grids and concatenate historical load.

**Experiments/HST-RefNet/** contains both TCN checkpoints and configurations. **checkpoints/calibrator/** contains fitted random-feature and output weights. **comparison_models/** contains checkpoints, configurations, and expected inference arrays for 14 comparison settings. These include S-Mamba, TimeXer, iTransformer, recurrent, convolutional, and decomposition models. LM denotes load plus meteorology and LO denotes load only. S-Mamba and TimeXer use the supplied validation-selected continuation checkpoints.

Datasets and trained checkpoints are distributed as versioned [release artifacts](https://github.com/L-A-Sandhu/HST-RefNet/releases/tag/v1.0.0). The training, prediction, and reproduction commands download and restore them automatically when required. For private repository access, install GitHub CLI and run gh auth login first. Download checksums are recorded in release_artifacts.json.

## Reproduce all included results

After installation, run one command from the repository root.

~~~bash
conda activate hst-refnet
python reproduce.py
~~~

The runner uses hst-refnet for PyTorch/Keras 3 and finds hst-refnet-tf for TensorFlow 2.12. Other environment paths can also be supplied.

~~~bash
python reproduce.py --tf-python /path/to/tensorflow-env/bin/python --torch-python /path/to/torch-env/bin/python
~~~

The command loads the proposed model and every included comparison checkpoint, runs test inference, checks the forecasts, and generates metric tables, stage-ablation results, horizon plots, forecast traces, and paired statistical tests. It stops on a failed step and records the log. It does not retrain comparison models.

Every result table is calculated from checkpoint predictions. The metric and statistical conventions are recorded in outputs/results_manifest.json. Normalized errors use the per-horizon evaluation mean absolute load, following the supplied implementation. The main comparison averages the six horizon-specific metric values.

## Train the proposed model from scratch

~~~bash
conda activate hst-refnet-tf
python train.py --output training_runs/HST-RefNet
~~~

This initializes both TCN stages, trains using the supplied fixed configurations, selects their checkpoints by validation loss, and fits the calibrator on training data. Weather windows stream in batches. The default budget is 1000 epochs per stage with patience 10. Options include --epochs, --patience, --batch-size, and --seed. The output folder must be empty, protecting supplied checkpoints. Training checkpoints are saved in the specified output folder.

~~~bash
conda activate hst-refnet-tf
python predict.py --checkpoint-dir training_runs/HST-RefNet
~~~

Omit --checkpoint-dir for inference from the included proposed-model checkpoints. Comparison-model inference is provided through reproduce.py. No baseline-training command is required.

## Outputs

| Path | Content |
|---|---|
| outputs/tables/average_metrics.csv | Six-metric comparison averaged over six horizons |
| outputs/tables/per_horizon.csv | Per-model, per-horizon metrics |
| outputs/tables/stage_ablation.csv | Both TCN outputs and the complete model |
| outputs/tables/*.tex | Tables generated from the same numeric results |
| outputs/figures/ | Horizon curves, forecast trace, and significance panels in PDF and PNG |
| outputs/tables/wilcoxon_holm.csv | Computed and Holm-adjusted p-values |
| outputs/run_report.json | End-to-end execution status |
| generated/predictions/ | Regenerated comparison-model predictions |
| verification/ | Proposed-model inference and checks |

## Repository structure

~~~text
models/                 Proposed model components
src/                    Comparison and checkpoint compatibility definitions
configs/                Fixed proposed-model hyperparameters
data/                   Chronological forecasting windows
Experiments/            TCN checkpoints and intermediate reference arrays
checkpoints/            Fitted calibrator
comparison_models/      Comparison checkpoints and configurations
verification/           Checkpoint inference implementations
scripts/                Result generation
figures/                Paper architecture diagram
train.py                Proposed-model scratch training
predict.py              Proposed-model inference
reproduce.py            One-command full inference and reporting
~~~

## Citation

See [CITATION.bib](CITATION.bib).

~~~bibtex
@article{haq2027hstrefnet,
  title={A Hierarchical Spatio-Temporal Refinement Network with residual temporal convolutional networks and closed-form calibration for national-scale short-term load forecasting},
  author={Haq, Izaz Ul and Liu, Fang and Sidorov, Denis and Huang, Suzhen and Aslam, Laeeq},
  journal={Computers and Electrical Engineering},
  volume={141},
  pages={111567},
  year={2027},
  doi={10.1016/j.compeleceng.2026.111567}
}
~~~

## Acknowledgement

The presentation follows the architecture, usage, results, and citation organization of the [official iTransformer repository](https://github.com/thuml/iTransformer). Comparison definitions retain the research implementations used with the supplied checkpoints. Their inclusion does not imply that every implementation is an unmodified upstream release.

## Check artifact integrity

~~~bash
python scripts/check_artifacts.py
python scripts/check_artifacts.py --full
~~~

The first command verifies trained-state hashes and data-file sizes. The second also verifies every data-array hash against artifact_manifest.json.

## Comparison-model inference only

~~~bash
conda run -n hst-refnet-tf python verification/infer_comparisons.py --backend keras
conda run -n hst-refnet python verification/infer_comparisons.py --backend torch
conda run -n hst-refnet python verification/infer_lstm_keras3.py
~~~
