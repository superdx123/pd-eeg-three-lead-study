# Three-lead Parkinson's disease EEG benchmark

This repository accompanies a study of Parkinson's disease classification
from three-lead resting-state EEG. It compares classifiers on C3, Cz, and C4
signals extracted from multichannel recordings in [ds002778][ds778] and
[ds003490][ds490] (eyes-open rest). The code covers three distinct settings:

- **S:** leave one subject out; pool the held-out subject scores.
- **W:** leave out windows from the same recordings; score subjects within
  each test fold and average the 25 fold scores.
- **Frozen transfer:** fit and select on the source cohort, then score the
  other cohort without first adapting the model.

## Install

From the repository root, use Python 3.10–3.12 in a fresh, activated virtual
environment. For CPU:

```sh
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m unittest discover -s tests -v
```

For CUDA 12.1, use the PyTorch `cu121` wheel index instead of `cpu`.
CI exercises Python 3.12 on Linux and Windows. Use the source checkout
or source distribution to access the scripts and configs.

## Run

Download [benchmark-inputs-v1.0.0.zip][inputs] to the repository root and
install it. The archive contains the fixed study windows and splits. The
installer verifies its SHA-256 and the contents of each file.

```sh
python scripts/install_inputs.py benchmark-inputs-v1.0.0.zip
python scripts/reproduce.py --experiment benchmark-s --cohort ds002778 --model BE-MSNet --seed 11 --fold 1
```

The second command lists one job. Add `--run --device cuda` to train it.
For the deterministic spectral LR in the manuscript, use `--model LR --seed 0`.
Its 15 features and tuning rules are the same in both cohorts and all three
settings. See [experiment commands](docs/experiments.md) for collection and
scoring and [data preparation](docs/data.md) for the input manifests.

## Check the reference results

| Cohort | BE-MSNet S AUC | S bAcc | W AUC | W bAcc |
| --- | ---: | ---: | ---: | ---: |
| ds002778 | 0.8458 | 0.7417 | 0.9913 | 0.9378 |
| ds003490 (eyes open) | 0.7248 | 0.7000 | 0.9265 | 0.8488 |

Regenerate the figures from the distributed aggregate estimates, without
training or downloading EEG:

```sh
python scripts/plot_figures.py --output outputs/figures --formats pdf svg
```

The repository includes recipes and aggregate estimates, not the original
checkpoints or individual predictions. To verify a new run, use the
checkpoint and prediction checks described in the experiment guide. Exact
reuse of the ds002778 inputs starts from the prepared windows.

## Cite and reuse

Cite the [software version](CITATION.cff) and both OpenNeuro datasets.
The code uses the [MIT license](LICENSE). See [NOTICE](NOTICE.md) for
third-party software and model references.

[ds778]: https://doi.org/10.18112/openneuro.ds002778.v1.0.5
[ds490]: https://doi.org/10.18112/openneuro.ds003490.v1.1.0
[inputs]: https://github.com/superdx123/pd-eeg-three-lead-study/releases/download/v1.0.0/benchmark-inputs-v1.0.0.zip
