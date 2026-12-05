# Experiments and evaluation

`configs/paper.json` binds the study inputs and exact S/W manifests by
SHA-256. All paths are relative to the selected project root. GPU
selection is explicit via `--device`. A completed run directory is never
overwritten.

| Experiment | Design |
| --- | --- |
| `benchmark-s` | Nested LOSO, both cohorts, 11 primary configurations |
| `benchmark-w` | 5 repeats of 5 within-recording window folds, both cohorts |
| `transfer` | BE-MSNet, ATCNet and source-selected harmonized LR in both directions |
| `ablation` | S in both cohorts: full, raw-only, single-scale, mean-only; see matched reference below |
| `strict-tdc` | Three matched seeds; representation learning excludes inner validation |
| `tdc-reference` | Representation learning includes inner validation; separately reported |
| `time-blocked` | Contiguous test blocks with 2 s purging; BE-MSNet and harmonized LR |
| `representation-control` | Fixed five subject folds, 50 epochs, full versus R18 |

Select any experiment with `--experiment`, list its jobs, and add `--run`
to execute. Use the cohort, model, seed and fold filters to run jobs in
batches. `--smoke` saves reduced-epoch runs separately; they are not accepted
for benchmark scoring.
Frozen transfer selects on source data only; scoring attaches target
labels after predictions have been saved.

### Unified primary spectral LR

`benchmark-s`, `benchmark-w` and `transfer` include `Harmonized-LR` by default;
the CLI alias `LR` selects this recipe. Use seed 0: there are 31 and 50 S
jobs, 25 W jobs per cohort, and one transfer job per direction. Use these
three experiments for the main tables.

For each C3/Cz/C4 channel-window, subtract its temporal mean, multiply by
float32 symmetric Hann(512), compute squared rFFT magnitude and normalize by
all nonnegative bins (including DC and Nyquist, floor 1e-12). Sum half-open
bands [1,4), [4,8), [8,13), [13,30), [30,40) Hz, then take
log10(max(relative power, 1e-12)). Features are band-major/channel-minor,
float32, and are cast to float64 at the estimator boundary. No global signal
scalar is fitted. Each training role fits its own per-feature StandardScaler
and balanced L2 logistic regression (lbfgs, max_iter=5000, tol=1e-8,
random_state=0); convergence warnings or reaching the iteration cap fail.

Choose C from 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100 by validation subject-mean
probabilities: bAcc at 0.5, then AUC, then smaller C (tie tolerance 1e-12).
S uses the original five inner subject folds. W uses the next test-manifest
fold for validation and the remaining three folds for selection training;
it then refits on all four non-test folds. Transfer selects with the source's
first-outer-fold inner manifest, then refits on every source subject. The
target is never used to fit scaling or choose C.

### Validate and score

```sh
python scripts/validate_models.py --runs outputs/benchmark-s/ds002778/S/BE-MSNet --device cuda
python scripts/collect_predictions.py --runs outputs/benchmark-s --experiment benchmark-s --output outputs/s-predictions.csv
python scripts/analyze.py --predictions outputs/s-predictions.csv --output outputs/s-statistics
```

The collector checks saved file hashes, exact job coverage and the held-out
window indices from the study splits. For a single model or cohort, point
`--runs` at that subset and specify the matching `--model` and/or `--cohort`.
`--allow-partial` is for exploratory analysis only. Directly analyzing an
arbitrary CSV does not check it against the study plan.

Verify checkpoints from your own runs using the same fitting device and
software versions. The validator checks maximum absolute prediction error
against 1e-7. The example verifies PyTorch state-only checkpoints. To verify
locally created joblib models, also pass `--trust-sklearn`. Do not load
checkpoints from an untrusted source.
Each run records its software versions and device, alongside checksums and
test indices, in `run.json`.

The default bootstrap seed is 20260930 for the primary S/W/transfer
comparisons (including harmonized LR), matched ablation and representation
control. The time-blocked analysis uses 20261018. Subjects are sampled
within diagnoses, with the same resample used for paired predictions and
across W folds. Models are matched by subject and seed ensembles average
probabilities before calculating AUC or bAcc. The fixed threshold is 0.5.
The analysis also reports fixed-bin calibration for S and transfer. With
both cohorts' complete five-seed BE-MSNet and FBCNet S predictions it
computes the paired difference-of-differences using 10000 resamples and
independent cohort streams from seed 20261023.

For the demographic-only LOSO sensitivity, supply the public dataset
metadata with `participant_id`, `age` and `sex` or `gender`:

```sh
python scripts/demographics.py --manifest data/splits/ds002778/s_outer.csv --metadata data/raw/ds002778/participants.tsv --sex-column gender --output outputs/demographics-778.json
python scripts/demographics.py --manifest data/splits/ds003490/s_outer.csv --metadata data/raw/ds003490/participants.tsv --sex-column sex --output outputs/demographics-490.json
```

## Matched component comparison

The reference uses seeds 11, 22 and 33 from the full BE-MSNet S fit in each
cohort, not the five-seed ensemble. If those runs already exist, execute only
the three removal variants by passing `--variant raw_only`, `--variant single_scale`
or `--variant mean_only` to the `ablation` experiment. Then collect and score:

```sh
python scripts/collect_predictions.py --runs outputs/ablation --experiment ablation --full-reference-runs outputs/benchmark-s --output outputs/ablation-predictions.csv
python scripts/analyze.py --predictions outputs/ablation-predictions.csv --output outputs/ablation-statistics
```

The collector uses saved run directories created by `scripts/reproduce.py`.
It checks the complete matched job set, the input and output hashes, and the
held-out window indices. With `--full-reference-runs`, any full-model runs
inside the ablation directory are not used; the CSV records the source fit
experiment. The analysis averages subject probabilities across the matched
seeds and reports removal minus full with paired subject-level intervals.
To fit all four variants from scratch using the same S recipe, run `ablation`
without a variant filter and omit `--full-reference-runs` when collecting.
The published three-seed estimates and intervals are in
[ablation.json](../src/pd_eeg/analysis/data/ablation.json).

## Matched TDCNet comparison

Use saved run directories for the same cohort and protocol:

```sh
python scripts/compare_tdc.py --cohort ds002778 --protocol S --tdc-runs outputs/strict-tdc/ds002778/S/TDCNet --be-msnet-runs outputs/benchmark-s/ds002778/S/BE-MSNet --output outputs/matched-tdc-778-s.json
```

Add `--reference-runs outputs/tdc-reference/ds002778/S/TDCNet-reference` to
include TDCNet†. Each arm must have every test job for seeds 11, 22 and 33.
The strict arm fits a new outer representation after selecting `C`;
TDCNet† reuses the outer representation fitted before selection.
Seeds 44 and 55 in the benchmark directories are not used. The command
checks that all three seeds use the same held-out windows across models.
It averages probabilities across seeds at each window before averaging
within subjects. It reports strict TDCNet minus each comparator, using
2000 paired, class-stratified subject resamples (seed 20260930) and fixed
threshold 0.5.
W uses the same resampled subjects in all 25 test folds.

The manuscript's matched TDCNet analysis uses the original ds002778 BE-MSNet
predictions. Running the command with a newly trained comparator yields a
new matched analysis, not those fixed estimates.

### Compatibility

`harmonized-lr` retains the S/transfer-only analysis with bootstrap seed
20261018. `legacy-spectral-lr` retains the cohort-specific LR recipe
(`Spectral-LR`, alias `Legacy-LR`). Neither entry generates the main-table
statistics for the current manuscript.
