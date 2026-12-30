# Revision experiments

`hms_revision_experiments.py` contains the additional experiments carried out in response to
peer review. It is the published pipeline (`hms_disagreement_reduced_montage.py`) with the
original experiment list switched off, followed by one extra block that defines and runs the
new experiments. Data splits, pre-processing, training schedule and evaluation code are the
same as in the original script unless a run states otherwise.

## How to run

1. Create a Kaggle notebook, attach the competition data
   *HMS - Harmful Brain Activity Classification*, and enable a GPU.
2. Paste the script (or import it as a notebook) and set the two variables at the top:
   - `QUICK = True` runs one fold on a small sample for two epochs (a smoke test, about five minutes).
   - `REV_MODE` selects the block of experiments.
3. Run all cells. Results are printed to the log as JSON lines and the out-of-fold predictions
   are written to `/kaggle/working/results/oof_<experiment>.npz`.

| `REV_MODE` | Experiments | Approx. GPU time (T4) |
|---|---|---|
| `R1` | Two further training seeds for the full montage (KL and cross-entropy) and the temporal 8-channel montage; channel attribution by group zeroing and by permutation | 6-7 h |
| `R2` | Channel selector without replacement (k = 4, 8, 10, and a second seed for k = 8); ResNet-1D and spectrogram ResNet-18 baselines; four architecture ablations | 7 h |
| `R3` | Alternative pre-processing (linear interpolation of missing samples, amplitude clip at ±2000 µV in place of ±500 µV) and a first-window sampling rule in place of the middle window | 3 h |
| `ALL` | Everything above; intended for `QUICK = True` only | - |

## What the block adds

- `TopKSelector`: concrete (Gumbel-softmax) channel selection without replacement, so that the
  k selected channels are always distinct.
- `ResNet1D` and `SpecResNet`: two additional baselines trained with the same loss and schedule.
- Ablations of the main model: no transformer encoder, linear patch embedding in place of the
  convolutional stem, no channel embedding, no temporal position embedding.
- Repeated training seeds with the patient folds held fixed.
- Channel attribution on the trained full-montage model: zeroing of anatomical channel groups
  and per-channel permutation, reported as the drop in
  predicted probability of the expert-majority class, averaged per class.
- Pre-processing statistics (fraction of missing and clipped samples, overall and by class) and
  the two sensitivity runs listed under `R3`.

## Log format

Each line begins with a tag followed by a JSON object.

| Tag | Content |
|---|---|
| `REVRESULT` | Metrics of one experiment: KL divergence, macro and per-class AUROC, balanced accuracy, calibration error, conformal coverage and set size |
| `REVPAIRED` | Paired patient-bootstrap comparison between two experiments |
| `REVATTR` | Channel attribution |
| `REVPREP` | Pre-processing statistics |
| `REVFIRST` | Agreement between the middle-window and first-window sampling rules |
| `REVDONE` | End of the block with total running time |

## Post hoc analyses of the second revision

`posthoc_analysis.py` computes the analyses added in the second revision from the saved out-of-fold
predictions, without retraining: ties, training loss by number of votes, montage differences, decision
rules, expected and observed coverage per patient, 200 repeated calibration/test divisions, split-half
persistence, the error model, plausible sets, coverage of a random expert, calibration measures, the
temporal-minus-full differences at fixed specificity, the LRDA errors, the agreement of a single expert
with the others, and the five-class, per-class and agreement-stratum results first reported in revision 1.
Run `python posthoc_analysis.py RESULTS_DIR`, where `RESULTS_DIR` holds `meta_used.csv` and the
`oof_*.npz` files of the original run (about 90 seconds on two CPU cores).

`python make_revision_figures.py RESULTS_DIR` draws Figures 1, 3 and 5 (allocation of
patients, reliability, and observed against expected coverage). It runs `posthoc_analysis.py` from the same folder.
`make_paper_figures.py` now draws the full 18-channel montage in Figure 2 as a fixed montage; it was previously joined
to the learned subsets.

## New experiments of the second revision

`hms_revision2_experiments.py` is the first-revision script with its own experiment list switched off (`REV_MODE = "NONE"`),
followed by the new models. Folds, calibration and test halves, loss, augmentation, schedule and evaluation are unchanged.
Run it on Kaggle with a GPU, Internet on, and the competition data and the output of the original run attached.

| `R2_MODE` | Experiments | GPU time (T4) |
|---|---|---|
| `R4` | 17 random montages: six sets of 8 channels, five sets of 10 electrodes, six sets of 4 channels, drawn with fixed seeds before training | 6.5 h |
| `R5` | ImageNet-pretrained EfficientNet-B0 on spectrograms with one tile per channel (full montage with KL and CE loss, temporal and parasagittal chains); linear probe of the frozen CBraMod encoder | 6 h |

The script also prints a probe on the CBraMod tokens of the temporal channels (`cbramod_probe_temporal8`). The encoder had
seen all 18 channels, so this is not a reduced-montage result and the paper does not report it.

`hms_revision2_pooled.py` averages the loss and montage comparisons over the three training seeds and compares the fixed
montages and the trained selectors with the mean of the random sets (5,000 bootstrap resamples of patients). It needs the
outputs of the original run, of `R1` and `R2`, and of `R4`, and no GPU. Kaggle attaches only the newest version of a
notebook to a saved run, so the seed comparison inside `R4` (`R2SEEDS`) is skipped there; this script replaces it.

`hms_late_submission.py` scores one trained model on the hidden test set. Set `MODEL_NAME`, attach the competition data and
the output of the original run, switch the Internet off and submit the notebook to the competition. It averages the
calibrated probabilities of the five fold models. Five models were submitted, once each; the scores are in the README.

`python make_random_montage_figure.py` draws Figure 6 from the values printed by `hms_revision2_pooled.py`.

| Tag | Content |
|---|---|
| `R2MONTAGE` | Channels and electrodes of a random montage |
| `R2STRATA` | KL and macro-AUROC by minimum number of votes |
| `R2SEEDS`, `R6CON` | Contrasts averaged over seeds or over random sets |
| `R6MODEL`, `R6SET` | Pooled metrics of one model, and of a group of random sets |
