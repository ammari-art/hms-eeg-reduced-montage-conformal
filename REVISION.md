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
  and per-channel permutation, reported as the change in per-class AUROC.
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
