# Reduced-montage EEG classification of harmful brain activity: montage loss and conformal calibration under patient shift

Code for a manuscript under review at *Neuroscience Informatics* (2026). Earlier versions of the manuscript, and the
comments in the original scripts, carry the title "Learning from Expert Disagreement: Reduced-Montage EEG
Classification of Harmful Brain Activity with Patient-Level Conformal Uncertainty".

The pipeline classifies six EEG patterns (seizure, LPD, GPD, LRDA, GRDA, other) on the public
[HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification)
dataset. It compares training on expert vote distributions with majority labels, evaluates fixed, learned and random
reduced montages, and computes naive, Mondrian, patient-weighted and patient-level conformal prediction sets.

## Main results (5-fold patient-grouped cross-validation, 17,089 recordings, 1,950 patients)

| Model | Channels | KL ↓ | Macro-AUROC ↑ |
|---|---|---|---|
| CNN–Transformer, vote-distribution (KL) loss | 18 | 0.586 ± 0.047 | 0.920 ± 0.014 |
| CNN–Transformer, majority-label (CE) loss | 18 | 0.607 ± 0.035 | 0.916 ± 0.015 |
| Temporal-chain (hairline) montage, 10 electrodes | 8 | 0.660 ± 0.047 | 0.902 ± 0.021 |
| Random montages of 8 channels, mean of six sets (range) | 8 | 0.637 (0.622–0.673) | 0.905 (0.897–0.909) |
| Learned subset without duplicates, k = 8 | 8 | 0.623 ± 0.050 | 0.909 ± 0.015 |
| ImageNet-pretrained EfficientNet-B0 on spectrograms | 18 | 0.555 ± 0.039 | 0.930 ± 0.005 |
| EEGNet (not tuned) | 18 | 0.917 ± 0.034 | 0.821 ± 0.033 |

- Neither the hairline montage nor the learned subsets did better than random montages of the same size.
- Vote-distribution training was better on windows with at least ten votes; over all windows the comparison was
  inconclusive for the main model.
- Among patients with at least ten test windows, worst-decile coverage of naive conformal sets (target 90%) was 0.78,
  against 0.81 expected from sampling variation and class mix.

KL divergence on the hidden competition test set (late submissions, private / public score):

| Model | Private | Public |
|---|---|---|
| Full montage, KL loss | 0.431 | 0.351 |
| Full montage, CE loss | 0.487 | 0.396 |
| Temporal chains (8), KL loss | 0.487 | 0.425 |
| Parasagittal chains (8), KL loss | 0.489 | 0.451 |
| Fronto-temporal (4), KL loss | 0.571 | 0.508 |

These scores are well behind the best public solutions. The results concern selected windows and simulated montages and
do not support clinical use.

Public Kaggle notebook with the full log of the original run: https://www.kaggle.com/code/ammaridr/notebook221ab9193b

## How to reproduce (Kaggle, free GPU)

1. Join the competition on Kaggle and accept its rules.
2. Create a new notebook from the competition page (this attaches the data), then **File → Import Notebook** and upload `hms_disagreement_reduced_montage.ipynb`.
3. **Settings → Accelerator → GPU T4 x2.**
4. Run a smoke test with `QUICK = True` (about 3 minutes).
5. Set `QUICK = False` and use **Save Version → Save & Run All (Commit)**. The full run (12 experiments × 5 folds) takes about 6 hours on one T4.
6. Tables are written to `/kaggle/working/results/` (`table1_dataset.json`, `table2_point_metrics.csv`, `table3_per_class_sensitivity.csv`, `table4_conformal.csv`, `table5_selected_channels.csv`, `table6_tests.csv`, `fig4_occlusion_full18_kl.csv`).

The data folder is detected automatically. The script also runs outside Kaggle if `CFG["data_dir"]` points to the
downloaded competition data (`pip install -r requirements.txt`).

The experiments added during peer review are described in [REVISION.md](REVISION.md).

## Files

| File | Content |
|---|---|
| `hms_disagreement_reduced_montage.ipynb` | Kaggle notebook (same code as the script) |
| `hms_disagreement_reduced_montage.py` | Original run: plain Python script with all steps |
| `hms_revision_experiments.py` | First revision: repeated seeds, selector without duplicates, baselines, ablations, sensitivity analyses |
| `hms_revision2_experiments.py` | Second revision: random montages, ImageNet-pretrained EfficientNet-B0, CBraMod linear probe |
| `hms_revision2_pooled.py` | Second revision: contrasts over three seeds and against random montages, from saved predictions |
| `hms_late_submission.py` | Second revision: hidden-test submission of a trained model |
| `posthoc_analysis.py` | Second revision: post hoc analyses from saved predictions |
| `make_paper_figures.py` | Figures 2 and 4 |
| `make_revision_figures.py` | Figures 1, 3 and 5 |
| `make_random_montage_figure.py` | Figure 6 |

## Data

The EEG data are not redistributed here. Download them from Kaggle under the competition rules.

## Citation

```
Shihab AI, Ibrahim IA. Reduced-montage EEG classification of harmful brain activity: montage loss and conformal
calibration under patient shift. Manuscript under review, 2026.
```

## License

MIT (code only). The dataset is subject to the Kaggle competition rules.
