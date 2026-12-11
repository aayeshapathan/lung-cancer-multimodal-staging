# Gated Multimodal Fusion with Temporal Attention for Lung Cancer Staging

Code for our COMP 5116 (Machine Learning, Fall 2026, Carleton University) project report:

> **Gated Multimodal Fusion with Temporal Attention for Lung Cancer Stage Classification and Progression Prediction: A Controlled Study on Synthetic Patients.**
> Kashish Trikha, Aayeshasiddiqua Shaikh, Smitkumar Patel. [`paper/report.pdf`](paper/report.pdf)

The model combines five inputs per patient visit (CT, FDG-PET, pathology-slide embeddings, gene expression and
clinical variables). It predicts the lung cancer stage (I / II / III–IV, or I–IV) and progression within two years. It handles missing inputs and a varying number of follow-up visits.

**All results in the report and in `results_synthetic/` come from synthetic patients.** They test whether the method
works when the ground truth is known. They are not clinical results. The repository also contains a pipeline for real public data
(ACRIN 6668 and TCGA-LUAD). No real data are included.

## Model

| Step | Code | What it does |
|---|---|---|
| Encoders | `mmstage/model.py`: `Volume3DEncoder`, `SlideEncoder`, `mlp_encoder` | Each available input becomes a 128-d vector: 3D CNNs for CT and PET, mean‖max pooling over slides, a compression MLP for genes, an MLP for clinical data. |
| Gated fusion | `GatedFusionModel.forward` | z_c = [m₁z₁ ‖ … ‖ m₅z₅ ‖ m], g = σ(W_g z_c + b_g), z_fused = MLP(g ⊙ z_c). The mask m tells the gate which inputs are missing. During training, modality dropout (p = 0.25) removes inputs at random. |
| Visits | `GatedFusionModel.forward` | GRU over [z_fused ‖ Δt] in time order, then attention α_t, giving the patient vector c = Σ α_t h_t. |
| Heads and loss | `fusion_loss` | CE(stage) + 0.5·v·BCE(progression, valid labels only) + 0.3·Σ_k m_k CE(A_k z_k) (auxiliary per-input heads). |
| Training | `mmstage/train.py` | 20% held-out test set; 5 patient-level folds; AdamW; early stopping; final prediction from the 5-model ensemble. |
| Explanations | `mmstage/explain.py` | Input ablation, gate values, attention by visit, clinical permutation importance, Grad-CAM. |

## Repository layout

```
mmstage/                  model, data loading, training, explanations, report
  prep/                   readers for real data (DICOM CT/PET, GDC/TCGA tables, gene counts, slide features)
generate_synthetic_data.py   synthetic cohort used in the report
run_experiments.sh        all synthetic experiments (generate data -> train every variant -> explain -> report)
prepare_real_data.py      real downloads -> training file (see "Real data" below)
extract_wsi_features.py   whole-slide images -> one feature file per slide
run_real_experiments.sh   all experiments on real data
configs/                  column mapping for the ACRIN 6668 clinical spreadsheets
tests/make_mock_inputs.py fake files in the real formats, to check the real-data pipeline runs
results_synthetic/        our synthetic results: metrics, curves, test predictions, fold models, explanations
paper/report.pdf          the report
paper/latex/              LaTeX source and figures
paper/scripts/            extra analyses (baselines, visits, robustness, t-SNE) and the report figures
```

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/YOUR-USERNAME/lung-cancer-multimodal-staging.git
cd lung-cancer-multimodal-staging
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the report (synthetic data)

Everything runs on a laptop CPU. The full run takes about 1 to 1.5 hours.

```bash
./run_experiments.sh
```

This generates the synthetic cohort (3,000 patients, seed 7) in `data/synthetic/synthetic.npz`. It then trains the main model and all comparison models, runs the explanations, and writes `results_synthetic/RESULTS.md` with figures.
It overwrites the results that ship with the repository. To keep them, run with `OUT=my_results ./run_experiments.sh`.

The steps can also be run one at a time:

```bash
python3 generate_synthetic_data.py --n 3000 --seed 7 --out data/synthetic
python3 -m mmstage.train --data data/synthetic/synthetic.npz --out results_synthetic --name gated_all5 --save_models
python3 -m mmstage.train --data data/synthetic/synthetic.npz --out results_synthetic --name all5_early_fusion --fusion early
python3 -m mmstage.train --data data/synthetic/synthetic.npz --out results_synthetic --name single_PET --modalities PET
python3 -m mmstage.explain --run results_synthetic/gated_all5 --data data/synthetic/synthetic.npz
python3 -m mmstage.report --results results_synthetic
```

To rebuild the extra analyses and every figure in the paper from the saved results:

```bash
python3 paper/scripts/analysis.py      # classical baselines, first-k visits, missing-input robustness, t-SNE
python3 paper/scripts/figures.py       # writes paper/latex/figures/*.pdf
cd paper/latex && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

The saved fold models in `results_synthetic/gated_all5/` let you run `mmstage.explain` and `paper/scripts/` without retraining.

## Main results (synthetic, 600 held-out test patients)

| Model | Test accuracy | Macro-F1 | Progression AUC |
|---|---|---|---|
| **Gated fusion (ours), 3 classes** | **81.0** | **80.9** | 0.852 |
| Early fusion (fixed average) | 81.5 | 81.5 | 0.852 |
| Late fusion (average of predictions) | 78.7 | 78.7 | 0.905 |
| Logistic regression on summary features | 84.7 | 84.8 | – |
| Gradient-boosted trees on summary features | 82.2 | 82.4 | – |
| Best single input (gene expression) | 70.2 | 71.0 | 0.768 |
| CT only | 32.8 | 32.7 | 0.484 |
| Gated fusion, 4 classes | 77.7 | 78.4 | – |

![test accuracy of all models](results_synthetic/comparison.png)

Using all visits instead of only the first adds 2.5 points on patients with two or more visits. Accuracy stays flat
until 40% of the inputs are removed at test time. The CT encoder does not learn: CT alone is at chance and removing it changes nothing. The report discusses
this and the strong classical baselines.

## Real data (ACRIN 6668 + TCGA-LUAD)

No real data are in this repository; TCIA and GDC terms do not allow redistribution. To run on real data:

1. Download the data:
   - **TCIA:** ACRIN-NSCLC-FDG-PET images and both clinical file sets; TCGA-LUAD images (NBIA Data Retriever).
   - **GDC:** TCGA-LUAD clinical TSVs, STAR-count gene expression with its sample sheet, and diagnostic slides.
   - **Optional:** the TCGA-CDR table for progression labels.
2. Turn the slides into features: `python3 extract_wsi_features.py --slides <slides> --out data/wsi_features`
3. List the ACRIN spreadsheet columns with `python3 prepare_real_data.py --inspect <files>`, then fill in `configs/acrin_6668_mapping.json`.
4. Build the training file:
   ```bash
   python3 prepare_real_data.py --dicom <ACRIN dicom> <TCGA dicom> \
     --gdc_clinical clinical.tsv --gdc_follow_up follow_up.tsv --gdc_exposure exposure.tsv \
     --mapped_clinical configs/acrin_6668_mapping.json \
     --rna_dir <star counts> --rna_sample_sheet gdc_sample_sheet.tsv --wsi_features data/wsi_features --out data/real
   ```
5. Run everything: `./run_real_experiments.sh`. Results go to `results/`, with test results reported per cohort.

Preparing the data does the following:
- **CT/PET:** CT is converted to HU and PET to SUV, then both are resampled to one 48×64×64 box around the lungs.
- **Visits:** each study date becomes a visit.
- **Stage:** taken from the AJCC stage, with sub-stages merged.
- **Missing clinical values:** filled with the training-fold median.
- **Genes:** the 2,000 most variable genes, chosen without using labels.

ACRIN 6668 contains only stage IIB–III patients, while TCGA-LUAD is mostly stage I–II. Stage and source cohort are therefore confounded, so check
the per-cohort table before trusting overall accuracy.

To check that the real-data pipeline runs without downloading anything, use fake files:

```bash
python3 tests/make_mock_inputs.py --out /tmp/mock     # numbers mean nothing
```

## Citation

If you use this code, please cite the report:

```
Trikha K., Shaikh A., Patel S. Gated Multimodal Fusion with Temporal Attention for Lung Cancer Stage
Classification and Progression Prediction: A Controlled Study on Synthetic Patients. COMP 5116 project report,
Carleton University, 2026.
```
