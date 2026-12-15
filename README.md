# Newly Detected Plaque

This repository provides Python scripts for radiomic feature extraction, feature selection, model development, and evaluation for predicting newly detected coronary plaque on follow-up coronary CT angiography (CCTA).

## Requirements

Python with PyRadiomics 3.1.0, SimpleITK, NumPy, pandas, SciPy, scikit-learn, XGBoost, Matplotlib, openpyxl, XlsxWriter, and tqdm.

## `pyradiomics/`

Coronary artery segmentation and reconstruction were performed using CoronaryDoc (version 5.1.2, Shukun Technology). For related methods, see [Chen et al.](https://pubmed.ncbi.nlm.nih.gov/42012347/) and the [PlaqueSegNet repository](https://bitbucket.org/code-sk/plaque/src/main/).

The extraction script accepts compatible images and masks generated using other software. Images and masks must be spatially aligned. Mask labels are 0 for background, 1 for pericoronary adipose tissue (PCAT), and 2 for the coronary vessel.

**Input structure**

```text
data/fai/<case_num>/fai/section/
├── pLAD.img.nii.gz
└── pLAD.fai.nii.gz
```

**Run**

```bash
python pyradiomics/feature_extraction.py
```

The script exports PCAT and vessel feature tables. The corresponding PyRadiomics settings are provided in `parameters.yaml`.

## `modeling/`

The scripts perform feature selection and train four XGBoost models (QRISK3, Clinical, FRS-only, and Clin-FRS).

**Input files**

```text
data/
├── cohort.xlsx
├── pLAD_fai_extracted.xlsx
└── pLAD_vessel_extracted.xlsx
```

Records are matched using `case_num`. Required clinical variables are specified in `model_development.py`.

The `Cohort` column identifies the training set (1), internal test set (2), external test set I (3), and external test set II (4).

**Run**

```bash
python modeling/model_development.py
```

The script reports AUC and saves ROC curves to `result/roc_curves.tiff`.