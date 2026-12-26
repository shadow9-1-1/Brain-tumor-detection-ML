# Brain tumor classification from MRI images

This project compares **SVM, KNN and logistic regression** on four MRI image labels
from [Alqaraleh et al., Scientific Reports (2026)](https://doi.org/10.1038/s41598-025-33215-z).
The classes are glioma, meningioma, no tumor and pituitary tumor.

## Run the entire project in one notebook

Open [Brain_Tumor_Detection.ipynb](Brain_Tumor_Detection.ipynb) in Jupyter or VS Code,
select a Python 3.11–3.13 kernel and choose **Run All**. The notebook contains the
full implementation and can run without the other repository files. It checks the
Python packages, downloads the public archive and writes all outputs to
`notebook_output/`. A first run requires internet access. To use your own image,
change `IMAGE_PATH` in section 9 and rerun that cell.

To launch Jupyter from a new environment in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install notebook
.\.venv\Scripts\python -m notebook Brain_Tumor_Detection.ipynb
```

## Findings

**SVM classified 944 of 990 held-out images correctly (95.35%).** Its most common
mistake was predicting meningioma for glioma, accounting for 19 of its 46 errors.
KNN made 94 errors and logistic regression made 214. Each model saw the same images.

This is a public-data coursework experiment. Patient independence is unknown, and the
private Jordanian hospital cohort was unavailable. These results cannot establish
clinical performance. Do not use the models for diagnosis.

## Test results

| Model and full report | Accuracy | ROC AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| [SVM](results/svm.json) | 95.35% | 0.9947 | 0.9523 | 0.9527 | 0.9524 |
| [KNN](results/knn.json) | 90.51% | 0.9839 | 0.9030 | 0.9070 | 0.9029 |
| [Logistic regression](results/logistic.json) | 78.38% | 0.9359 | 0.7824 | 0.7874 | 0.7816 |

Accuracy counts correct labels across all test images. The other metrics give each
class equal weight. ROC AUC uses one class versus the other three. Each linked report
includes fold scores, validation scores, per-class metrics, confusion counts and timings.

![Confusion counts and one-vs-rest ROC curves for all three classifiers](results/comparison.png)

## Comparison with the paper

Table 5 reports cross-validation scores. The comparison below uses **training-fold
cross-validation** for this project, keeping validation and test images separate.
The ± values are sample standard deviations across 10 folds, in percentage points.

| Model | Paper CV accuracy | Project CV accuracy | Paper CV AUC | Project CV AUC | Project validation accuracy |
|---|---:|---:|---:|---:|---:|
| SVM | 94.0% | 92.40% ± 1.29 | 0.993 | 0.9865 | 94.24% |
| KNN | 93.5% | 88.11% ± 2.35 | 0.990 | 0.9746 | 89.29% |
| Logistic regression | 90.6% | 77.32% ± 1.82 | 0.971 | 0.9321 | 79.39% |

The ranking matches Table 5. Logistic regression shows the largest gap, about 13.3
percentage points. The paper does not provide the exact image splits, hospital data
or every feature definition, so the scores are not directly comparable.

## Run the individual Python scripts

Run from the repository root with Python 3.13. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python dataset.py
python features.py
python train.py
python plot_results.py
python -m unittest -v
```

- [dataset.py](dataset.py) downloads and verifies [Masoud Nickparvar's Brain Tumor MRI Dataset, version 1](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It extracts the archive under `data/v1/`.
  If the automatic download fails, save the version 1 archive as `data/v1.zip` and rerun the script.
- [features.py](features.py) caches the per-image features in `artifacts/features.npz`.
  Rerun it after changing the dataset or feature definitions.
- [train.py](train.py) fits all three models. To train one, use `python train.py --model svm`,
  replacing `svm` with `knn` or `logistic` as needed. It saves fitted pipelines and ROC coordinates
  in `artifacts/` and writes aggregate reports to `results/`.
- [plot_results.py](plot_results.py) regenerates the figure after all three runs.
  Raw images, feature arrays and fitted pipelines stay local.

### Predict a single image

After training, try this held-out example or supply a local, de-identified JPEG or PNG slice.

```powershell
python predict.py data/v1/Testing/glioma/Te-gl_0045.jpg
python predict.py data/v1/Testing/glioma/Te-gl_0045.jpg --model svm
```

The example has a glioma label. SVM predicts glioma while KNN and logistic regression
predict meningioma. The command prints each classifier's selected label and four
model scores. SVM voting can disagree with its largest probability estimate.
Only load locally generated, trusted joblib files.

## Data and evaluation design

The public version 1 class counts match Table 2. There were 189 distinct images
present in both original Kaggle folders. The loader pools both folders, compares
decoded grayscale pixels and dimensions, removes 426 repeated copies and rejects
conflicting labels. The published folder split is therefore **not** used for evaluation.

| Class | Original | Unique | Training | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Glioma | 1,621 | 1,620 | 1,134 | 243 | 243 |
| Meningioma | 1,645 | 1,531 | 1,071 | 230 | 230 |
| No tumor | 2,000 | 1,706 | 1,194 | 256 | 256 |
| Pituitary | 1,757 | 1,740 | 1,218 | 261 | 261 |
| **Total** | **7,023** | **6,597** | **4,617** | **990** | **990** |

The stratified split approximates 70/15/15 using seed 42. Ten-fold stratified
cross-validation runs inside the training partition. Each final model fits all 4,617
training images with fixed settings from Table 3. Validation and test sets are scored
separately without resampling or refitting. Exact duplicate removal cannot exclude
near-duplicates or different images of one patient across partitions.

### Image processing and features

1. Resize grayscale slices to 256 × 256 with bicubic interpolation. Standardize
   intensities, map to 8-bit values, apply CLAHE (clip 2.0, grid 8 × 8) and run five
   anisotropic diffusion steps (conductance 0.75).
2. Estimate a foreground mask using Otsu thresholding, morphological closing and the
   largest external contour. This 2D approximation omits N4ITK bias correction and FSL
   BET skull stripping. The mask describes the image foreground, not a segmented tumor.
3. Compute 12 shape features, including area, perimeter, compactness, solidity,
   eccentricity, orientation, ellipse axes, aspect ratio, extent and center coordinates.
4. Compute 168 texture features. Symmetric gray-level co-occurrence matrices use 16
   levels, offsets 1, 3 and 5 in four directions and four statistics (48 values).
   Gabor filters use three wavelengths and four orientations. The mean and standard
   deviation of absolute response over the mask and its quadrants supply 120 values.
5. Compute nine intensity statistics inside the mask, including mean, median,
   standard deviation, skewness, excess kurtosis and four percentiles.

The paper lists feature families and counts. The additional shape measurements,
texture aggregation and intensity mapping are implementation choices.

### Training pipeline

Each fit in [models.py](models.py) learns a standard scaler and 35 PCA components
from its own training data. The final PCA retained **95.11%** of training variance.
SMOTE then balances the training classes with five neighbors, automatic sampling and
seed 42. SVM and logistic regression use balanced class weights, which become equal
after SMOTE equalizes the class counts.

| Classifier | Settings from Table 3 |
|---|---|
| SVM | RBF kernel, C = 10, gamma = 0.01 |
| KNN | 7 neighbors, distance weighting |
| Logistic regression | L-BFGS, C = 0.1, maximum 1,000 iterations |
