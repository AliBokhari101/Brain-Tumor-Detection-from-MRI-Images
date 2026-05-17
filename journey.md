# Brain Tumor Detection — My Project Journey
## Module by Module Reflection

---

## Before Any Code — Dataset Understanding

Before writing a single line, I read the README.txt of the Figshare dataset carefully.
Key things I learned from just reading:

- Dataset has 3064 MRI images across 3 tumor classes
- Glioma has the most images (1426), Meningioma the least (708)
- This means class imbalance exists — model will naturally favour Glioma
- Images are stored as .mat files (MATLAB format), not JPG or PNG
- Labels are stored INSIDE each file as cjdata.label (1, 2, or 3)
- Images are 512x512 pixels, T1-weighted contrast-enhanced MRI

Key decision made here:
- Work directly with .mat files instead of converting to JPG
  Reason: .mat files contain tumorMask and tumorBorder data
  which would be lost in conversion. Also JPG is lossy compression
  which is bad for medical imaging.

---

## Module 1 — Data Loading (m1_loader.py)

What this module does:
- Scans the dataset folder for all 3064 .mat files
- Opens each file using h5py (not scipy — dataset is MATLAB v7.3 format)
- Extracts image array and label from each file
- Returns two numpy arrays: images (3064, 128, 128) and labels (3064,)

Key things I learned and debugged here:

1. scipy.io.loadmat() failed — dataset uses HDF5/MATLAB v7.3 format
   Fix: switched to h5py library

2. h5py returns dataset references, not values
   Fix: use [:] to read actual data, [0][0] to extract scalar values

3. Images had inconsistent shapes — not all were 512x512
   Fix: resize every image to 512x512 during loading before
   converting list to numpy array

4. Circular import issue when trying to import between modules
   Fix: kept each module independent, created test_pipeline.py
   to connect everything

5. Memory error when storing 3064 images at 512x512
   Fix: apply preprocessing (resize to 128x128) during loading
   This reduced memory from ~6GB to ~375MB

Verification checkpoint:
- Meningioma: 708 ✓
- Glioma: 1426 ✓  
- Pituitary: 930 ✓
These match the paper exactly — data loaded correctly.

---

## Module 2 — Preprocessing (m2_preprocess.py)

What this module does:
- Resizes each image from 512x512 to 128x128
- Normalizes pixel values from range (0-3366) to (0-1)

Why these steps:

Resizing:
- 512x512 = 262,144 pixels per image
- 128x128 = 16,384 pixels per image
- 16x fewer pixels = 16x faster feature extraction
- Feature vectors become manageable size

Normalization formula: (image - min) / (max - min)
- MRI scanners produce different intensity ranges
- Normalization makes images comparable across different scanners
- After normalization: min=0.0, max=1.0 verified

Key decision: skipped denoising
Reason: added complexity without guaranteed improvement.
Start simple, add complexity only if results are poor.

Verification checkpoint:
- Output shape: (128, 128) per image ✓
- Min value: 0.0 ✓
- Max value: 1.0 ✓

---

## Module 3 — Feature Extraction (m3_features.py)

What this module does:
- Extracts three types of features from each preprocessed image
- Concatenates them into one feature vector per image
- Returns feature matrix of shape (3064, 15890)

Why feature extraction instead of raw pixels:
- Raw 128x128 image = 16,384 numbers, mostly background tissue
- Features = compact meaningful descriptions of the image
- SVM works better on meaningful features than raw pixels

Three feature types:

HOG (Histogram of Oriented Gradients):
- Captures edge patterns and shapes in the image
- Divides image into cells, counts edge directions per cell
- Good for capturing tumor boundary shape and morphology

GLCM (Gray Level Co-occurrence Matrix):
- Captures texture of the tumor region
- Extracts 4 properties: contrast, homogeneity, energy, correlation
- Tumor tissue has different texture than healthy brain tissue

LBP (Local Binary Patterns):
- Captures local texture patterns around each pixel
- Compares each pixel to its 8 neighbors
- Lightweight and fast

Final feature vector: HOG + GLCM + LBP concatenated = 15890 features

---

## Module 4 — Split and Scaling (m4_split.py)

What this module does:
- Splits data: 80% train (2451 samples), 20% test (613 samples)
- Applies StandardScaler — mean≈0, std≈1
- Applies PCA — reduces 15890 features to 100 components

Why stratified split:
- Ensures each split has same class ratio as full dataset
- Prevents model from being trained on biased subset

Why StandardScaler:
- SVM is sensitive to feature scale
- Features must be on same scale for fair comparison

Why PCA:
- 15890 features caused memory errors during scaling and training
- PCA reduces to 100 components while retaining most variance
- Makes training feasible on standard hardware

Key rule: scaler and PCA fitted on training data ONLY
then applied to test data — prevents data leakage

---

## Module 5 — Model Training (m5_train.py)

Five models trained on same features for fair comparison:

SVM (Support Vector Machine):
- Best suited for high dimensional feature spaces
- RBF kernel finds non-linear boundaries between tumor classes

Random Forest:
- Ensemble of decision trees
- Less sensitive to feature scaling

KNN (K-Nearest Neighbors):
- Simple baseline — classifies based on similar training samples

Naive Bayes (GaussianNB):
- Probabilistic classifier
- Assumes feature independence (not always true for image features)
- Used PCA-reduced features due to memory constraints

XGBoost:
- Gradient boosting — builds trees sequentially
- Labels adjusted from (1,2,3) to (0,1,2) for XGBoost compatibility

Results before tuning:
- SVM: 92.66%
- KNN: 91.52%
- XGBoost: 90.21%
- Random Forest: 88.25%
- Naive Bayes: 80.75%

---

## Module 6 — Hyperparameter Tuning (m6_tune.py)

Tuning applied to SVM only (best performing model).
Reason for not tuning all: time and compute constraints.
Academic justification: tune the best model, not all models.

Method: GridSearchCV with 3-fold cross validation
Parameters searched:
- C: [0.1, 1, 10]
- gamma: ['scale', 'auto']  
- kernel: ['rbf', 'linear']

Best parameters found: C=10, gamma='scale', kernel='rbf'
Result: accuracy improved from 92.66% to 95.60%

What C=10 means: higher penalty for misclassification
What gamma='scale' means: kernel coefficient scaled by feature variance
What kernel='rbf' means: Radial Basis Function — handles non-linear data

---

## Module 7 — Evaluation (m7_evaluate.py)

Metrics computed for all models:
- Accuracy: overall correct predictions
- Precision: of all predicted positives, how many were correct
- Recall: of all actual positives, how many were found
- F1-Score: harmonic mean of precision and recall
- Confusion matrix: visualizes which classes get confused

Key observation from results:
- Meningioma has lowest recall across all models
  Reason: smallest class (708 images) — model sees fewer examples
- Glioma performs best
  Reason: largest class (1426 images) — model well trained on it
- This confirms class imbalance affects per-class performance

Final comparison table:
| Model      | Accuracy | F1-Score |
|------------|----------|----------|
| SVM Tuned  | 95.60%   | 0.9515   |
| SVM        | 92.66%   | 0.9172   |
| KNN        | 91.52%   | 0.9026   |
| XGBoost    | 90.21%   | 0.8874   |
| RF         | 88.25%   | 0.8529   |
| Naive Bayes| 80.75%   | 0.7818   |

---

## Web Application (app.py)

Built using Streamlit — Python-based web framework.
User uploads a .mat MRI file.
App loads the file, preprocesses it, extracts features,
applies saved scaler and PCA, predicts using saved SVM model,
displays the MRI image and predicted tumor type.

Saved files used by app:
- svm_model.pkl — trained tuned SVM
- scaler.pkl — fitted StandardScaler
- pca.pkl — fitted PCA transformer

---

## Key Lessons Learned

1. Always read the dataset documentation before touching any code
2. Labels stored inside files are safer than labels derived from filenames
3. Start simple — add complexity only when results demand it
4. Memory errors are engineering problems, not failures
5. Circular imports are solved by keeping modules independent
6. Stratified splitting is non-negotiable for imbalanced datasets
7. Scale and PCA must be fitted on training data only — never test data
8. Tuning one model well is better than tuning all models poorly