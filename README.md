# Brain Tumor Detection from MRI Images
### Using Feature Extraction + Classical Machine Learning
#### Figshare Brain Tumor Dataset — Cheng et al., 2017

---

## Overview
This project implements a complete machine learning pipeline for detecting brain tumors from MRI images. The dataset contains 3064 T1-weighted contrast-enhanced MRI slices from 233 patients across three tumor classes: Meningioma, Glioma, and Pituitary Tumor. Classical machine learning models are trained on handcrafted image features extracted using HOG, GLCM, and LBP descriptors. A Streamlit web application allows real-time prediction from uploaded MRI files.

---

## Dataset
- **Source:** [Figshare Brain Tumor Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
- **Authors:** Cheng et al., 2017
- **Total Images:** 3064 T1-weighted contrast-enhanced MRI slices
- **Patients:** 233
- **Classes:**
  - Meningioma — 708 slices (23.1%)
  - Glioma — 1426 slices (46.5%)
  - Pituitary Tumor — 930 slices (30.4%)
- **Format:** MATLAB .mat files (HDF5/v7.3)
- **Resolution:** 512×512 pixels

---

## Project Structure
brain_tumor_detection/
├── dataset/                  # 3064 .mat MRI files
├── m1_loader.py             # Module 1 - Data loading
├── m2_preprocess.py         # Module 2 - Image preprocessing
├── m3_features.py           # Module 3 - Feature extraction
├── m4_split.py              # Module 4 - Dataset split and scaling
├── m5_train.py              # Module 5 - Model training
├── m6_tune.py               # Module 6 - Hyperparameter tuning
├── m7_evaluate.py           # Module 7 - Evaluation and reporting
├── test_pipeline.py         # Full pipeline runner
├── app.py                   # Streamlit web application
├── svm_model.pkl            # Saved tuned SVM model
├── scaler.pkl               # Saved StandardScaler
├── pca.pkl                  # Saved PCA transformer
├── requirements.txt         # Required libraries
└── README.md                # Project documentation
---

## Pipeline Modules

### Module 1 — Data Loading
- Loads all 3064 .mat files using h5py
- Extracts image arrays and labels from each file
- Labels: 1=Meningioma, 2=Glioma, 3=Pituitary Tumor
- Returns numpy arrays of shape (3064, 128, 128) and (3064,)

### Module 2 — Image Preprocessing
- Resizes images from 512×512 to 128×128
- Normalizes pixel values to [0, 1] range
- Formula: (image - min) / (max - min)

### Module 3 — Feature Extraction
Three feature descriptors are extracted and concatenated per image:
- **HOG (Histogram of Oriented Gradients)** — captures edge and shape information
- **GLCM (Gray Level Co-occurrence Matrix)** — captures texture properties: contrast, homogeneity, energy, correlation
- **LBP (Local Binary Patterns)** — captures local texture patterns
- Final feature vector size: 15890 per image

### Module 4 — Dataset Split and Scaling
- Stratified 80/20 train/test split
- StandardScaler fitted on training data only
- PCA applied (100 components) for dimensionality reduction
- Final feature matrix shape: (2451, 100) train, (613, 100) test

### Module 5 — Model Training
Five classifiers trained and compared:
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Naive Bayes (GaussianNB)
- XGBoost

### Module 6 — Hyperparameter Tuning
- GridSearchCV applied to best performing model (SVM)
- Parameters searched: C, gamma, kernel
- Best parameters found: C=10, gamma='scale', kernel='rbf'
- Cross-validation: 3-fold stratified

### Module 7 — Evaluation and Reporting
- Per-class precision, recall, F1-score
- Confusion matrix heatmaps saved as PNG
- Model comparison table

---

## Results

### Model Comparison
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **SVM Tuned** | **95.60%** | **0.9569** | **0.9472** | **0.9515** |
| SVM | 92.66% | 0.9198 | 0.9155 | 0.9172 |
| KNN | 91.52% | 0.9164 | 0.8943 | 0.9026 |
| XGBoost | 90.21% | 0.9117 | 0.8761 | 0.8874 |
| Random Forest | 88.25% | 0.9124 | 0.8374 | 0.8529 |
| Naive Bayes | 80.75% | 0.7995 | 0.7729 | 0.7818 |

### Key Observations
- SVM with RBF kernel outperforms all other models
- Hyperparameter tuning improved SVM accuracy from 92.66% to 95.60%
- Meningioma class has lowest recall across all models due to class imbalance
- Glioma class performs best due to highest representation in dataset

---

## Web Application
A Streamlit web application provides real-time tumor detection:
- Upload any .mat MRI file from the dataset
- App preprocesses, extracts features, and predicts tumor type
- Displays MRI image alongside prediction

---

## How to Run

### 1. Clone the repository
git clone https://github.com/yourusername/brain-tumor-detection.git
cd brain-tumor-detection

### 2. Install requirements
View requirements.txt for more info
### 3. Download dataset
Download from [Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) and place all .mat files in the `dataset/` folder.

### 4. Run the pipeline
python test_pipeline.py

### 5. Run the web application
Open terminal and run this command:
streamlit run app.py
---
## Requirements
See `requirements.txt`

---

## References
1. Cheng, Jun, et al. "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition." PloS one 10.10 (2015).
2. Cheng, Jun, et al. "Retrieval of Brain Tumors by Adaptive Spatial Pooling and Fisher Vector Representation." PloS one 11.6 (2016).

---

## Author
- **Course:** Introduction to Machine Learning
- **Dataset:** Figshare Brain Tumor Dataset (Cheng et al., 2017)
