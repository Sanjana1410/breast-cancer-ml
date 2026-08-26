# Breast Cancer Classification Using Machine Learning

A machine learning classification project using the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset to classify samples as **malignant** or **benign**.

The project compares four machine learning algorithms and uses cross-validation, preprocessing, evaluation metrics, and hyperparameter tuning to identify the best-performing baseline model.

> **Note:** This project is an educational machine learning study and is **not a clinical diagnostic system**.

---

## Problem Statement

Breast cancer classification is a binary classification problem where machine learning models can be used to classify a sample as either malignant or benign based on numerical features extracted from digitized breast mass images.

The objective of this project is to build and compare multiple classification models and evaluate their performance using appropriate machine learning metrics.

---

## Dataset

The project uses the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset available through Scikit-learn.

The dataset contains:

* **569 samples**
* **30 numerical features**
* **2 classes**

  * Malignant
  * Benign

The features describe characteristics of cell nuclei such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

For each characteristic, measurements are provided in groups such as mean, standard error, and worst value.

---

## Project Workflow

```text
Dataset
   ↓
Data Understanding
   ↓
Exploratory Data Analysis
   ↓
Train/Test Split
   ↓
Feature Scaling
   ↓
Model Training
   ↓
Stratified Cross-Validation
   ↓
Model Evaluation
   ↓
Hyperparameter Tuning
   ↓
Final Model Selection
```

---

## Exploratory Data Analysis

The project includes exploratory analysis to understand the dataset before training the models.

The analysis includes:

* Class distribution
* Feature distributions
* Mean radius distribution by class
* Mean concave points boxplot
* Feature correlation heatmap
* Missing-value checking
* Duplicate checking
* Descriptive statistics

These analyses were used to understand the structure and characteristics of the dataset before model training.

---

## Data Preprocessing

The dataset was divided into:

* Features (`X`)
* Target (`y`)

The data was split into training and testing sets using:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Why stratification?

Stratification helps maintain a similar class distribution in both the training and testing sets.

### Feature Scaling

`StandardScaler` was used for models where feature magnitude can affect performance, particularly KNN and SVM.

For the SVM implementation, scaling was included inside a Scikit-learn `Pipeline` so that preprocessing is performed correctly during model evaluation and cross-validation.

---

## Machine Learning Models

Four baseline models were evaluated:

### 1. K-Nearest Neighbors (KNN)

KNN classifies a sample based on nearby training samples.

### 2. Support Vector Machine (SVM)

SVM attempts to find a decision boundary that separates the classes while maximizing the margin between them.

### 3. Random Forest

Random Forest combines multiple decision trees to make predictions.

### 4. Gaussian Naive Bayes

Naive Bayes uses probability-based classification with an assumption of conditional independence between features.

---

## Cross-Validation

A **5-fold Stratified Cross-Validation** strategy was used.

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

The models were compared using cross-validation accuracy.

### Cross-Validation Results

| Model         | Mean Accuracy | Standard Deviation |
| ------------- | ------------: | -----------------: |
| KNN           |        96.31% |              1.79% |
| **SVM**       |    **97.72%** |              1.63% |
| Random Forest |        95.61% |              1.23% |
| Naive Bayes   |        92.97% |              1.99% |

SVM achieved the highest mean cross-validation accuracy among the four baseline models.

---

## Model Evaluation

The models were evaluated on the held-out test set using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Test Set Results

| Model         |   Accuracy |  Precision |     Recall |   F1 Score |
| ------------- | ---------: | ---------: | ---------: | ---------: |
| KNN           |     95.61% |     95.89% |     97.22% |     96.55% |
| **SVM**       | **98.25%** | **98.61%** | **98.61%** | **98.61%** |
| Random Forest |     95.61% |     95.89% |     97.22% |     96.55% |
| Naive Bayes   |     92.98% |     94.44% |     94.44% |     94.44% |
| Tuned SVM     |     98.25% |     98.61% |     98.61% |     98.61% |

---

## Confusion Matrix

The baseline SVM produced the following confusion matrix on the test set:

```text
[[41, 1],
 [ 1, 71]]
```

Using the class order:

```text
0 = malignant
1 = benign
```

This means:

* 41 malignant samples were correctly classified as malignant.
* 1 malignant sample was classified as benign.
* 1 benign sample was classified as malignant.
* 71 benign samples were correctly classified as benign.

The model therefore correctly classified **112 out of 114 test samples**.

---

## Hyperparameter Tuning

SVM hyperparameters were tuned using `GridSearchCV`.

The parameters explored included:

* `C`
* `gamma`
* `kernel`

The best configuration found was:

```text
C = 0.1
kernel = linear
gamma = scale
```

The tuned SVM achieved:

```text
Cross-validation accuracy: 97.58%
Test accuracy:             98.25%
```

The baseline SVM achieved:

```text
Cross-validation accuracy: 97.72%
Test accuracy:             98.25%
```

Therefore, hyperparameter tuning **did not improve the final test performance** in this experiment.

The baseline SVM was already performing strongly.

---

## Final Model

Based on the experiments performed, **SVM was selected as the best-performing model among the evaluated models**.

The SVM achieved:

* **98.25% test accuracy**
* **98.61% precision**
* **98.61% recall**
* **98.61% F1-score**

The trained final SVM pipeline was saved as:

```text
results/final_svm_model.pkl
```

---

## Project Structure

```text
breast-cancer-ml/
│
├── breast_cancer_classification.ipynb
│
├── results/
│   ├── final_svm_model.pkl
│   └── model_comparison.csv
│
├── data/
│
├── src/
│
├── .gitignore
│
└── README.md
```

### Directory Description

| File/Directory                       | Purpose                                                             |
| ------------------------------------ | ------------------------------------------------------------------- |
| `breast_cancer_classification.ipynb` | Complete data analysis, preprocessing, training and evaluation      |
| `results/`                           | Saved model and model comparison results                            |
| `data/`                              | Reserved for dataset-related files                                  |
| `src/`                               | Reserved for reusable Python source code                            |
| `.gitignore`                         | Prevents files such as the virtual environment from being committed |
| `README.md`                          | Project documentation                                               |

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Jupyter Notebook
* Git
* GitHub

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Sanjana1410/breast-cancer-ml.git
cd breast-cancer-ml
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebook

```bash
jupyter notebook
```

Open:

```text
breast_cancer_classification.ipynb
```

---

## Limitations

This project has several limitations:

* The dataset is relatively small with 569 samples.
* The model is evaluated on a single held-out test set in addition to cross-validation.
* The features are pre-extracted numerical measurements rather than raw medical images.
* The model has not been clinically validated.
* High test accuracy does not mean the model is suitable for real-world medical diagnosis.

Therefore, the model should be considered an **educational machine learning experiment**, not a medical diagnostic tool.

---

## Future Improvements

Possible future improvements include:

* More extensive hyperparameter optimization
* Additional model comparison
* External validation using an independent dataset
* Feature selection and dimensionality reduction
* Calibration of predicted probabilities
* More robust evaluation across different data splits
* Development of a simple demonstration application

---

## Author

**Sanjana Shenoy**

B.Tech — Artificial Intelligence & Data Science
NMAM Institute of Technology, Nitte

GitHub: [Sanjana1410](https://github.com/Sanjana1410)
