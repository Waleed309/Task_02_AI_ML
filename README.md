# Task 02: Loan Approval Prediction — Build and Compare Machine Learning Models

**Internship Program:** Devixo Solutions — AI/ML Internship Program  
**Intern Name:** Muhammad Waleed (`Group-B09`)  

## Project Objective
Build, train, evaluate, and compare four supervised machine learning classification models on a real-world Loan Approval Prediction dataset (45,000 records, 14 features), including data preprocessing, training time benchmarking, evaluation metrics, confusion matrices, and `GridSearchCV` hyperparameter tuning.

## Dataset Overview
* **Source:** Kaggle (`muhammadmusharraf444/loan-approval-dataset`)
* **Raw Dataset Shape:** 45,000 rows × 14 columns (0 missing values, 0 duplicate rows)
* **Encoded Feature Shape:** 45,000 rows × 22 numerical features (after One-Hot Encoding)
* **Train / Test Split:** 80% Training (`36,000` rows) / 20% Testing (`9,000` rows) using stratified sampling (`random_state=42`)

## Models Evaluated & Performance Comparison
| Model Name | Training Time (s) | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Recommended Best)* | 3.0551 | **0.9287** | **0.8952** | 0.7690 | **0.8273** |
| **Decision Tree** | 0.2971 | 0.8979 | 0.7674 | **0.7755** | 0.7714 |
| **Logistic Regression** | 0.1196 | 0.8998 | 0.7896 | 0.7485 | 0.7685 |
| **K-Nearest Neighbors (KNN)** | **0.0071** | 0.8940 | 0.7958 | 0.7035 | 0.7468 |

* **Bonus (`GridSearchCV` on Random Forest):** 3-fold cross-validation (`scoring="f1"`) across 12 combinations identified `{'max_depth': None, 'min_samples_split': 5, 'n_estimators': 150}` with **92.81% Accuracy** and **0.8259 F1 Score**.

## Repository Structure
```text
Task_02_AI_ML/
├── dataset/
│   └── dataset.csv
├── notebook/
│   └── Task_02_Model_Comparison.ipynb
├── images/
│   ├── ss_01_data_loading.png
│   ├── ss_02_info_missing.png
│   ├── ss_03_encoding.png
│   ├── ss_04_split_scaling.png
│   ├── ss_05_training_time.png
│   ├── ss_06_evaluation_metrics.png
│   ├── 02_confusion_matrices.png
│   ├── ss_07_comparison_table.png
│   └── ss_08_gridsearch_tuning.png
├── report/
│   └── Muhammad_Waleed_Group-B09_Task2.pdf
├── README.md
└── requirements.txt