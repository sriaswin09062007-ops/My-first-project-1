# ML Intermediate Project — Minova Technologies (Week 2)

**Student:** Sri Aswin  
**Submission deadline:** 02 January 2027

All 8 intermediate machine-learning tasks are completed in one executed Jupyter
notebook, `ML_Intermediate_Project.ipynb`, with code, outputs, plots, metrics and
a short conclusion for every task. A summary report PDF
(`ML_Intermediate_Project_Report.pdf`) is included for upload-style submission.

## Tasks and key results

| # | Task | Dataset | Model | Headline result (test set) |
|---|------|---------|-------|----------------------------|
| 1 | Student Score Prediction | `student_scores.csv` (400×5) | Linear Regression | MAE 6.36, RMSE 7.94, R² 0.757 |
| 2 | Placement Prediction | `placement.csv` (400×6) | Logistic Regression + scaling | Accuracy 88.75% @ threshold 0.4 (F1 0.917); 86.25% @ 0.5 |
| 3 | Underfitting / Overfitting | `placement.csv` | Decision Tree, depth 1/3/8/None | 5-fold CV picks depth 8 (CV 0.800); deep trees overfit (train 100%, test 73.75%) |
| 4 | Random Forest Comparison | `placement.csv` | Decision Tree vs Random Forest | Forest wins: accuracy 82.50% vs 73.75%, F1 0.870 vs 0.796; CGPA most important |
| 5 | KNN | `placement.csv` | KNN + scaling, K = 1/3/5/9/15 | K = 9 chosen by CV (tie with K = 3 at 0.825); test accuracy 78.75%, F1 0.841 |
| 6 | Email Spam Classification | `emails.csv` (400×2) | CountVectorizer + MultinomialNB | Accuracy/precision/recall/F1 all 1.000 on test set |
| 7 | Customer Segmentation | `customers.csv` (300×3) | K-Means, K = 2–6 | K = 3 chosen (elbow), silhouette 0.520, inertia 173.65 |
| 8 | Hierarchical Clustering | `customers.csv` | Ward linkage | K = 3, silhouette 0.516; agreement with K-Means ARI 0.951 |

## Method (common workflow)

- Every dataset is loaded and checked with `head()`, `shape`, `info()` and missing-value counts (no missing values in any file).
- Supervised tasks use an 80/20 train–test split with `random_state=42`, stratified for classification.
- Scaling/vectorizing is done inside scikit-learn pipelines fitted **only on training data** (no leakage).
- Hyperparameters (tree depth, K for KNN) are selected with 5-fold cross-validation on the training data; the test set is used only for final evaluation.
- Classification tasks report accuracy, precision, recall, F1, confusion matrix and classification report.

## Files

```
ML_Intermediate_Project/
├── ML_Intermediate_Project.ipynb        # main notebook (fully executed)
├── ML_Intermediate_Project_Report.pdf   # summary report
├── README.md
├── requirements.txt
├── student_scores.csv                   # datasets (notebook runs standalone)
├── placement.csv
├── emails.csv
├── customers.csv
├── predictions/
│   ├── task1_student_score_predictions.csv
│   ├── task2_placement_predictions.csv          (probabilities + both thresholds)
│   ├── task3_decision_tree_predictions.csv
│   ├── task4_tree_vs_forest_predictions.csv
│   ├── task5_knn_predictions.csv
│   ├── task6_spam_predictions.csv
│   ├── task6_new_message_predictions.csv        (5 new messages)
│   ├── task7_kmeans_cluster_labels.csv
│   ├── task8_hierarchical_cluster_labels.csv
│   └── metrics_summary.csv
└── plots/                               # all plots saved as PNG
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook ML_Intermediate_Project.ipynb
```

Then run all cells top to bottom (Kernel → Restart & Run All). The notebook
reads the four CSV files from the same folder and regenerates everything in
`predictions/` and `plots/`.
