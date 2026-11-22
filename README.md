# Employee Attrition Prediction using Logistic Regression

## Activity 2 – Binary Classification

### Objective
To develop a Logistic Regression model that predicts whether an employee will stay in or leave an organisation using employee-related information.

### Dataset
- Dataset: IBM HR Analytics Employee Attrition & Performance
- Total Records: 1,470
- Total Columns: 35
- Target Variable: Attrition
- Classes: Yes (Left), No (Stayed)

### Technologies Used
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Steps Performed
1. Data loading and inspection.
2. Data cleaning and preprocessing.
3. Encoding categorical variables.
4. Feature scaling.
5. Training and testing split (80:20).
6. Logistic Regression model training.
7. Probability and class prediction.
8. Confusion matrix evaluation.
9. Classification metrics calculation.
10. ROC curve and ROC-AUC analysis.
11. Decision threshold comparison.
12. New employee prediction.

### Model Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 86.05% |
| Precision | 61.54% |
| Recall | 34.04% |
| Specificity | 95.95% |
| F1-score | 43.84% |
| ROC-AUC | 81.15% |

### Conclusion
The Logistic Regression model was successfully developed to predict employee attrition. It achieved 86.05% accuracy and 81.15% ROC-AUC. The model can help organisations identify potential employee attrition and support employee retention planning.

### Dataset Source
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
