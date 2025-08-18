🧑‍💼 Adult Census Income Prediction

This project predicts whether a person earns **more than 50K** or **less than or equal to 50K** annually using the [UCI Adult Census dataset](https://www.kaggle.com/datasets/uciml/adult-census-income/data).  
It includes **data preprocessing, model training, evaluation, interpretability (SHAP)**, and a **Gradio interface** for batch predictions.



📌 Features
- Exploratory Data Analysis (EDA) with class distribution plots
  
- Data preprocessing:
  - Handle missing values
  - Label encoding for categorical features
  - Feature scaling with `StandardScaler`
    
- Models implemented:
  - Random Forest
  - XGBoost
  - Balanced Random Forest (class weights)
  - Balanced XGBoost (`scale_pos_weight`)
  - Stacking Ensemble (RF + XGB with Logistic Regression)
    
- Model evaluation:
  - Accuracy, Precision, Recall, F1-score, ROC-AUC
  - Confusion Matrix & ROC Curve plots
    
- Feature importance & interpretability:
  - **SHAP summary plots**
- Error analysis (misclassified samples)
  
- **Gradio web interface** for batch inference:
  - Upload a CSV file of new data
  - Choose a model
  - Get predictions (`<=50K` or `>50K`) with probabilities
  - Download results as CSV + preview first 10 rows


