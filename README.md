# Heart Disease Risk Prediction - Comprehensive ML Pipeline

![Heart](https://img.icons8.com/color/48/000000/heart-health.png)

## **Project Overview**
This project delivers a **full machine learning pipeline** to analyze, predict, and evaluate heart disease risks using the **Heart Disease UCI Dataset**. The workflow includes **data preprocessing, feature selection, dimensionality reduction, supervised and unsupervised learning, model evaluation, and export** for deployment.  

Our goal is to provide a robust, reproducible machine learning solution that combines classification and clustering techniques for deeper insights into heart disease patterns.

---

## **Objectives**
- Perform **data preprocessing & cleaning**, handling missing values and scaling features.
- Apply **dimensionality reduction (PCA)** to retain key information.
- Implement **feature selection** using ML-based techniques and statistical tests.
- Train **supervised learning models** for heart disease prediction:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Support Vector Machine (SVM)
- Apply **unsupervised learning models** for pattern discovery:
  - K-Means Clustering
  - Hierarchical Clustering
- Optimize models via **hyperparameter tuning** using GridSearchCV and RandomizedSearchCV.
- Export a **reproducible model pipeline** (`.pkl`) for deployment.

---

## **Tools & Libraries**
- **Programming Language:** Python
- **Data Handling & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Dimensionality Reduction & Feature Selection:** PCA, Recursive Feature Elimination (RFE), Chi-Square Test
- **Supervised Models:** Logistic Regression, Decision Tree, Random Forest, SVM
- **Unsupervised Models:** K-Means, Agglomerative (Hierarchical) Clustering
- **Model Export:** Joblib / Pickle

---

## **Project Workflow**

### **1. Data Preprocessing & Cleaning**
- Load Heart Disease UCI dataset.
- Handle missing values and encode categorical variables.
- Standardize numerical features using `StandardScaler`.
- Conduct exploratory data analysis (EDA) with histograms, correlation heatmaps, and boxplots.

**Deliverable:** Cleaned and ready-to-use dataset.

---

### **2. Dimensionality Reduction - PCA**
- Reduce feature dimensionality while maintaining variance.
- Determine the optimal number of principal components.
- Visualize variance retained per component.

**Deliverable:** PCA-transformed dataset and variance plots.

---

### **3. Feature Selection**
- Rank features using Random Forest feature importance.
- Apply Recursive Feature Elimination (RFE) to select key predictors.
- Perform Chi-Square Test for feature significance.

**Deliverable:** Dataset with selected features and feature importance visualization.

---

### **4. Supervised Learning - Classification**
- Split dataset: 80% training, 20% testing.
- Train models: Logistic Regression, Decision Tree, Random Forest, SVM.
- Evaluate using:
  - Accuracy, Precision, Recall, F1-score
  - ROC Curve & AUC Score

**Deliverable:** Trained models with performance metrics.

---

### **5. Unsupervised Learning - Clustering**
- Apply **K-Means Clustering** (determine optimal K with elbow method).
- Perform **Hierarchical Clustering** (dendrogram analysis).
- Compare clusters against actual labels.

**Deliverable:** Clustered data with visualizations.

---

### **6. Hyperparameter Tuning**
- Optimize models using `GridSearchCV` and `RandomizedSearchCV`.
- Compare optimized models with baseline performance.

**Deliverable:** Best-performing model with optimized hyperparameters.

---

### **7. Model Export & Deployment**
- Save the trained model and scaler as a **reproducible pipeline**:
  - `final_model.pkl` → trained supervised model
  - `scaler.pkl` → standardization scaler
  - `final_pipeline.pkl` → combined pipeline (scaler + model)

**Deliverable:** Fully exported `.pkl` pipeline ready for deployment.

---

## **8. Evaluation Metrics**
- **Supervised Models:** Accuracy, Precision, Recall, F1-score, AUC
- **Unsupervised Models:** Confusion matrices for mapped clusters, Silhouette scores
- Metrics are stored in `results/evaluation_metrics.txt`.

---

## **Dataset**
- **Heart Disease UCI Dataset**
- [📌 Dataset Link](https://archive.ics.uci.edu/ml/datasets/heart+Disease)

---

## **Project Structure**
