# 💳 Credit Card Fraud Detection

## 📌 Overview
This project focuses on detecting fraudulent credit card transactions using machine learning. The dataset is highly imbalanced, and a Logistic Regression model is used with class balancing techniques to improve fraud detection performance.

---

## 🎯 Objective
- Detect fraudulent transactions  
- Handle imbalanced dataset  
- Build and evaluate a classification model  

---

## 📊 Dataset
The dataset contains:
- Transaction features (V1–V28 anonymized variables)  
- Time and Amount  
- Target variable: **Class (0 = Non-Fraud, 1 = Fraud)**  

---

## ⚙️ Tools & Technologies
- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  

---

## 🔍 Project Workflow

### 1. Data Loading
- Loaded dataset using Pandas  
- Explored structure using `.info()` and `.head()`  

### 2. Exploratory Data Analysis (EDA)
- Visualized fraud vs non-fraud distribution  
- Created correlation heatmap to understand feature relationships  

### 3. Data Preprocessing
- Scaled `Amount` and `Time` using StandardScaler  
- Dropped original columns and replaced with scaled values  
- Split data into training and testing sets  

### 4. Model Training
- Used Logistic Regression with `class_weight='balanced'`  
- Increased `max_iter` for better convergence  

### 5. Prediction & Evaluation
- Generated predictions on test data  
- Evaluated model using:
  - Confusion Matrix  
  - Classification Report  
  - Accuracy Score  

---

## 📈 Results
- Model successfully identifies fraudulent transactions  
- Handles class imbalance using weighted learning  
- Performance evaluated using classification metrics  

---

## 📊 Visualizations
- Fraud vs Non-Fraud Count Plot  
- Correlation Heatmap  
- Confusion Matrix  

---

## 💡 Key Learnings
- Handling imbalanced datasets is critical in fraud detection  
- Feature scaling improves model performance  
- Confusion matrix is essential for classification evaluation  

---

## 🚀 Future Improvements
- Use advanced models (Random Forest, XGBoost)  
- Apply SMOTE for better balancing  
- Improve recall for fraud detection