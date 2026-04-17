# 🩸 Diabetes Risk Predictor: End-to-End Machine Learning Pipeline

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/Dipuhaider/ML-Diabetes-Prediction)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-View%20Notebook-F9AB00?logo=googlecolab)](https://colab.research.google.com/drive/1oB3iEESYU56yf1mnCj7SNJDMjT1a174K?usp=sharing)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Standard-orange.svg)](https://scikit-learn.org/)

## 📌 Project Overview
This project demonstrates an end-to-end Machine Learning workflow, from raw data processing to deploying an interactive web application. The core objective is to predict the likelihood of a patient having diabetes based on diagnostic medical measurements. 

This repository showcases industry-standard ML practices, including exploratory data analysis (EDA), automated data profiling, robust preprocessing pipelines, hyperparameter tuning, and cloud model deployment.

### 🚀 Live Demo & Notebook
* **Interactive Web App:** [Play with the Model on Hugging Face](https://huggingface.co/spaces/Dipuhaider/ML-Diabetes-Prediction)
* **Model Training & EDA:** [View the Google Colab Notebook](https://colab.research.google.com/drive/1oB3iEESYU56yf1mnCj7SNJDMjT1a174K?usp=sharing)

---

## 📊 Dataset
The model was trained on the **Pima Indians Diabetes Database** sourced from Kaggle.
* **Source:** [Kaggle - Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database?resource=download)
* **Description:** The datasets consist of several medical predictor variables and one target variable (`Outcome`). Predictor variables include the number of pregnancies the patient has had, their BMI, insulin level, age, and more.

---

## 🛠️ Technical Workflow & Architecture

1. **Data Collection & Profiling:** * Loaded the Kaggle dataset and generated an automated, comprehensive EDA report using `ydata-profiling` to understand distributions and missing values.
2. **Data Preprocessing Pipeline:**
   * Handled biologically impossible zero-values (e.g., Blood Pressure = 0) by replacing them with `NaN`.
   * Implemented a `Scikit-Learn` Pipeline featuring a `SimpleImputer` (median strategy) and a `StandardScaler`.
3. **Model Selection & Training:**
   * Selected **Random Forest Classifier** for its robustness to non-linear relationships and resistance to overfitting.
   * Encapsulated both preprocessing and the model into a unified ML Pipeline to prevent data leakage.
4. **Hyperparameter Tuning & Validation:**
   * Performed 5-Fold Cross Validation.
   * Utilized `GridSearchCV` to find the optimal hyperparameters (`n_estimators`, `max_depth`, `min_samples_split`).
5. **Deployment:**
   * Exported the best model pipeline using `pickle`.
   * Built a user-friendly web interface using **Gradio**.
   * Containerized and deployed the final application to **Hugging Face Spaces**.

---

## 🧪 Testing the Application (Important Note)

When you open the [Hugging Face App](https://huggingface.co/spaces/Dipuhaider/ML-Diabetes-Prediction), the sliders and inputs are set to **default values representing a generally healthy metabolic profile**. Consequently, the model will naturally predict **✅ Low Risk (Non-Diabetic)** upon initial load.

**To test the model's ability to detect a "High Risk" patient**, input the following combination of medical metrics into the application:

* **Number of Pregnancies:** `8`
* **Glucose Level:** `185`
* **Blood Pressure:** `85`
* **Skin Thickness:** `42`
* **Insulin Level:** `300`
* **BMI:** `38.5`
* **Diabetes Pedigree Function:** `1.2`
* **Age:** `55`

With these inputs, the model will successfully cross its learned decision thresholds and predict **⚠️ High Risk (Diabetic)**.

---

## 💻 How to Run Locally

If you wish to run the Gradio interface on your local machine:

1. Clone this repository.
2. Ensure you have Python installed, then create a virtual environment:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows
