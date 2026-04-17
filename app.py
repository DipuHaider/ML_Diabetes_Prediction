import gradio as gr
import pandas as pd
import pickle
import numpy as np

# =====================
# 1. Load the Model
# =====================
with open("diabetes_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# =====================
# 2. The Logic Function
# =====================
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age):
    
    # Pack inputs into a DataFrame
    # The column names must match your CSV file exactly
    input_df = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness, 
        insulin, bmi, pedigree, age
    ]],
    columns=[
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ])
    
    # Predict (Returns 0 or 1)
    prediction = model.predict(input_df)[0]
    
    # Return formatted text result
    if prediction == 1:
        return "⚠️ Prediction: High Risk (Diabetic)"
    else:
        return "✅ Prediction: Low Risk (Non-Diabetic)"

# =====================
# 3. The App Interface
# =====================
# Defining inputs in a list to keep it clean
inputs = [
    gr.Slider(0, 20, step=1, label="Number of Pregnancies"),
    gr.Number(label="Glucose Level", value=120),
    gr.Number(label="Blood Pressure (mm Hg)", value=70),
    gr.Number(label="Skin Thickness (mm)", value=20),
    gr.Number(label="Insulin Level (mu U/ml)", value=79),
    gr.Number(label="BMI (Body Mass Index)", value=25.0),
    gr.Number(label="Diabetes Pedigree Function (Genetics Score)", value=0.5),
    gr.Number(label="Age", value=30)
]

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs=gr.Text(label="Diagnosis Result"), 
    title="Diabetes Risk Predictor",
    description="Enter the patient's medical metrics below to predict the likelihood of diabetes based on the Random Forest pipeline."
)

if __name__ == "__main__":
    app.launch(share=True)