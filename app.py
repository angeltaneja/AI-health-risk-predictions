from flask import Flask, render_template, request, redirect, url_for, flash
import difflib
import json
import re
import pandas as pd
import numpy as np
import joblib
import os
import torch
import torch.nn as nn
from werkzeug.utils import secure_filename
# Import SHAP explainer module (local)
import explainability
import rag_engine

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "healthai-dev-secret-key")

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.txt")
DL_MODEL_PATH = os.path.join(MODEL_DIR, "best_model_dl.pth")

# Define PyTorch Model (Same structure)
class SimpleNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, output_dim)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

# Global Variables
model = None
scaler = None
model_type = "Unknown"

DISEASE_MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.pkl")
DISEASE_SYMPTOMS_PATH = os.path.join(MODEL_DIR, "disease_symptoms.json")
DISEASE_INFO_PATH = os.path.join(MODEL_DIR, "disease_info.json")

disease_model = None
disease_symptoms = []
disease_info = {}

def load_resources():
    global model, scaler, model_type
    
    # Load Scaler
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
    
    # Check Model Type
    meta_path = os.path.join(MODEL_DIR, "model_metadata.txt")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            model_type = f.read().strip()
            
    print(f"Loading Model: {model_type}")
            
    if model_type == "NeuralNetwork" and os.path.exists(DL_MODEL_PATH):
        # We need input dim. Assuming 9 or 10 based on preprocessing.
        # Let's try to load scaler to infer dim?
        input_dim = 10 # Default base_cols length
        if scaler:
            input_dim = scaler.n_features_in_
            
        model = SimpleNN(input_dim, 3)
        model.load_state_dict(torch.load(DL_MODEL_PATH))
        model.eval()
    elif os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

    global disease_model, disease_symptoms, disease_info
    if os.path.exists(DISEASE_MODEL_PATH):
        disease_model = joblib.load(DISEASE_MODEL_PATH)
    if os.path.exists(DISEASE_SYMPTOMS_PATH):
        with open(DISEASE_SYMPTOMS_PATH, "r", encoding="utf-8") as f:
            disease_symptoms = json.load(f)
    if os.path.exists(DISEASE_INFO_PATH):
        with open(DISEASE_INFO_PATH, "r", encoding="utf-8") as f:
            disease_info = json.load(f)



# Determine Risk Level Text
RISK_MAP = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
RISK_CLASS = {0: "risk-low", 1: "risk-medium", 2: "risk-high"}
BG_CLASS = {0: "bg-success", 1: "bg-warning", 2: "bg-danger"}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("form.html")
    
    global model, scaler
    if model is None:
        load_resources()
        if model is None:
            return "Model not loaded. Please train first."

    # Get Data
    try:
        age_raw = float(request.form.get("age", 30))
        sex = int(request.form.get("sex", 0))
        bmi = float(request.form.get("bmi", 25))
        bp = float(request.form.get("bp", 120))
        chol = float(request.form.get("chol", 200))
        glucose = float(request.form.get("glucose", 100))
        
        smoker = 1 if request.form.get("smoker") else 0
        phys_activity = 1 if request.form.get("phy_activity") else 0
        heart_disease = 1 if request.form.get("heart_disease") else 0
        stroke = 1 if request.form.get("stroke") else 0
        
        # Alcohol is collected but not in base model (BRFSS used HvyAlcohol but prep dropped it? 
        # Actually preprocessing.py excluded Alcohol from `base_cols`.
        # So we ignore it for prediction input x.
        
        # Derived Features mapping to Model Schema
        # Schema: ['Age_Unified', 'Sex', 'BMI', 'HighBP', 'HighChol', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'Diabetes', 'PhysActivity']
        
        high_bp = 1 if bp > 130 else 0
        high_chol = 1 if chol > 240 else 0
        diabetes = 1 if glucose > 125 else 0
        
        features = np.array([
            [age_raw, sex, bmi, high_bp, high_chol, smoker, diabetes, phys_activity]
        ])
        
        feature_names = ['Age', 'Sex', 'BMI', 'HighBP', 'HighChol', 'Smoker', 'Diabetes', 'PhysActivity']

        # Scale
        if scaler:
            features_scaled = scaler.transform(features)
        else:
            features_scaled = features

        # Predict
        if model_type == "NeuralNetwork":
            with torch.no_grad():
                out = model(torch.FloatTensor(features_scaled))
                probs = torch.softmax(out, dim=1).numpy()[0]
                pred_class = int(np.argmax(probs))
        else:
            pred_class = int(model.predict(features_scaled)[0])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features_scaled)[0]
            else:
                probs = [0, 0, 0]
                probs[pred_class] = 1.0

        # Clinical Overrides
        # If user has history of Heart Disease or Stroke, they are clinically High Risk regardless of biomarkers
        # This acts as a safety layer on top of ML
        if heart_disease or stroke:
            pred_class = 2 # High Risk
            # Adjust probs to reflect this certainty
            probs = [0.05, 0.05, 0.90] # 90% High Risk custom prob

        # High Risk Prob
        high_risk_prob = round(probs[2] * 100, 1) if len(probs) > 2 else 0
        
        risk_level = RISK_MAP.get(pred_class, "Unknown")
        risk_cl = RISK_CLASS.get(pred_class, "")
        bg_cl = BG_CLASS.get(pred_class, "")
        
        # Suggestions
        suggestions = []
        if bmi > 25: suggestions.append("Your BMI indicates you are overweight. Consider a balanced diet.")
        if high_bp: suggestions.append("Your Blood Pressure is elevated. Monitor it regularly.")
        if high_chol: suggestions.append("Cholesterol levels are high. Reduce saturated fats.")
        if smoker: suggestions.append("Smoking significantly increases health risk. Consider quitting.")
        if diabetes: suggestions.append("Glucose levels suggest diabetes risk. Consult a doctor.")
        if phys_activity == 0: suggestions.append("Regular physical activity can lower your risk.")
        if not suggestions: suggestions.append("Great job! Maintain your healthy lifestyle.")

        # Explainability (Simplified)
        # We can't run SHAP easily for single instance on lightweight app without loading full background.
        # We will use "Feature Contribution" based on simple rules or Model coeff if Linear.
        # For Tree, we can print top features that match High Risk criteria.
        
        explanation = []
        # Rule-based logic for explanation (faster and robust for demo)
        if high_bp: explanation.append(("High Blood Pressure", "+Risk"))
        if diabetes: explanation.append(("Diabetes Indicator", "+Risk"))
        if smoker: explanation.append(("Smoking", "+Risk"))
        if bmi > 30: explanation.append(("Obesity (BMI > 30)", "+Risk"))
        if heart_disease: explanation.append(("History of Heart Disease", "+Risk"))
        if stroke: explanation.append(("History of Stroke", "+Risk"))
        if not explanation: explanation.append(("No major risk factors detected", "Low"))

        return render_template("result.html", 
                               risk_level=risk_level, 
                               risk_class=risk_cl, 
                               probability=high_risk_prob, 
                               bg_class=bg_cl,
                               explanation=explanation,
                               suggestions=suggestions)

    except Exception as e:
        return f"Error: {e}"

@app.route("/dashboard")
def dashboard():
    metrics = "Metrics not available."
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = f.read()
    return render_template("dashboard.html", metrics=metrics)


def _match_free_text_symptoms(free_text: str, symptom_keys: list) -> list:
    """Map comma-separated or natural free-text symptoms to known model symptom keys."""
    if not free_text.strip():
        return []
    matched = []
    parts = [p.strip().lower() for p in re.split(r"[,;\n]+", free_text) if p.strip()]
    normalized_map = {k.replace("_", " "): k for k in symptom_keys}

    for part in parts:
        # Exact or substring match
        found = False
        for label, key in normalized_map.items():
            if part == label or part in label or label in part:
                matched.append(key)
                found = True
        if not found:
            close = difflib.get_close_matches(part, list(normalized_map.keys()), n=1, cutoff=0.65)
            if close:
                matched.append(normalized_map[close[0]])
    return list(dict.fromkeys(matched))


@app.route("/disease", methods=["GET", "POST"])
def disease():
    global disease_model, disease_symptoms, disease_info
    if disease_model is None or not disease_symptoms:
        load_resources()

    if request.method == "GET":
        return render_template(
            "disease.html",
            symptoms=disease_symptoms,
            selected_symptoms=[],
            free_text="",
            predictions=None,
            error=None,
        )

    selected = request.form.getlist("symptoms")
    free_text = request.form.get("free_text", "").strip()
    symptom_keys = [s["key"] for s in disease_symptoms]

    extra_matched = _match_free_text_symptoms(free_text, symptom_keys)
    combined = list(dict.fromkeys(selected + extra_matched))

    if not combined:
        return render_template(
            "disease.html",
            symptoms=disease_symptoms,
            selected_symptoms=[],
            free_text=free_text,
            predictions=None,
            error="Please select at least one symptom or type your symptoms in the box.",
        )

    vector = np.array([[1 if k in combined else 0 for k in symptom_keys]])
    probs = disease_model.predict_proba(vector)[0]
    classes = disease_model.classes_
    top_indices = np.argsort(probs)[::-1][:3]

    predictions = []
    for idx in top_indices:
        d_name = str(classes[idx])
        prob_pct = round(float(probs[idx]) * 100, 1)
        info = disease_info.get(d_name, {})
        predictions.append({
            "disease": d_name,
            "probability": prob_pct,
            "description": info.get("description", ""),
            "precautions": info.get("precautions", []),
            "core_symptoms": info.get("core_symptoms", []),
        })

    matched_labels = [k.replace("_", " ").title() for k in combined]
    return render_template(
        "disease.html",
        symptoms=disease_symptoms,
        selected_symptoms=combined,
        matched_labels=matched_labels,
        free_text=free_text,
        predictions=predictions,
        error=None,
    )


@app.route("/rag", methods=["GET", "POST"])
def rag():
    disease_param = request.args.get("disease", "").strip()
    documents = rag_engine.list_documents()
    rag_result = None
    upload_message = None
    error = None

    question = request.form.get("question", "").strip() if request.method == "POST" else ""
    if not question and disease_param:
        question = f"What medicines, foods to eat, and foods to avoid are recommended for {disease_param}?"
    selected_source = request.form.get("source_filter", "ALL") if request.method == "POST" else "ALL"

    if request.method == "POST":
        action = request.form.get("action", "ask")

        if action == "upload":
            file = request.files.get("pdf_file")
            if not file or not file.filename:
                error = "Please choose a PDF file to upload."
            elif not file.filename.lower().endswith(".pdf"):
                error = "Only .pdf files are supported."
            else:
                safe_name = secure_filename(file.filename)
                save_path = os.path.join(rag_engine.UPLOAD_DIR, safe_name)
                file.save(save_path)
                try:
                    pages, chunks = rag_engine.add_pdf(save_path, safe_name)
                    upload_message = f"Uploaded '{safe_name}' ({pages} pages, {chunks} indexed chunks)."
                    documents = rag_engine.list_documents()
                except Exception as exc:
                    error = f"Failed to process PDF: {exc}"

        elif action == "ask":
            api_key = request.form.get("api_key", "").strip()
            disease_ctx = request.form.get("disease_context", "").strip() or disease_param
            if not documents:
                error = "Please upload at least one PDF first so the RAG system can search it."
            else:
                rag_result = rag_engine.query_rag(
                    query=question,
                    disease=disease_ctx,
                    source_filter=selected_source,
                    api_key=api_key,
                )

    return render_template(
        "rag.html",
        documents=documents,
        disease_param=disease_param,
        question=question,
        selected_source=selected_source,
        rag_result=rag_result,
        upload_message=upload_message,
        error=error,
    )


@app.route("/rag/delete/<path:filename>", methods=["POST"])
def rag_delete(filename):
    rag_engine.delete_document(secure_filename(filename))
    return redirect(url_for("rag"))

if __name__ == "__main__":
    load_resources()
    app.run(debug=True, port=5000)
