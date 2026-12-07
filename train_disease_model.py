import json
import os
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Curated clinical symptom-to-disease knowledge base.
# Each disease has core symptoms (high probability) and secondary symptoms (moderate probability).
DISEASE_PROFILES = {
    "Common Cold": {
        "core": ["runny_nose", "sneezing", "sore_throat", "nasal_congestion"],
        "secondary": ["mild_fever", "cough", "fatigue", "headache", "watery_eyes"],
        "description": "A mild viral infection of the nose and throat (upper respiratory tract).",
        "precautions": ["Rest adequately", "Stay hydrated with warm fluids", "Wash hands frequently", "Avoid close contact with others"],
    },
    "Influenza (Flu)": {
        "core": ["high_fever", "body_ache", "chills", "fatigue", "cough"],
        "secondary": ["headache", "sore_throat", "runny_nose", "loss_of_appetite", "sweating"],
        "description": "A contagious respiratory illness caused by influenza viruses.",
        "precautions": ["Get plenty of rest", "Drink fluids", "Monitor fever", "Consult a doctor if breathing worsens"],
    },
    "COVID-19": {
        "core": ["fever", "dry_cough", "fatigue", "loss_of_taste_or_smell"],
        "secondary": ["shortness_of_breath", "sore_throat", "body_ache", "headache", "diarrhea"],
        "description": "A respiratory illness caused by the SARS-CoV-2 virus.",
        "precautions": ["Isolate from others", "Monitor oxygen saturation", "Stay hydrated", "Seek medical care if breathless"],
    },
    "Migraine": {
        "core": ["severe_headache", "throbbing_head_pain", "sensitivity_to_light", "nausea"],
        "secondary": ["sensitivity_to_sound", "blurred_vision", "vomiting", "dizziness"],
        "description": "A neurological condition characterized by intense, debilitating headaches.",
        "precautions": ["Rest in a dark, quiet room", "Apply a cold or warm compress", "Stay hydrated", "Track triggers"],
    },
    "Tension Headache": {
        "core": ["headache", "neck_stiffness", "shoulder_pain"],
        "secondary": ["fatigue", "irritability", "difficulty_concentrating"],
        "description": "The most common type of headache, often linked to stress or muscle tension.",
        "precautions": ["Practice relaxation techniques", "Improve posture", "Take screen breaks", "Stay hydrated"],
    },
    "Gastroenteritis (Stomach Flu)": {
        "core": ["diarrhea", "nausea", "vomiting", "stomach_cramps"],
        "secondary": ["mild_fever", "dehydration", "loss_of_appetite", "fatigue", "headache"],
        "description": "An intestinal infection marked by watery diarrhea, cramps, and nausea.",
        "precautions": ["Drink oral rehydration solution (ORS)", "Eat bland foods", "Avoid dairy and caffeine", "Rest"],
    },
    "Food Poisoning": {
        "core": ["vomiting", "diarrhea", "stomach_cramps", "nausea"],
        "secondary": ["fever", "chills", "weakness", "dehydration"],
        "description": "Illness caused by eating contaminated food.",
        "precautions": ["Sip water or ORS frequently", "Avoid solid food until vomiting stops", "Seek care if blood in stool or high fever"],
    },
    "Acid Reflux (GERD)": {
        "core": ["heartburn", "acid_regurgitation", "chest_discomfort"],
        "secondary": ["bloating", "nausea", "sore_throat", "dry_cough", "difficulty_swallowing"],
        "description": "A digestive condition where stomach acid irritates the food pipe lining.",
        "precautions": ["Avoid spicy and fatty foods", "Do not lie down immediately after meals", "Eat smaller portions"],
    },
    "Peptic Ulcer": {
        "core": ["burning_stomach_pain", "bloating", "heartburn", "nausea"],
        "secondary": ["loss_of_appetite", "vomiting", "indigestion", "weight_loss"],
        "description": "Sores that develop on the inside lining of the stomach or upper small intestine.",
        "precautions": ["Avoid NSAIDs unless prescribed", "Limit caffeine and alcohol", "Eat smaller, frequent meals"],
    },
    "Type 2 Diabetes": {
        "core": ["frequent_urination", "excessive_thirst", "fatigue", "blurred_vision"],
        "secondary": ["increased_hunger", "slow_healing_wounds", "weight_loss", "tingling_hands_or_feet"],
        "description": "A chronic condition affecting how the body processes blood sugar (glucose).",
        "precautions": ["Monitor blood glucose regularly", "Follow a low-glycemic diet", "Exercise regularly", "Consult an endocrinologist"],
    },
    "Hypertension (High Blood Pressure)": {
        "core": ["headache", "dizziness", "chest_discomfort"],
        "secondary": ["blurred_vision", "shortness_of_breath", "nosebleed", "fatigue"],
        "description": "A condition in which the force of the blood against artery walls is consistently too high.",
        "precautions": ["Reduce sodium/salt intake", "Exercise regularly", "Monitor blood pressure", "Manage stress"],
    },
    "Anemia": {
        "core": ["fatigue", "weakness", "pale_skin", "dizziness"],
        "secondary": ["shortness_of_breath", "cold_hands_and_feet", "headache", "fast_heartbeat"],
        "description": "A condition where you lack enough healthy red blood cells to carry oxygen.",
        "precautions": ["Eat iron-rich foods (spinach, lentils, lean meat)", "Include Vitamin C for absorption", "Get a CBC blood test"],
    },
    "Asthma": {
        "core": ["wheezing", "shortness_of_breath", "chest_tightness", "cough"],
        "secondary": ["difficulty_sleeping", "fatigue", "rapid_breathing"],
        "description": "A chronic condition in which airways narrow and swell, producing extra mucus.",
        "precautions": ["Avoid smoke, dust, and allergens", "Keep rescue inhaler accessible", "Follow your asthma action plan"],
    },
    "Bronchitis": {
        "core": ["persistent_cough", "mucus_production", "chest_discomfort", "fatigue"],
        "secondary": ["shortness_of_breath", "mild_fever", "chills", "sore_throat", "wheezing"],
        "description": "Inflammation of the lining of the bronchial tubes.",
        "precautions": ["Drink warm fluids", "Use a humidifier", "Avoid smoking and irritants", "Rest"],
    },
    "Pneumonia": {
        "core": ["high_fever", "cough", "shortness_of_breath", "chest_pain_when_breathing"],
        "secondary": ["chills", "sweating", "fatigue", "mucus_production", "nausea"],
        "description": "An infection that inflames the air sacs in one or both lungs.",
        "precautions": ["Seek prompt medical evaluation", "Stay hydrated", "Complete prescribed antibiotics if bacterial"],
    },
    "Sinusitis": {
        "core": ["facial_pain_or_pressure", "nasal_congestion", "headache", "runny_nose"],
        "secondary": ["loss_of_taste_or_smell", "sore_throat", "cough", "fatigue", "bad_breath"],
        "description": "Inflammation or swelling of the tissue lining the sinuses.",
        "precautions": ["Use saline nasal spray", "Inhale steam", "Stay hydrated", "Rest"],
    },
    "Allergic Rhinitis (Allergies)": {
        "core": ["sneezing", "itchy_eyes", "runny_nose", "nasal_congestion"],
        "secondary": ["watery_eyes", "itchy_throat", "fatigue"],
        "description": "An allergic response to airborne allergens like pollen, dust mites, or pet dander.",
        "precautions": ["Avoid known allergens", "Keep windows closed during high pollen", "Use saline rinses"],
    },
    "Urinary Tract Infection (UTI)": {
        "core": ["burning_urination", "frequent_urination", "cloudy_or_strong_urine"],
        "secondary": ["pelvic_pain", "mild_fever", "back_pain", "fatigue"],
        "description": "An infection in any part of the urinary system (kidneys, bladder, urethra).",
        "precautions": ["Drink plenty of water", "Do not hold urine", "Consult a doctor for urine culture/antibiotics"],
    },
    "Kidney Stones": {
        "core": ["severe_back_or_side_pain", "pain_while_urinating", "blood_in_urine"],
        "secondary": ["nausea", "vomiting", "frequent_urination", "fever", "chills"],
        "description": "Hard deposits made of minerals and salts that form inside the kidneys.",
        "precautions": ["Drink plenty of water", "Limit high-oxalate foods and excess salt", "Seek medical care for severe pain"],
    },
    "Dengue Fever": {
        "core": ["high_fever", "severe_headache", "pain_behind_eyes", "joint_pain", "muscle_pain"],
        "secondary": ["skin_rash", "nausea", "vomiting", "fatigue", "mild_bleeding"],
        "description": "A mosquito-borne viral infection causing high flu-like fever and severe body aches.",
        "precautions": ["Stay hydrated (ORS, coconut water)", "Monitor platelet count", "Avoid NSAIDs/aspirin unless advised by doctor"],
    },
    "Typhoid Fever": {
        "core": ["prolonged_high_fever", "stomach_pain", "weakness", "loss_of_appetite"],
        "secondary": ["headache", "constipation", "diarrhea", "skin_rash", "body_ache"],
        "description": "A bacterial infection caused by Salmonella Typhi, spread through contaminated food/water.",
        "precautions": ["Drink boiled/safe water", "Eat soft, easily digestible foods", "Seek medical care for antibiotics"],
    },
    "Malaria": {
        "core": ["high_fever", "chills", "sweating", "headache"],
        "secondary": ["nausea", "vomiting", "body_ache", "fatigue", "anemia_pallor"],
        "description": "A mosquito-borne parasitic disease characterized by cyclical fever and chills.",
        "precautions": ["Get a blood smear/rapid test immediately", "Stay hydrated", "Complete prescribed antimalarial therapy"],
    },
    "Jaundice / Hepatitis": {
        "core": ["yellow_skin_or_eyes", "dark_urine", "fatigue", "stomach_pain"],
        "secondary": ["nausea", "vomiting", "loss_of_appetite", "pale_stool", "mild_fever"],
        "description": "Liver inflammation or bilirubin buildup causing yellowing of skin and eyes.",
        "precautions": ["Avoid alcohol and fatty/fried foods", "Eat light, carbohydrate-rich meals", "Consult a physician promptly"],
    },
    "Hypothyroidism": {
        "core": ["fatigue", "weight_gain", "cold_sensitivity", "dry_skin"],
        "secondary": ["constipation", "hair_loss", "muscle_weakness", "depression_or_low_mood", "puffy_face"],
        "description": "A condition in which the thyroid gland does not produce enough thyroid hormones.",
        "precautions": ["Get a TSH blood test", "Take prescribed thyroid hormone consistently", "Eat a balanced diet"],
    },
    "Hyperthyroidism": {
        "core": ["weight_loss", "fast_heartbeat", "heat_sensitivity", "anxiety_or_nervousness"],
        "secondary": ["sweating", "tremors", "frequent_bowel_movements", "difficulty_sleeping", "fatigue"],
        "description": "Overactive thyroid gland producing excessive thyroid hormones.",
        "precautions": ["Consult an endocrinologist", "Limit excess iodine/caffeine", "Monitor heart rate"],
    },
    "Arthritis": {
        "core": ["joint_pain", "joint_stiffness", "joint_swelling"],
        "secondary": ["reduced_range_of_motion", "warmth_around_joint", "fatigue"],
        "description": "Swelling and tenderness of one or more joints.",
        "precautions": ["Do gentle low-impact exercise", "Maintain a healthy weight", "Use warm/cold therapy"],
    },
    "Eczema (Dermatitis)": {
        "core": ["itchy_skin", "skin_rash", "dry_skin", "red_patches"],
        "secondary": ["flaking_skin", "skin_swelling", "cracked_skin"],
        "description": "A condition that makes skin red, dry, and itchy.",
        "precautions": ["Moisturize regularly with fragrance-free creams", "Avoid harsh soaps", "Avoid scratching"],
    },
    "Conjunctivitis (Pink Eye)": {
        "core": ["red_eyes", "itchy_eyes", "watery_eyes", "eye_discharge"],
        "secondary": ["sensitivity_to_light", "gritty_feeling_in_eyes", "swollen_eyelids"],
        "description": "Inflammation or infection of the transparent membrane lining the eyelid.",
        "precautions": ["Wash hands often", "Avoid rubbing eyes", "Do not share towels or pillows"],
    },
    "Anxiety Disorder": {
        "core": ["excessive_worry", "restlessness", "fast_heartbeat", "difficulty_sleeping"],
        "secondary": ["sweating", "tremors", "fatigue", "difficulty_concentrating", "shortness_of_breath"],
        "description": "Persistent, excessive worry that interferes with daily activities.",
        "precautions": ["Practice deep breathing and mindfulness", "Limit caffeine", "Maintain regular sleep", "Seek professional support"],
    },
    "Vertigo (BPPV)": {
        "core": ["dizziness", "spinning_sensation", "loss_of_balance"],
        "secondary": ["nausea", "vomiting", "ringing_in_ears", "headache"],
        "description": "A sensation of spinning or loss of balance often caused by inner ear issues.",
        "precautions": ["Move head slowly", "Sit down immediately when dizzy", "Avoid sudden position changes", "Consult an ENT"],
    },
}


def format_symptom_label(symptom_key: str) -> str:
    return symptom_key.replace("_", " ").title()


def generate_dataset(samples_per_disease: int = 120, seed: int = 42):
    rng = random.Random(seed)
    all_symptoms = sorted(
        {
            s
            for profile in DISEASE_PROFILES.values()
            for s in (profile["core"] + profile["secondary"])
        }
    )

    rows = []
    for disease, profile in DISEASE_PROFILES.items():
        core = profile["core"]
        secondary = profile["secondary"]
        other_symptoms = [s for s in all_symptoms if s not in core and s not in secondary]

        for _ in range(samples_per_disease):
            row = {s: 0 for s in all_symptoms}
            # Activate most core symptoms (at least 2, or all if <= 2)
            min_core = min(2, len(core))
            k_core = rng.randint(min_core, len(core))
            for s in rng.sample(core, k_core):
                row[s] = 1

            # Activate some secondary symptoms
            if secondary:
                k_sec = rng.randint(0, min(3, len(secondary)))
                for s in rng.sample(secondary, k_sec):
                    row[s] = 1

            # Small chance of 1 noisy unrelated symptom (realistic clinical noise)
            if other_symptoms and rng.random() < 0.15:
                row[rng.choice(other_symptoms)] = 1

            row["Disease"] = disease
            rows.append(row)

    df = pd.DataFrame(rows)
    return df, all_symptoms


def main():
    print("Generating symptom-disease dataset...")
    df, all_symptoms = generate_dataset(samples_per_disease=150, seed=42)
    X = df[all_symptoms]
    y = df["Disease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training RandomForest on {len(X_train)} samples, {len(all_symptoms)} symptoms, {y.nunique()} diseases...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Disease Prediction Model Test Accuracy: {acc:.4f}")

    # Save model & metadata
    joblib.dump(clf, os.path.join(MODEL_DIR, "disease_model.pkl"))
    with open(os.path.join(MODEL_DIR, "disease_symptoms.json"), "w", encoding="utf-8") as f:
        json.dump(
            [{"key": s, "label": format_symptom_label(s)} for s in all_symptoms],
            f,
            indent=2,
        )

    disease_info = {
        disease: {
            "description": profile["description"],
            "precautions": profile["precautions"],
            "core_symptoms": [format_symptom_label(s) for s in profile["core"]],
        }
        for disease, profile in DISEASE_PROFILES.items()
    }
    with open(os.path.join(MODEL_DIR, "disease_info.json"), "w", encoding="utf-8") as f:
        json.dump(disease_info, f, indent=2)

    print("Saved disease_model.pkl, disease_symptoms.json, and disease_info.json.")


if __name__ == "__main__":
    main()
