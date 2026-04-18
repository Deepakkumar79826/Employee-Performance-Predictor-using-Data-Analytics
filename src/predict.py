import joblib
import pandas as pd


def predict_new_employee(model_path: str, encoder_path: str, employee_dict: dict):
    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)

    sample_df = pd.DataFrame([employee_dict])
    pred_encoded = model.predict(sample_df)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    if hasattr(model.named_steps["model"], "predict_proba"):
        proba = model.predict_proba(sample_df)[0]
        class_probs = {
            label_encoder.inverse_transform([i])[0]: round(float(prob), 4)
            for i, prob in enumerate(proba)
        }
    else:
        class_probs = {}

    return pred_label, class_probs

