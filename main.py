import os
from pprint import pprint
from src.data_generator import save_dataset
from src.preprocess import load_data, prepare_train_test_data, save_label_encoder
from src.train_model import build_model, train_model, save_model
from src.evaluate import evaluate_model
from src.predict import predict_new_employee
from src.visualize import create_visualizations
from src.utils import save_text_report


DATA_PATH = "data/employee_performance_data.csv"
MODEL_PATH = "models/performance_predictor.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
OUTPUT_DIR = "outputs"


def main():
    print("=" * 60)
    print("EMPLOYEE PERFORMANCE PREDICTOR USING DATA ANALYTICS")
    print("=" * 60)

    # Step 1: Generate and save synthetic dataset.
    print("\n[1] Generating synthetic employee dataset...")
    df = save_dataset(DATA_PATH, n_samples=1200)
    print(df.head())

    # Step 2: Load and prepare data.
    print("\n[2] Loading and preprocessing data...")
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test, preprocessor, metadata = prepare_train_test_data(df)

    # Step 3: Visualizations for EDA.
    print("\n[3] Creating EDA visualizations...")
    create_visualizations(df, OUTPUT_DIR)

    # Step 4: Build and train model.
    print("\n[4] Training classification model...")
    pipeline = build_model(preprocessor)
    trained_model = train_model(pipeline, X_train, y_train)

    # Step 5: Save model artifacts.
    print("\n[5] Saving model and label encoder...")
    save_model(trained_model, MODEL_PATH)
    save_label_encoder(metadata["label_encoder"], ENCODER_PATH)

    # Step 6: Evaluate model.
    print("\n[6] Evaluating model...")
    metrics = evaluate_model(
        trained_model,
        X_test,
        y_test,
        metadata["label_encoder"],
        output_dir=OUTPUT_DIR,
    )
    pprint(metrics)

    report_text = (
        "Employee Performance Predictor - Final Summary\n"
        + "Accuracy: " + str(metrics["accuracy"]) + "\n"
        + "Outputs generated in outputs/ folder.\n"
        + "Model saved in models/ folder.\n"
    )
    save_text_report(report_text, os.path.join(OUTPUT_DIR, "summary.txt"))

    # Step 7: Predict performance for a new employee profile.
    print("\n[7] Predicting a new employee sample...")
    new_employee = {
        "age": 30,
        "gender": "Female",
        "department": "Engineering",
        "education_level": "Master",
        "years_at_company": 3.0,
        "total_experience": 6.0,
        "job_level": 2,
        "monthly_salary": 65000,
        "training_hours": 42,
        "projects_handled": 6,
        "overtime_hours": 8,
        "attendance_rate": 96.0,
        "satisfaction_score": 4.4,
        "last_promotion_years_ago": 1.0,
        "remote_work_days": 2,
        "manager_rating": 4.5,
    }

    pred_label, class_probs = predict_new_employee(MODEL_PATH, ENCODER_PATH, new_employee)
    print("Predicted Performance Category:", pred_label)
    print("Class Probabilities:")
    pprint(class_probs)

    print("\nProject run completed successfully.")
    print("Check the data/, models/, and outputs/ folders.")


if __name__ == "__main__":
    main()
