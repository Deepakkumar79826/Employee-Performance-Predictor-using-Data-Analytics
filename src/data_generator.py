import os
import numpy as np
import pandas as pd


def generate_employee_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic HR dataset for employee performance prediction."""
    rng = np.random.default_rng(random_state)

    departments = ["Sales", "Engineering", "HR", "Finance", "Marketing", "Operations"]
    education_levels = ["High School", "Bachelor", "Master", "MBA"]
    genders = ["Male", "Female"]

    age = rng.integers(22, 60, n_samples)
    gender = rng.choice(genders, n_samples, p=[0.58, 0.42])
    department = rng.choice(departments, n_samples, p=[0.18, 0.28, 0.10, 0.12, 0.15, 0.17])
    education_level = rng.choice(education_levels, n_samples, p=[0.15, 0.50, 0.25, 0.10])
    years_at_company = np.clip(rng.normal(5, 3, n_samples), 0, 20).round(1)
    total_experience = np.clip(years_at_company + rng.normal(4, 2.5, n_samples), 0, 30).round(1)
    job_level = rng.integers(1, 6, n_samples)
    training_hours = np.clip(rng.normal(35, 12, n_samples), 5, 80).round(0)
    projects_handled = rng.integers(1, 12, n_samples)
    overtime_hours = np.clip(rng.normal(18, 10, n_samples), 0, 50).round(0)
    attendance_rate = np.clip(rng.normal(90, 6, n_samples), 70, 100).round(1)
    satisfaction_score = np.clip(rng.normal(3.4, 0.8, n_samples), 1, 5).round(1)
    last_promotion_years_ago = np.clip(rng.normal(2.5, 1.8, n_samples), 0, 10).round(1)
    remote_work_days = rng.integers(0, 6, n_samples)
    manager_rating = np.clip(rng.normal(3.3, 0.7, n_samples), 1, 5).round(1)

    # Salary depends on experience and job level with department adjustments.
    department_salary_bonus = {
        "Engineering": 12000,
        "Finance": 8000,
        "Sales": 6000,
        "Marketing": 5000,
        "Operations": 4000,
        "HR": 3000,
    }
    base_salary = 25000 + total_experience * 2200 + job_level * 6000
    monthly_salary = np.array([
        base_salary[i] + department_salary_bonus[department[i]] + rng.normal(0, 4000)
        for i in range(n_samples)
    ])
    monthly_salary = np.clip(monthly_salary, 20000, 120000).round(0)

    # Department contribution to performance.
    department_perf_bonus = {
        "Engineering": 4,
        "Sales": 3,
        "Marketing": 2,
        "Operations": 1,
        "Finance": 2,
        "HR": 1,
    }
    education_bonus = {
        "High School": -3,
        "Bachelor": 1,
        "Master": 3,
        "MBA": 4,
    }

    # Hidden continuous score that imitates true employee performance.
    performance_score = []
    for i in range(n_samples):
        score = (
            6
            + 0.18 * training_hours[i]
            + 1.25 * projects_handled[i]
            + 0.24 * attendance_rate[i]
            + 3.0 * satisfaction_score[i]
            + 3.6 * manager_rating[i]
            + 0.18 * total_experience[i]
            + department_perf_bonus[department[i]]
            + education_bonus[education_level[i]]
            + 0.00002 * monthly_salary[i]
            - 0.28 * overtime_hours[i]
            - 0.7 * last_promotion_years_ago[i]
            + rng.normal(0, 2)
        )
        performance_score.append(score)

    performance_score = np.clip(np.array(performance_score), 30, 100).round(1)

    # Create multiclass label.
    performance_label = pd.cut(
        performance_score,
        bins=[0, 55, 72, 100],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)

    df = pd.DataFrame(
        {
            "employee_id": [f"EMP{1000+i}" for i in range(n_samples)],
            "age": age,
            "gender": gender,
            "department": department,
            "education_level": education_level,
            "years_at_company": years_at_company,
            "total_experience": total_experience,
            "job_level": job_level,
            "monthly_salary": monthly_salary,
            "training_hours": training_hours,
            "projects_handled": projects_handled,
            "overtime_hours": overtime_hours,
            "attendance_rate": attendance_rate,
            "satisfaction_score": satisfaction_score,
            "last_promotion_years_ago": last_promotion_years_ago,
            "remote_work_days": remote_work_days,
            "manager_rating": manager_rating,
            "performance_score": performance_score,
            "performance_label": performance_label,
        }
    )

    # Add a few missing values to simulate real-world dirty data.
    for col in ["training_hours", "satisfaction_score", "manager_rating", "monthly_salary"]:
        missing_idx = rng.choice(df.index, size=max(5, n_samples // 50), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


def save_dataset(output_path: str = "data/employee_performance_data.csv", n_samples: int = 1000) -> pd.DataFrame:
    df = generate_employee_data(n_samples=n_samples)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    dataset = save_dataset()
    print("Synthetic dataset generated successfully.")
    print(dataset.head())
