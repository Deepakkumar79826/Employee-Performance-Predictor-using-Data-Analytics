import os
import pandas as pd
import matplotlib.pyplot as plt


def create_visualizations(df: pd.DataFrame, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Performance label distribution
    plt.figure(figsize=(7, 5))
    df["performance_label"].value_counts().plot(kind="bar")
    plt.title("Employee Performance Category Distribution")
    plt.xlabel("Performance Category")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "performance_distribution.png"), dpi=200)
    plt.close()

    # 2. Salary vs performance score
    plt.figure(figsize=(7, 5))
    plt.scatter(df["monthly_salary"], df["performance_score"], alpha=0.6)
    plt.title("Salary vs Performance Score")
    plt.xlabel("Monthly Salary")
    plt.ylabel("Performance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "salary_vs_performance.png"), dpi=200)
    plt.close()

    # 3. Department wise average performance score
    dept_avg = df.groupby("department")["performance_score"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    dept_avg.plot(kind="bar")
    plt.title("Department-wise Average Performance Score")
    plt.xlabel("Department")
    plt.ylabel("Average Performance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "department_avg_performance.png"), dpi=200)
    plt.close()

    # 4. Attendance vs performance score
    plt.figure(figsize=(7, 5))
    plt.scatter(df["attendance_rate"], df["performance_score"], alpha=0.6)
    plt.title("Attendance Rate vs Performance Score")
    plt.xlabel("Attendance Rate")
    plt.ylabel("Performance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "attendance_vs_performance.png"), dpi=200)
    plt.close()

    # 5. Correlation heatmap for numeric columns using matplotlib only.
    numeric_df = df.select_dtypes(include=["int64", "float64"]).copy()
    corr = numeric_df.corr()

    plt.figure(figsize=(10, 8))
    plt.imshow(corr, interpolation="nearest")
    plt.title("Correlation Heatmap")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=200)
    plt.close()

