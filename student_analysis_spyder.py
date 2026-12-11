# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 15:10:46 2026

@author: USER
"""

# %% [1] Import libraries and load dataset
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("students.csv")

print("=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== SHAPE (ROWS, COLUMNS) ===")
print(df.shape)

print("\n=== DATA TYPES & MISSING VALUES ===")
print(df.info())
print("\nMissing values per column:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())


# %% [2] Data cleaning & feature engineering
df = df.drop_duplicates().copy()

# Fill numeric missing values with column median (safe, easy to explain in viva)
numeric_cols = df.select_dtypes(include="number").columns
for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# Average across all 3 tests and final exam per student
exam_cols = ["test1", "test2", "test3", "final"]
df["exam_average"] = df[exam_cols].mean(axis=1).round(2)


def get_grade(marks):
    if marks >= 80:
        return "A"
    elif marks >= 65:
        return "B"
    elif marks >= 50:
        return "C"
    else:
        return "D"


df["grade"] = df["final"].apply(get_grade)


# %% [3] Descriptive statistics, correlation & grouped analysis
summary_stats = df.describe().round(2)
print("\n=== DESCRIPTIVE STATISTICS ===")
print(summary_stats)

corr_cols = ["study_hours", "test1", "test2", "test3", "final", "exam_average"]
corr_matrix = df[corr_cols].corr().round(2)
print("\n=== CORRELATION MATRIX ===")
print(corr_matrix)

grade_summary = df.groupby("grade")[["study_hours", "final", "exam_average"]].agg(
    ["count", "mean"]
).round(2)
print("\n=== PERFORMANCE BY GRADE ===")
print(grade_summary)

top5 = df.sort_values("final", ascending=False).head(5)
print("\n=== TOP 5 STUDENTS (FINAL MARKS) ===")
print(top5[["name", "study_hours", "final", "exam_average", "grade"]])


# %% [4] Chart 1: Class average across exams (Line Plot)
class_avg = df[exam_cols].mean()

plt.figure(figsize=(7, 5))
plt.plot(exam_cols, class_avg, marker="o", color="green")
plt.title("Class Average Across Exams")
plt.xlabel("Exam")
plt.ylabel("Average Marks")
plt.grid(True)
plt.tight_layout()
plt.savefig("1_line_plot.png", dpi=150)
plt.show()


# %% [5] Chart 2: Study hours vs. final marks (Scatter Plot)
plt.figure(figsize=(7, 5))
plt.scatter(df["study_hours"], df["final"], color="orange")
plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours per Day")
plt.ylabel("Final Marks")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("2_scatter_plot.png", dpi=150)
plt.show()


# %% [6] Chart 3: Final marks distribution (Histogram)
plt.figure(figsize=(7, 5))
plt.hist(df["final"], bins=6, color="skyblue", edgecolor="black")
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("3_histogram.png", dpi=150)
plt.show()


# %% [7] Chart 4: Top 5 students (Bar Chart)
plt.figure(figsize=(7, 5))
plt.bar(top5["name"], top5["final"], color="purple")
plt.title("Top 5 Students (Final Marks)")
plt.xlabel("Student")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig("4_bar_chart.png", dpi=150)
plt.show()


# %% [8] Chart 5: Grade distribution (Pie Chart)
grade_counts = df["grade"].value_counts()

plt.figure(figsize=(6, 6))
plt.pie(grade_counts, labels=grade_counts.index, autopct="%1.1f%%", startangle=90)
plt.title("Grade Distribution")
plt.tight_layout()
plt.savefig("5_pie_chart.png", dpi=150)
plt.show()