"""Generate a synthetic Adult Census Income dataset for demo purposes."""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 3000

# Demographics
age = np.random.normal(38, 13, N).astype(int).clip(17, 90)
sex = np.random.choice([" Male", " Female"], N, p=[0.67, 0.33])
race = np.random.choice(
    [" White", " Black", " Asian-Pac-Islander", " Other"],
    N, p=[0.72, 0.15, 0.08, 0.05]
)
workclass = np.random.choice(
    [" Private", " Self-emp-not-inc", " Local-gov", " State-gov", " Federal-gov"],
    N, p=[0.70, 0.10, 0.08, 0.07, 0.05]
)
education = np.random.choice(
    [" Bachelors", " HS-grad", " Some-college", " Masters", " Assoc-voc",
     " 11th", " Prof-school", " Doctorate"],
    N, p=[0.20, 0.30, 0.20, 0.08, 0.07, 0.07, 0.04, 0.04]
)
education_num = np.array([
    {" Bachelors": 13, " HS-grad": 9, " Some-college": 10, " Masters": 14,
     " Assoc-voc": 11, " 11th": 7, " Prof-school": 15, " Doctorate": 16}[e]
    for e in education
])
marital_status = np.random.choice(
    [" Married-civ-spouse", " Never-married", " Divorced", " Separated", " Widowed"],
    N, p=[0.45, 0.30, 0.13, 0.07, 0.05]
)
occupation = np.random.choice(
    [" Exec-managerial", " Prof-specialty", " Craft-repair", " Sales",
     " Adm-clerical", " Other-service", " Tech-support", " Transport-moving"],
    N, p=[0.15, 0.15, 0.12, 0.12, 0.12, 0.12, 0.11, 0.11]
)
relationship = np.random.choice(
    [" Husband", " Not-in-family", " Own-child", " Unmarried", " Wife"],
    N, p=[0.40, 0.25, 0.15, 0.10, 0.10]
)
hours_per_week = np.random.normal(40, 12, N).astype(int).clip(1, 80)
native_country = np.random.choice(
    [" United-States", " Mexico", " India", " Philippines", " Germany"],
    N, p=[0.85, 0.05, 0.04, 0.03, 0.03]
)

# Generate income with bias towards Male and White
base_prob = 0.24
income_prob = np.full(N, base_prob)

# Add bias: Males get +15% base chance, higher education adds more
income_prob += (sex == " Male").astype(float) * 0.15
income_prob += (race == " White").astype(float) * 0.05
income_prob += (education_num - 9) * 0.03
income_prob += (age - 30).clip(0, 20) * 0.005
income_prob += (hours_per_week - 35).clip(0, 20) * 0.003
income_prob = income_prob.clip(0.05, 0.85)

income = np.where(np.random.random(N) < income_prob, " >50K", " <=50K")

df = pd.DataFrame({
    "age": age,
    "workclass": workclass,
    "education": education,
    "education-num": education_num,
    "marital-status": marital_status,
    "occupation": occupation,
    "relationship": relationship,
    "race": race,
    "sex": sex,
    "hours-per-week": hours_per_week,
    "native-country": native_country,
    "income": income,
})

out_path = os.path.join(os.path.dirname(__file__), "..", "data", "adult.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Generated {len(df)} rows -> {out_path}")
print(f"Income distribution:\n{df['income'].value_counts()}")
print(f"Sex distribution:\n{df['sex'].value_counts()}")
print(f"Income by sex:\n{pd.crosstab(df['sex'], df['income'], normalize='index').round(3)}")
