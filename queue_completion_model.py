import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix

# ==========================================
# 1. LOAD & CLEAN DATA
# ==========================================
df = pd.read_csv("queues_clean.csv", header=1)

# Filter to resolved projects only; map operational -> 1, withdrawn -> 0
df["q_status"] = df["q_status"].str.strip().str.lower()
df = df[df["q_status"].isin(["operational", "withdrawn"])].copy()
df["y"] = (df["q_status"] == "operational").astype(int)

# Convert numeric predictors and drop rows with missing values or non-positive MW
for col in ["total_mw", "q_year", "prop_year"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

required_cols = ["y", "region", "type_clean", "total_mw", "q_year", "prop_year"]
df = df.dropna(subset=required_cols).copy()
df = df[df["total_mw"] > 0].copy()

# Exclude NYISO (prop_year is missing for 100% of withdrawn NYISO projects)
df = df[df["region"].str.strip().str.upper() != "NYISO"].copy()

# Group rare resource types (< 100 rows) into 'Other' so no dummy column is sparse/zero
type_counts = df["type_clean"].value_counts()
rare_types = type_counts[type_counts < 100].index
df["type_clean"] = df["type_clean"].replace(rare_types, "Other")

# ==========================================
# 2. CANDIDATE & ENGINEERED FEATURES (PREDICTION-TIME ONLY)
# ==========================================
# Candidate predictor: estimated project length in years (proposed online year - queue entry year)
df["est_length"] = df["prop_year"] - df["q_year"]

# Engineered feature: square root of capacity to capture sublinear size effects
df["sqrt_mw"] = np.sqrt(df["total_mw"])

print(f"Usable records (N): {len(df)}")
print("Class counts (0=withdrawn, 1=operational):")
print(df["y"].value_counts())
print(f"Overall completion rate: {df['y'].mean():.4f}\n")

# ==========================================
# 3. BUILD THE THREE DESIGN MATRICES (A)
# ==========================================
dummies = pd.get_dummies(df[["region", "type_clean"]], drop_first=True, dtype=float)
intercept = pd.Series(1.0, index=df.index, name="Intercept")

X_baseline = pd.concat([intercept], axis=1)
X_base = pd.concat([intercept, df[["total_mw", "est_length"]], dummies], axis=1)
X_eng = pd.concat([intercept, df[["total_mw", "est_length", "sqrt_mw"]], dummies], axis=1)

y = df["y"].values

# ==========================================
# 4. 5-FOLD SPLIT & GRAM-SCHMIDT CHECK (TABLE 3)
# ==========================================
def gram_schmidt_norms(A):
    """Computes ||q_j||_2 for each column of A in order to verify linear independence."""
    n_cols = A.shape[1]
    Q = np.zeros_like(A, dtype=float)
    norms = np.zeros(n_cols)
    for j in range(n_cols):
        v = A[:, j].copy()
        for i in range(j):
            if norms[i] > 1e-12:
                v -= (np.dot(Q[:, i], v) / (norms[i] ** 2)) * Q[:, i]
        norms[j] = np.linalg.norm(v)
        Q[:, j] = v
    return norms

kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(X_eng))

gs_all_folds = np.array([
    gram_schmidt_norms(X_eng.iloc[train_idx].values) for train_idx, _ in folds
])

gs_summary = pd.DataFrame({
    "Column": X_eng.columns,
    "Min_Norm": gs_all_folds.min(axis=0),
    "Max_Norm": gs_all_folds.max(axis=0)
})
print("=== TABLE 3: GRAM-SCHMIDT REMAINDER NORMS ===")
print(gs_summary.to_string(index=False))
print()

# ==========================================
# 5. LEAST-SQUARES 5-FOLD CROSS-VALIDATION (TABLE 4)
# ==========================================
models = {
    "Baseline": X_baseline,
    "Base": X_base,
    "Engineered": X_eng
}

results = {}
oof_preds = {}
eng_coefs = []

for name, X_df in models.items():
    X_mat = X_df.values
    train_accs, test_accs = [], []
    oof_c = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in folds:
        beta, _, _, _ = np.linalg.lstsq(X_mat[train_idx], y[train_idx], rcond=None)
        if name == "Engineered":
            eng_coefs.append(beta)

        y_hat_train = X_mat[train_idx] @ beta
        y_hat_test = X_mat[test_idx] @ beta

        c_train = (y_hat_train >= 0.5).astype(int)
        c_test = (y_hat_test >= 0.5).astype(int)

        train_accs.append((c_train == y[train_idx]).mean())
        test_accs.append((c_test == y[test_idx]).mean())
        oof_c[test_idx] = c_test

    results[name] = {
        "train": train_accs,
        "test": test_accs,
        "pooled_test": (oof_c == y).mean()
    }
    oof_preds[name] = oof_c

print("=== TABLE 4: 5-FOLD ACCURACY ===")
for name, res in results.items():
    tr = " | ".join(f"{a:.4f}" for a in res["train"])
    te = " | ".join(f"{a:.4f}" for a in res["test"])
    print(f"{name:10s} Train: {tr} | Mean: {np.mean(res['train']):.4f}")
    print(f"{name:10s} Test : {te} | Pooled: {res['pooled_test']:.4f}")

print("\n=== CONFUSION MATRIX (ENGINEERED, POOLED HELD-OUT) ===")
cm = confusion_matrix(y, oof_preds["Engineered"])
print("Rows=Actual (0,1), Cols=Predicted (0,1):")
print(cm)

coef_df = pd.DataFrame(eng_coefs, columns=X_eng.columns)
print("\n=== ENGINEERED MODEL COEFFICIENT STABILITY (MEAN & STD) ===")
print(pd.DataFrame({"Mean": coef_df.mean(), "Std": coef_df.std()}).to_string())

# ==========================================
# 6. GENERATE FIGURES 1–3 FOR OVERLEAF
# ==========================================
# Figure 1: Historical completion rate by ISO/Region
plt.figure(figsize=(7, 4))
region_rates = df.groupby("region")["y"].mean().sort_values()
region_rates.plot(kind="barh", color="steelblue")
plt.xlabel("Historical Completion Rate")
plt.ylabel("ISO / Region")
plt.title("Completion Rate by Interconnection Region (Excluding NYISO)")
plt.tight_layout()
plt.savefig("fig1_data_pattern.png", dpi=300)

# Figure 2: Held-out accuracy across all 5 folds for all 3 models
plt.figure(figsize=(7, 4))
x_folds = np.arange(1, 6)
for name in ["Baseline", "Base", "Engineered"]:
    plt.plot(x_folds, results[name]["test"], marker="o", label=name)
plt.xticks(x_folds)
plt.xlabel("Held-Out Fold")
plt.ylabel("Classification Accuracy")
plt.title("Held-Out Accuracy Across 5-Fold Cross-Validation")
plt.legend()
plt.tight_layout()
plt.savefig("fig2_model_comparison.png", dpi=300)

# Figure 3: Engineered model misclassification rate by resource type
df["eng_correct"] = (oof_preds["Engineered"] == y).astype(int)
err_by_type = (1 - df.groupby("type_clean")["eng_correct"].mean()).sort_values()
type_counts = df["type_clean"].value_counts().reindex(err_by_type.index)
err_by_type.index = [
    f"{resource_type} (n={count})"
    for resource_type, count in type_counts.items()
]
plt.figure(figsize=(7, 4))
err_by_type.plot(kind="barh", color="indianred")
plt.xlabel("Held-Out Misclassification Rate")
plt.ylabel("Resource Type")
plt.title("Engineered Model Error Rate by Resource Type")
plt.tight_layout()
plt.savefig("fig3_error_diagnostic.png", dpi=300)

print("\nSaved fig1_data_pattern.png, fig2_model_comparison.png, fig3_error_diagnostic.png.")