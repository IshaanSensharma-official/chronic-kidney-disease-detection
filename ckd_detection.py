import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    classification_report
)
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier
)
from sklearn.svm import SVC
from xgboost import XGBClassifier


RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ─────────────────────────────────────────────
#  CLINICAL THRESHOLD REFERENCE  (ISN Atlas 2023)

#
#  GFR              < 60 mL/min/1.73 m²          Reduced kidney function (CKD stages G3–G5)
#  SerumCreatinine  > 1.2 mg/dL (F) / >1.4 (M)   Elevated; simplified threshold > 1.2
#  BUN Levels       > 20 mg/dL                   Elevated blood urea nitrogen
#  Protein in Urine > 0.3 g/day                  Pathological proteinuria
#  ACR              >= 30 mg/g                    Moderately–severely increased albuminuria (A2+)
#  HbA1c            >= 6.5 %                      Diabetic range (major CKD risk factor)
#  Hemoglobin       < 12 g/dL                    Anemia of CKD (WHO threshold)
#  BMI              >= 30 kg/m²                   Obesity (CKD risk factor)

THRESHOLDS = {
    "GFR"                       : ("<", 60),
    "SerumCreatinine"           : (">", 1.2),
    "BUNLevels"                 : (">", 20),
    "ProteinInUrine"            : (">", 0.3),
    "ACR"                       : (">=", 30),
    "HbA1c"                     : (">=", 6.5),
    "HemoglobinLevels"          : ("<", 12),
    "BMI"                       : (">=", 30),
}


#  1. LOAD DATA
print("=" * 65)
print("  CHRONIC KIDNEY DISEASE DETECTION  — ML Pipeline")
print("=" * 65)

df_raw = pd.read_excel("FINAL CKD DATASET.xlsx")

print(f"\n[INFO] Dataset loaded  →  {df_raw.shape[0]} patients, {df_raw.shape[1]} columns")
print(f"[INFO] CKD  (1): {(df_raw['Diagnosis'] == 1).sum()}  |  "
    f"No CKD (0): {(df_raw['Diagnosis'] == 0).sum()}")


#  2. DATA PREPROCESSING
print("\n" + "─" * 65)
print("  STEP 1 — DATA PREPROCESSING")
print("─" * 65)

# 2a. Drop non-predictive columns
df = df_raw.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")

# 2b. Missing value check
missing = df.isnull().sum()
print(f"\n[INFO] Missing values per column:\n{missing[missing > 0] if missing.any() else '  None — dataset is complete.'}")

# 2c. Encode categorical features (Gender, Ethnicity are already int-encoded in this dataset)
#     Verify binary / ordinal columns
categorical_cols = ["Gender", "Ethnicity", "Smoking",
                    "FamilyHistoryKidneyDisease",
                    "PreviousAcuteKidneyInjury",
                    "UrinaryTractInfections"]
for col in categorical_cols:
    print(f"  {col:<35} unique values: {sorted(df[col].unique())}")

# 2d. Separate features and target
TARGET = "Diagnosis"
FEATURE_COLS = [c for c in df.columns if c != TARGET]

X = df[FEATURE_COLS]
y = df[TARGET]

print(f"\n[INFO] Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"[INFO] Target column : '{TARGET}'  (0=No CKD, 1=CKD)")

# 2e. Feature scaling (StandardScaler — needed especially for SVM)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLS)

print("\n[INFO] Feature scaling applied (StandardScaler).")
print("[INFO] Preprocessing complete.")


#  3. TRAIN / TEST SPLIT
print("\n" + "─" * 65)
print("  STEP 2 — TRAIN / TEST SPLIT  (80% / 20%, stratified)")
print("─" * 65)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y          # preserve class ratio in both splits
)

print(f"\n  Training samples : {len(X_train)}  "
    f"(CKD={y_train.sum()}, No CKD={(y_train==0).sum()})")
print(f"  Testing  samples : {len(X_test)}  "
    f"(CKD={y_test.sum()}, No CKD={(y_test==0).sum()})")


#  4. MODEL DEFINITIONS
print("\n" + "─" * 65)
print("  STEP 3 — MODEL DEFINITIONS")
print("─" * 65)

models = {
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=200,
        learning_rate=0.5,
        random_state=RANDOM_STATE
    ),
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,         # needed for ROC-AUC
        random_state=RANDOM_STATE
    ),
}

for name in models:
    print(f"  ✔  {name}")


#  5. TRAIN MODELS & COMPUTE METRICS
print("\n" + "─" * 65)
print("  STEP 4 — TRAINING MODELS")
print("─" * 65)

results      = {}   # metrics dictionary
predictions  = {}   # y_pred per model
proba_scores = {}   # y_proba per model

for name, model in models.items():
    print(f"\n  ► Training {name} …", end=" ", flush=True)
    model.fit(X_train, y_train)
    print("done.")

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    predictions[name]  = y_pred
    proba_scores[name] = y_proba

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_proba)

    results[name] = {
        "Accuracy" : round(acc  * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall"   : round(rec  * 100, 2),
        "F1 Score" : round(f1   * 100, 2),
        "ROC-AUC"  : round(auc  * 100, 2),
    }

    print(f"     Accuracy={acc:.4f}  Precision={prec:.4f}  "
        f"Recall={rec:.4f}  F1={f1:.4f}  ROC-AUC={auc:.4f}")


#  6. METRIC DEFINITIONS
print("\n" + "═" * 65)
print("  PERFORMANCE METRIC DEFINITIONS  (Clinical Context)")
print("═" * 65)

metric_definitions = {
    "Accuracy": (
        "The percentage of patients correctly classified as CKD or No CKD "
        "out of all patients evaluated. A high accuracy means the model is "
        "broadly correct, but it can be misleading when classes are imbalanced."
    ),
    "Precision": (
        "Of all patients the model flagged as CKD-positive, what fraction "
        "truly has CKD? High precision minimises false alarms — patients "
        "unnecessarily subjected to invasive follow-up tests."
    ),
    "Recall (Sensitivity)": (
        "Of all patients who actually have CKD, what fraction did the model "
        "correctly identify? High recall is critical in a medical setting: "
        "missing a real CKD case (false negative) can be life-threatening."
    ),
    "F1 Score": (
        "The harmonic mean of Precision and Recall, providing a single "
        "balanced metric. Especially useful when classes are skewed — here "
        "CKD cases are ~92% of the data."
    ),
    "ROC-AUC": (
        "Area Under the Receiver Operating Characteristic curve. Measures "
        "the model's ability to discriminate CKD from non-CKD across all "
        "classification thresholds. A score of 1.0 is perfect; 0.5 is random "
        "guessing. Values above 0.90 indicate excellent clinical utility."
    ),
}

for metric, definition in metric_definitions.items():
    print(f"\n  {metric}:\n  {definition}")


#  7A. PER-MODEL BAR CHARTS (metrics)
print("\n" + "─" * 65)
print("  STEP 6 — PLOTTING PERFORMANCE METRICS PER MODEL")
print("─" * 65)

METRIC_KEYS   = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
BAR_COLORS    = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]
MODEL_NAMES   = list(models.keys())

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
fig.suptitle("CKD Detection — Per-Model Performance Metrics",
            fontsize=16, fontweight="bold", y=1.01)
axes = axes.flatten()

for idx, name in enumerate(MODEL_NAMES):
    ax = axes[idx]
    metric_vals = [results[name][m] for m in METRIC_KEYS]
    bars = ax.bar(METRIC_KEYS, metric_vals, color=BAR_COLORS, width=0.55,
                edgecolor="white", linewidth=0.8)
    ax.set_title(name, fontsize=13, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Metric")
    ax.tick_params(axis="x", rotation=20)
    ax.axhline(y=90, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

# Remove unused 6th subplot
axes[-1].set_visible(False)

plt.tight_layout(pad=2.5)
plt.savefig("performance_metrics_per_model.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔  Saved: performance_metrics_per_model.png")


#  7B. ROC-AUC CURVES — ALL MODELS OVERLAID
ROC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

fig, ax = plt.subplots(figsize=(8, 6))

for i, name in enumerate(MODEL_NAMES):
    fpr, tpr, _ = roc_curve(y_test, proba_scores[name])
    auc_val = results[name]["ROC-AUC"]
    ax.plot(fpr, tpr, color=ROC_COLORS[i], lw=2,
            label=f"{name}  (AUC = {auc_val:.2f}%)")

ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier (AUC = 50%)")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=12)
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("roc_auc_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔  Saved: roc_auc_curves.png")


#  8. COMPARISON TABLE — ALL MODELS
print("\n" + "═" * 65)
print("  STEP 7 — COMPARISON TABLE")
print("═" * 65)

results_df = pd.DataFrame(results).T.reset_index()
results_df.columns = ["Model"] + METRIC_KEYS
results_df = results_df.sort_values("F1 Score", ascending=False).reset_index(drop=True)
results_df.index += 1   # rank from 1

print("\n" + results_df.to_string(index=True))

# Visual comparison table (heatmap-style)
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis("off")

col_labels = ["Rank", "Model"] + METRIC_KEYS
table_data = [[str(i), row["Model"]] + [f"{row[m]:.2f}%" for m in METRIC_KEYS]
            for i, row in results_df.iterrows()]

tbl = ax.table(
    cellText=table_data,
    colLabels=col_labels,
    cellLoc="center",
    loc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10.5)
tbl.scale(1.2, 2.0)

# Header formatting
for col_idx in range(len(col_labels)):
    tbl[0, col_idx].set_facecolor("#2c3e50")
    tbl[0, col_idx].set_text_props(color="white", fontweight="bold")

# Row colour-coding (alternating + highlight best)
for row_idx in range(1, len(table_data) + 1):
    bg = "#d5f5e3" if row_idx == 1 else ("#f2f3f4" if row_idx % 2 == 0 else "white")
    for col_idx in range(len(col_labels)):
        tbl[row_idx, col_idx].set_facecolor(bg)

ax.set_title("Model Comparison — Performance Metrics (ranked by F1 Score)",
            fontsize=13, fontweight="bold", pad=12)

plt.tight_layout()
plt.savefig("comparison_table.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔  Saved: comparison_table.png")


#  9. PATIENT DIAGNOSIS RESULTS TABLE
#     Use the best-performing model (highest F1)

print("\n" + "═" * 65)
print("  STEP 8 — PATIENT DIAGNOSIS RESULTS TABLE")
print("═" * 65)

BEST_MODEL = results_df.iloc[0]["Model"]
print(f"\n  Best model by F1 Score: {BEST_MODEL}")

# Rebuild test-set index mapping → original PatientIDs
test_indices   = X_test.index          # positions in the original df_raw
patient_ids    = df_raw.loc[test_indices, "PatientID"].values
ages           = df_raw.loc[test_indices, "Age"].values
genders        = df_raw.loc[test_indices, "Gender"].map({0: "Female", 1: "Male"}).values
gfr_vals       = df_raw.loc[test_indices, "GFR"].values
creat_vals     = df_raw.loc[test_indices, "SerumCreatinine"].values
acr_vals       = df_raw.loc[test_indices, "ACR"].values

best_pred = predictions[BEST_MODEL]
actual    = y_test.values

diagnosis_map = {0: "No CKD ✓", 1: "CKD ✗"}

results_patient_df = pd.DataFrame({
    "PatientID"      : patient_ids,
    "Age"            : ages,
    "Gender"         : genders,
    "GFR"            : np.round(gfr_vals, 2),
    "SerumCreatinine": np.round(creat_vals, 3),
    "ACR"            : np.round(acr_vals, 2),
    "Actual"         : [diagnosis_map[v] for v in actual],
    "Predicted"      : [diagnosis_map[v] for v in best_pred],
    "Match"          : ["✓" if a == p else "✗" for a, p in zip(actual, best_pred)]
})

ckd_patients    = results_patient_df[results_patient_df["Predicted"] == "CKD ✗"].reset_index(drop=True)
no_ckd_patients = results_patient_df[results_patient_df["Predicted"] == "No CKD ✓"].reset_index(drop=True)

print(f"\n  ┌─ Patients Diagnosed with CKD  ({len(ckd_patients)} patients) ─┐")
print(ckd_patients.to_string(index=False))

print(f"\n  ┌─ Patients Diagnosed with No CKD  ({len(no_ckd_patients)} patients) ─┐")
print(no_ckd_patients.to_string(index=False))

# Visual table: CKD patients
def plot_patient_table(df_show, title, header_color, fname, max_rows=30):
    """Render a patient dataframe as a styled matplotlib table."""
    df_plot = df_show.head(max_rows).copy()
    n_rows, n_cols = df_plot.shape
    fig_h = max(3, 0.45 * n_rows + 1.5)
    fig, ax = plt.subplots(figsize=(14, fig_h))
    ax.axis("off")

    tbl = ax.table(
        cellText=df_plot.values,
        colLabels=df_plot.columns.tolist(),
        cellLoc="center",
        loc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.1, 1.6)

    # Header
    for c in range(n_cols):
        tbl[0, c].set_facecolor(header_color)
        tbl[0, c].set_text_props(color="white", fontweight="bold")

    # Alternating rows; highlight mismatches in orange
    for r in range(1, n_rows + 1):
        match_val = df_plot.iloc[r - 1]["Match"]
        for c in range(n_cols):
            if match_val == "✗":
                tbl[r, c].set_facecolor("#fdebd0")  # orange-tint for mismatches
            else:
                tbl[r, c].set_facecolor("#f2f3f4" if r % 2 == 0 else "white")

    note = f"  (showing first {max_rows})" if len(df_show) > max_rows else ""
    ax.set_title(f"{title}{note}", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✔  Saved: {fname}")

plot_patient_table(
    ckd_patients,
    f"Patients Diagnosed with CKD  ({len(ckd_patients)} patients) — Model: {BEST_MODEL}",
    header_color="#c0392b",
    fname="patients_CKD.png"
)

plot_patient_table(
    no_ckd_patients,
    f"Patients Diagnosed as No CKD  ({len(no_ckd_patients)} patients) — Model: {BEST_MODEL}",
    header_color="#1a5276",
    fname="patients_NoCKD.png"
)


#  10. CLASSIFICATION REPORT (detailed)
print("\n" + "═" * 65)
print(f"  CLASSIFICATION REPORT — {BEST_MODEL}  (Best Model)")
print("═" * 65)
print(classification_report(y_test, predictions[BEST_MODEL],
                            target_names=["No CKD (0)", "CKD (1)"]))


#  11. CONFUSION MATRICES (all models)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight="bold")
axes = axes.flatten()

for idx, name in enumerate(MODEL_NAMES):
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=["No CKD", "CKD"],
                yticklabels=["No CKD", "CKD"],
                linewidths=0.5, linecolor="gray")
    axes[idx].set_title(name, fontsize=12, fontweight="bold")
    axes[idx].set_ylabel("Actual")
    axes[idx].set_xlabel("Predicted")

axes[-1].set_visible(False)
plt.tight_layout(pad=2.5)
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔  Saved: confusion_matrices.png")


#  SUMMARY
print("\n" + "═" * 65)
print("  PIPELINE COMPLETE — SUMMARY")
print("═" * 65)
print(f"\n  Dataset size           : {len(df_raw)} patients")
print(f"  CKD positive           : {(df_raw['Diagnosis']==1).sum()} patients")
print(f"  CKD negative           : {(df_raw['Diagnosis']==0).sum()} patients")
print(f"  Training set           : {len(X_train)} patients")
print(f"  Test set               : {len(X_test)} patients")
print(f"\n  Best performing model  : {BEST_MODEL}")
print(f"    Accuracy  : {results[BEST_MODEL]['Accuracy']}%")
print(f"    Precision : {results[BEST_MODEL]['Precision']}%")
print(f"    Recall    : {results[BEST_MODEL]['Recall']}%")
print(f"    F1 Score  : {results[BEST_MODEL]['F1 Score']}%")
print(f"    ROC-AUC   : {results[BEST_MODEL]['ROC-AUC']}%")
print("\n  Output files:")
for f in ["performance_metrics_per_model.png",
        "roc_auc_curves.png",
        "comparison_table.png",
        "confusion_matrices.png",
        "patients_CKD.png",
        "patients_NoCKD.png"]:
    print(f"    • {f}")
print()