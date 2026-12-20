import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

SEED = 42
NUM_FEATURES = ["monthly_income", "financial_aid", "age"]
CAT_FEATURES = ["gender", "year_in_school", "major", "preferred_payment_method"]
MONTHLY_COLS = [
    "housing",
    "food",
    "transportation",
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous",
]
TARGET = "overspend"


def find_csv():
    for path in ("Data/student_spending.csv", "data/raw/student_spending.csv", "student_spending.csv"):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Could not find student_spending.csv")


def clean_and_engineer(df):
    log = [f"Raw shape: {df.shape}"]
    df = df.copy()

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
        log.append("Dropped 'Unnamed: 0'")

    missing = int(df.isna().sum().sum())
    log.append(f"Missing values: {missing}")
    num_cols = df.select_dtypes("number").columns
    txt_cols = df.select_dtypes(exclude="number").columns
    if missing > 0:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        for c in txt_cols:
            df[c] = df[c].fillna(df[c].mode()[0])

    dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log.append(f"Duplicate rows removed: {dups}")

    for c in txt_cols:
        df[c] = df[c].astype(str).str.strip()

    money = [c for c in num_cols if c != "age"]
    bad = int((df[money] < 0).sum().sum()) + int((~df["age"].between(16, 40)).sum())
    log.append(f"Invalid values: {bad}")
    df = df[(df[money] >= 0).all(axis=1) & df["age"].between(16, 40)]

    df["year_in_school"] = pd.Categorical(
        df["year_in_school"],
        categories=["Freshman", "Sophomore", "Junior", "Senior"],
        ordered=True,
    )
    df = df.reset_index(drop=True)
    log.append(f"Clean shape: {df.shape}")

    df["total_monthly_spending"] = df[MONTHLY_COLS].sum(axis=1)
    df["total_available"] = df["monthly_income"] + df["financial_aid"]
    df["balance"] = df["total_available"] - df["total_monthly_spending"]
    df["overspend"] = (df["balance"] < 0).astype(int)
    df["aid_ratio"] = (df["financial_aid"] / df["total_available"]).where(df["total_available"] != 0, 0.0)
    return df, log


def prepare_dataset():
    raw_df = pd.read_csv(find_csv())
    clean_df, log = clean_and_engineer(raw_df)

    print("=== Data Cleaning Log (Lab 09) ===")
    for entry in log:
        print(" -", entry)
    print(f"Target distribution (overspend=1): {clean_df[TARGET].mean() * 100:.1f}%\n")
    return clean_df


def evaluate_pipeline(name, pipe, X_train, X_test, y_train, y_test, cv):
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    return {
        "Experiment": name,
        "CV F1": cv_f1,
        "Test Acc": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "Test F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    }


def run_experiments():
    df = prepare_dataset()

    all_features = NUM_FEATURES + CAT_FEATURES
    X = df[all_features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    experiments = []

    prep_1 = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])
    experiments.append((
        "1. Unscaled + OrdinalEncoder (k=5)",
        Pipeline([("prep", prep_1), ("model", KNeighborsClassifier(n_neighbors=5))]),
        X_train, X_test,
    ))

    prep_2 = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    experiments.append((
        "2. Unscaled + OneHotEncoder (k=5)",
        Pipeline([("prep", prep_2), ("model", KNeighborsClassifier(n_neighbors=5))]),
        X_train, X_test,
    ))

    prep_3 = ColumnTransformer([
        ("num", MinMaxScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    experiments.append((
        "3. MinMaxScaler + OneHotEncoder (k=5)",
        Pipeline([("prep", prep_3), ("model", KNeighborsClassifier(n_neighbors=5))]),
        X_train, X_test,
    ))

    prep_4 = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    experiments.append((
        "4. StandardScaler + OneHotEncoder (k=5)",
        Pipeline([("prep", prep_4), ("model", KNeighborsClassifier(n_neighbors=5))]),
        X_train, X_test,
    ))

    prep_5 = ColumnTransformer([
        ("num", RobustScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    experiments.append((
        "5. RobustScaler + OneHotEncoder (k=5)",
        Pipeline([("prep", prep_5), ("model", KNeighborsClassifier(n_neighbors=5))]),
        X_train, X_test,
    ))

    grid_all = GridSearchCV(
        Pipeline([("prep", prep_4), ("model", KNeighborsClassifier())]),
        param_grid={
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
            "model__weights": ["uniform", "distance"],
        },
        cv=5,
        scoring="f1",
    )
    grid_all.fit(X_train, y_train)
    best_all = grid_all.best_estimator_
    experiments.append((
        f"6. StandardScaler + OHE + Tuned KNN (k={grid_all.best_params_['model__n_neighbors']}, {grid_all.best_params_['model__weights']})",
        best_all,
        X_train, X_test,
    ))

    eng_features = ["monthly_income", "financial_aid", "total_available", "aid_ratio", "age"]
    X_eng = df[eng_features]
    X_eng_train, X_eng_test, _, _ = train_test_split(
        X_eng, y, test_size=0.20, stratify=y, random_state=SEED
    )
    grid_eng = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
        param_grid={
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"],
        },
        cv=5,
        scoring="f1",
    )
    grid_eng.fit(X_eng_train, y_train)
    best_eng = grid_eng.best_estimator_
    experiments.append((
        f"7. Engineered + Drop Noisy Cats + Tuned (k={grid_eng.best_params_['model__n_neighbors']}, {grid_eng.best_params_['model__weights']}, {grid_eng.best_params_['model__metric']})",
        best_eng,
        X_eng_train, X_eng_test,
    ))

    results = []
    for name, pipe, X_tr, X_te in experiments:
        results.append(evaluate_pipeline(name, pipe, X_tr, X_te, y_train, y_test, cv))

    table = pd.DataFrame(results).set_index("Experiment")
    print("=== KNN Preprocessing Trial-and-Error Results ===")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4))

    best_idx = table["Test F1"].idxmax()
    print(f"\nBest Experiment: {best_idx}")
    best_pipe, X_te_best = next(
        (pipe, X_te) for name, pipe, _, X_te in experiments if name == best_idx
    )
    best_pred = best_pipe.predict(X_te_best)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, best_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, best_pred, target_names=["Within budget (0)", "Overspend (1)"]))


if __name__ == "__main__":
    run_experiments()
