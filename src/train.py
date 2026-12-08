"""
Training script: trains 4 models, compares them, then saves the best model.

Run from the project folder:
    python -m src.train

Flow:
1. Load the dataset (Indonesian version), separate employee features (X) from the target (y)
2. Split the data: 80% for training, 20% for testing (the model never sees the test data)
3. For each model: 5-fold cross-validation on the training data
4. Pick the model with the highest cross-validation F1-score
   (if nearly tied, pick the simplest one)
5. Evaluate all models on the test data, save the best model + its evaluation results
"""
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

from src import prepare_data
from src.config import (
    CATEGORICAL,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC,
    RANDOM_STATE,
)
from src.data import load_data, split_xy, typical_profile

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TIE_MARGIN = 0.01  # F1 difference considered a tie


# ---------------------------------------------------------------------------
# 1. Preprocessing: turn raw data into numbers ready for learning
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    - Numeric columns are scaled (StandardScaler) so that salary (thousands) and
      job satisfaction (1-4) are on a comparable scale.
    - Categorical columns are turned into 0/1 columns (One-Hot Encoding), e.g.
      OverTime=Yes -> OverTime_Yes=1, OverTime_No=0.
    """
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


# ---------------------------------------------------------------------------
# 2. The four models being compared
# ---------------------------------------------------------------------------
def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        # MLP = Multilayer Perceptron, a Feed Forward neural network
        # (see Neural Network Zoo: "Deep Feed Forward")
        "MLP (Neural Network)": MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("preprocessing", build_preprocessor()), ("model", model)])


# ---------------------------------------------------------------------------
# 3. Balancing the data
# ---------------------------------------------------------------------------
def oversample(X: pd.DataFrame, y: pd.Series):
    """
    Only ~16% of employees in the dataset resigned. Left as is, the model tends to
    always predict "stay". Solution: rows of resigned employees are randomly
    duplicated until they match the number who stayed (random oversampling).

    IMPORTANT: this is only applied to the training data, never to the test data.
    """
    X_min, y_min = X[y == 1], y[y == 1]
    X_maj, y_maj = X[y == 0], y[y == 0]
    X_up, y_up = resample(
        X_min, y_min, replace=True, n_samples=len(y_maj), random_state=RANDOM_STATE
    )
    return pd.concat([X_maj, X_up]), pd.concat([y_maj, y_up])


def scores(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def cross_validate(pipeline, X, y, n_splits=5) -> dict:
    """Manual cross-validation so that oversampling happens inside each fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = oversample(X.iloc[train_idx], y.iloc[train_idx])
        model = clone(pipeline).fit(X_tr, y_tr)
        prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        fold_scores.append(scores(y.iloc[val_idx], (prob >= 0.5).astype(int), prob))
    df = pd.DataFrame(fold_scores)
    return {"mean": df.mean().to_dict(), "std": df.std().to_dict()}


# ---------------------------------------------------------------------------
# 4. Main process
# ---------------------------------------------------------------------------
def main():
    if not DATA_PATH.exists():
        prepare_data.main()  # build the Indonesian dataset from the Kaggle file
    df = load_data()
    X, y = split_xy(df)
    print(f"Dataset: {len(df)} employees, {y.sum()} resigned ({y.mean():.1%})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Training data: {len(X_train)} | Test data: {len(X_test)}\n")

    X_train_bal, y_train_bal = oversample(X_train, y_train)

    results, fitted = {}, {}
    for name, model in build_models().items():
        pipe = make_pipeline(model)
        cv = cross_validate(pipe, X_train, y_train)
        pipe.fit(X_train_bal, y_train_bal)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, prob)
        results[name] = {
            "cv": cv,
            "test": scores(y_test, pred, prob),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "roc_curve": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        }
        fitted[name] = pipe
        print(
            f"{name:<22} CV F1 {cv['mean']['f1']:.3f} ± {cv['std']['f1']:.3f} | "
            f"Test: accuracy {results[name]['test']['accuracy']:.3f}, "
            f"recall {results[name]['test']['recall']:.3f}, "
            f"F1 {results[name]['test']['f1']:.3f}"
        )

    # The best model is chosen from cross-validation (not from the test data),
    # so the test data remains an honest evaluation.
    # If several models are nearly tied (F1 difference < TIE_MARGIN), pick the
    # simplest: easier to explain and lower risk of overfitting.
    # The order in build_models() already goes from simplest upward.
    top_f1 = max(r["cv"]["mean"]["f1"] for r in results.values())
    best = next(n for n in results if results[n]["cv"]["mean"]["f1"] >= top_f1 - TIE_MARGIN)
    best_pipe = fitted[best]
    print(f"\nBest model: {best}")

    # Most influential factors: how much model performance drops when one
    # column is shuffled (permutation importance)
    imp = permutation_importance(
        best_pipe, X_test, y_test, scoring="roc_auc",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
    )
    importance = (
        pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean,
                      "std": imp.importances_std})
        .sort_values("importance", ascending=False)
        .round(4)
        .to_dict(orient="records")
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best,
            "defaults": typical_profile(X_train),
            # typical profile of employees who stayed, used to explain risk factors
            "stay_profile": typical_profile(X_train[y_train == 0]),
        },
        MODEL_PATH,
    )
    metrics = {
        "best_model": best,
        "tie_margin": TIE_MARGIN,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "rows": int(len(df)),
            "attrition": int(y.sum()),
            "attrition_rate": float(y.mean()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "models": results,
        "importance": importance,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=float))
    print(f"Model saved to {MODEL_PATH}")
    print(f"Evaluation results saved to {METRICS_PATH}")


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    main()
