import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

SEED = 42

#1.
data = loadmat("cardio.mat")
X, y = data["X"], data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.4, random_state=SEED, stratify=y
)

#5.
to_sklearn = lambda labels: 1 - 2 * labels 
y_train_sk, y_test_sk = to_sklearn(y_train), to_sklearn(y_test)

contamination = y_train.mean()
print(f"Train contamination rate: {contamination:.4f}")

#4. 
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("ocsvm", OneClassSVM())
])

#2.
param_grid = [
    {
        "ocsvm__kernel": ["linear"],
        "ocsvm__nu": [0.05, contamination, 0.2, 0.3, 0.5],
    },
    {
        "ocsvm__kernel": ["rbf", "poly", "sigmoid"],
        "ocsvm__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
        "ocsvm__nu": [0.05, contamination, 0.2, 0.3, 0.5]
    }
]

#3.
grid = GridSearchCV(pipe, param_grid, scoring="balanced_accuracy", cv=5, n_jobs=-1,
                     refit=True)
grid.fit(X_train, y_train_sk)

#6.
print(f"Best parameters: {grid.best_params_}")
print(f"Best CV balanced accuracy (train): {grid.best_score_:.4f}")

y_pred = grid.best_estimator_.predict(X_test)
print(f"Balanced accuracy on the test set: "
      f"{balanced_accuracy_score(y_test_sk, y_pred):.4f}")