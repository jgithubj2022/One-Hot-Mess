import pandas as pd
import pickle
import matplotlib.pyplot as plt
from preprocess import split_data, build_preprocessor, get_fold 
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, GridSearchCV
from evaluation import evaluate_model
from sklearn.metrics import ConfusionMatrixDisplay

df = pd.read_csv("support2.csv")

train_df, test_df = split_data(df)
print(f"Full dataset: {df.shape[0]:,} patients, {df.shape[1]} columns")
print(f"Training set: {train_df.shape[0]:,} patients")
print(f"Testing set:  {test_df.shape[0]:,} patients")

X_train = train_df.drop(columns = ["hospdead"])
y_train = train_df["hospdead"]

model = Pipeline([
    ("preprocess", build_preprocessor()),
    ("lr", LogisticRegression(max_iter = 1000))
])

baseline_scores = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=get_fold(),
    scoring="roc_auc",
    return_train_score=True
)
print("Validation ROC-AUC by fold:", baseline_scores["test_score"])
print(f"Mean validation ROC-AUC: {baseline_scores['test_score'].mean():.4f}")
print(f"Mean training ROC-AUC:   {baseline_scores['train_score'].mean():.4f}")

param_grid = [
    {
        "lr__C": [0.01, 0.1, 1, 10, 100],
        "lr__class_weight": [None, "balanced"]
    }
]

search = GridSearchCV(
    estimator = model,
    param_grid=param_grid,
    cv=get_fold(),
    scoring="roc_auc",
    return_train_score=True,
    verbose=1
)

search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print(f"Best validation ROC-AUC: {search.best_score_:.4f}")

best_model = search.best_estimator_

X_test = test_df.drop(columns=["hospdead"])

y_test = test_df["hospdead"]

test_results = evaluate_model(best_model, X_test, y_test)
with open("logistic_regression.pkl", "wb") as file:
    pickle.dump(best_model, file)

ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, display_labels=["Survived", "Died"], cmap="Blues", values_format="d")

plt.title("Logistic Regression: Test Confusion Matrix")
plt.show()