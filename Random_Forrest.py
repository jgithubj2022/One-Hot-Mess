import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from preprocess import get_fold, split_data, TARGET, SEED, build_preprocessor
from evaluation import evaluate_model


#I referenced the code from the homework3 colab notebook

#pull datafile
df = pd.read_csv("support2.csv")

#spliting training and test, using preprocess file
train_df, test_df = split_data(df)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

#building pipeline
forest = Pipeline([
    ("preprocess", build_preprocessor()),
    ("rf", RandomForestClassifier(random_state=SEED))
])

#5 fold cross validation
baseline_scores = cross_validate(
    forest,
    X_train,
    y_train,
    cv=get_fold(),
    scoring="roc_auc",
    return_train_score=True,
    n_jobs=-1
)

#Testing baseline model
print("Baseline Training:", baseline_scores["train_score"].mean())
print("Baseline Validation:", baseline_scores["test_score"].mean())

#using grid search to find the most optimal forrest
pgrid_forest = {
    "rf__n_estimators": [100, 200, 400],
    "rf__max_depth": [5, 10, None],
    "rf__min_samples_leaf": [1, 2, 5],
    "rf__max_features": ["sqrt", "log2"],
    "rf__class_weight": [None, "balanced"]
}


grid_search_forest = GridSearchCV(
    forest,
    pgrid_forest,
    cv=get_fold(),
    scoring="roc_auc",
    n_jobs=-1,
    return_train_score=True
)


grid_search_forest.fit(X_train, y_train)


print("Performance:", grid_search_forest.best_score_)
print("Best hyperparameters:", grid_search_forest.best_params_)


best_model = grid_search_forest.best_estimator_

#evaluating using functions in the evaluation file: precision, accuraccy, recall .etc
results = evaluate_model(best_model, X_test, y_test)
