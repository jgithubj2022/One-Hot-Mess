import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from preprocess import get_fold,split_data, TARGET,build_preprocessor
from evaluation import evaluate_model


df = pd.read_csv("support2.csv")

#loading data w team shared split
train_df, test_def = split_data(df)
X_train = train_df.drop(columns=[TARGET]) #non outcome (inputs) drop our target
y_train = train_df[TARGET]#correct outcomes to learn from (target)

model = Pipeline([
    ("preprocess", build_preprocessor()),
    ("tree", DecisionTreeClassifier(random_state=42))
])
#connects our features to preprocessing -> decision tree.

#next setting up our param grid for my deicision tree
tree_param_grid =  {
    "tree__max_depth": [3,5,8, None],#arbitrarily chose 3,5,8  various depth settings to train new treesn,. none allowing unrestricted depth for tuning
    "tree__min_samples_leaf": [1,10,30],#requires this many training patients in each leaf, preventing small groups
    "tree__class_weight": [None, "balanced"]  
}

search = GridSearchCV(
    estimator = model,
    param_grid= tree_param_grid,
    cv =get_fold(), #we r using a stratified fold from wenshao so i j imported and called his function
    scoring =  {
        "precision": "precision",
        "recall" : "recall", #since accuracy may be unreliable because the outcomes are unbalanced in our dataset
        "f1": "f1", #how well does model balance precision and recall
        "roc_auc" : "roc_auc", #how well does the model rank patients who died from survivors
    },
    refit = "roc_auc",
    n_jobs= 1,#run one job at once up if takes too long
    return_train_score = True,
    verbose = 2 #provide progress after refitting pipelkine
)

search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print("Best mean CV ROC-AUC:", search.best_score_)

best_model = search.best_estimator_
best_tree = best_model.named_steps["tree"]

print("Tree depth:", best_tree.get_depth())
print("Number of leaves:", best_tree.get_n_leaves())


X_test = test_def.drop(columns=[TARGET])
y_test = test_def[TARGET]

print("\nTest results:")
results = evaluate_model(best_model, X_test, y_test)