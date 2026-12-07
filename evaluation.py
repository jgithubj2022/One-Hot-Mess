from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

#building an evaluation quick access function for anyone who needs it

def evaluate_model(model, X, y):

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y, y_pred, labels=[0, 1]
    ).ravel()

    results = {
        #accuracy = (tp + tn) / (tp + tn + fp + fn),
        "Accuracy": accuracy_score(y, y_pred),

        #Precision = tp / (tp + fp)
        "Precision": precision_score(y, y_pred, zero_division=0),

        #recall = tp / (tp + fn)
        "Recall": recall_score(y, y_pred),

        #F1 = 2 * (precision * recall) / (precision + recall)
        "F1": f1_score(y, y_pred),
        
        #Roc-AUC = (tp / (tp + fn)) * (fp / (fp + tn))
        "ROC-AUC": roc_auc_score(y, y_prob),
    }

    for metric, score in results.items():
        print(f"{metric}: {score:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, y_pred, labels=[0, 1]))

    return results


#To use this, just simply copy and paste the code below:

#from evaluation import evaluate_model
#evaluate_model(model, X_test, y_test)
