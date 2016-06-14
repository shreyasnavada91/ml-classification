from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate(y_true, y_pred):
    return accuracy_score(y_true, y_pred)
