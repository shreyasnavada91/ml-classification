from sklearn.model_selection import cross_val_score

def cross_validate(model, X, y, cv=5):
    return cross_val_score(model, X, y, cv=cv)
