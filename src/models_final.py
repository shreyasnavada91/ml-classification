from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier

class ModernModels:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(),
            'gradient_boosting': GradientBoostingClassifier(),
            'hist_gb': HistGradientBoostingClassifier(),
            'voting': VotingClassifier()
        }
    def fit(self, model, X, y):
        return model.fit(X, y)
