from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

class Models:
    def __init__(self):
        self.models = {
            'logistic': LogisticRegression(),
            'decision_tree': DecisionTreeClassifier(),
            'random_forest': RandomForestClassifier()
        }
    def train(self, model, X, y):
        return model.fit(X, y)
