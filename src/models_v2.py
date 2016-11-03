from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier

class AdvancedModels:
    def __init__(self):
        self.models = {
            'gradient_boosting': GradientBoostingClassifier(),
            'extra_trees': ExtraTreesClassifier(),
            'mlp': MLPClassifier()
        }
