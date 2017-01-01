from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class MLPipeline:
    def __init__(self, steps):
        self.steps = steps
        self.pipeline = Pipeline(steps)
    def fit(self, X, y):
        return self.pipeline.fit(X, y)
