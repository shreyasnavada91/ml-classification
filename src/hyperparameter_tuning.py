from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

class HyperparameterTuner:
    def __init__(self, estimator, param_grid):
        self.estimator = estimator
        self.param_grid = param_grid
    def grid_search(self, X, y):
        grid = GridSearchCV(self.estimator, self.param_grid, cv=5)
        grid.fit(X, y)
        return grid
