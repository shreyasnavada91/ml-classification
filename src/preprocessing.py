from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer

class DataPreprocessor:
    def __init__(self, numeric_transformers='standard'):
        self.numeric_transformers = numeric_transformers
    def fit_transform(self, X):
        return StandardScaler().fit_transform(X)
