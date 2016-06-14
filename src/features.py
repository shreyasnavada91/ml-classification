from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest

class FeatureScaler:
    def __init__(self, method='standard'):
        self.scaler = StandardScaler()
    def fit_transform(self, X):
        return self.scaler.fit_transform(X)
