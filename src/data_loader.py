import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

def load_iris():
    iris = load_iris()
    return iris.data, iris.target
