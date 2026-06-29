from DummyModel import DummyModel
import pandas as pd
import numpy as np


class ClassModel(DummyModel):
    """A class that represents a classification dummy model."""
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the ClassModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        

class MajorityClassModel(ClassModel):
    """A class that represents a majority class model."""
    name = "MajorityClassModel"
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the MajorityClassModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        self.__majority_class = None
        
    def fit(self)-> None:
        """Fit the majority class model to the training data."""
        self.__majority_class = self.y_train.mode()[0]
        
    def predict(self, X)-> pd.Series:
        """Predict using the majority class model."""
        return pd.Series([self.__majority_class] * len(X))
    

class RandomClassModel(ClassModel):
    """A class that represents a random class model."""
    name = "RandomClassModel"
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RandomClassModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
    def fit(self)-> None:
        """Fit the random class model to the training data."""
        pass  # No fitting required for random class model
        
    def predict(self, X)-> pd.Series:
        """Predict using the random class model."""
        return pd.Series(np.random.choice(self.y_train, size=len(X)))