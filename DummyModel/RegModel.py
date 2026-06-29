from DummyModel import DummyModel
import numpy as np
import pandas as pd


class RegModel(DummyModel):
    """A class that represents a regression model."""
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RegModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)

        

class MeanModel(RegModel):
    """A class that represents a mean model."""
    name = "MeanModel"
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the MeanModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        self.__mean = None
        
    def fit(self)-> None:
        """Fit the mean model to the training data."""
        self.__mean = np.mean(self.y_train)
        
    def predict(self, X)-> np.ndarray:
        """Predict using the mean model."""
        return np.full(self.__sample_size, fill_value=self.__mean)
    

class MedianModel(RegModel):
    """A class that represents a median model."""
    name = "MedianModel"
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the MedianModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        self.__median = None
        
    def fit(self)-> None:
        """Fit the median model to the training data."""
        self.__median = np.median(self.y_train)
        
    def predict(self, X)-> np.ndarray:
        """Predict using the median model."""
        return np.full(self.__sample_size, fill_value=self.__median)


class RandomModel(RegModel):
    """A class that represents a random model."""
    name = "RandomRegressionModel"
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RandomModel."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
    def fit(self)-> None:
        """Fit the random model to the training data."""
        pass  # No fitting required for random model
        
    def predict(self, X)-> np.ndarray:
        """Predict using the random model."""
        return np.random.choice(self.y_train, size=self.__sample_size)