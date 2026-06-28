import pandas as pd

class DummyModel:
    """A class that represents a dummy model."""
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the DummyModel."""
        self.__sample_size = X_train.shape[0]  # Assuming X_train is defined in the context