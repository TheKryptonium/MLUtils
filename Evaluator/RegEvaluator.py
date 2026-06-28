import Evaluator
import pandas as pd

class RegEvaluator(Evaluator):
    """Evaluator for handling regression model evaluation and saving."""
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RegEvaluator with training, testing, and optional validation data."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
    
    