from sklearn import metrics

import Evaluator
import pandas as pd
from DummyModel import RegModel
from sklearn.metrics import root_mean_squared_error as rmse 
from sklearn.metrics import r2_score


class RegEvaluator(Evaluator):
    """Evaluator for handling regression model evaluation and saving."""
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RegEvaluator with training, testing, and optional validation data."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
    
    def evaluate(self, model, model_name: str, metric: str="rmse"):
        """Evaluate the given regression model."""

        if metric == "rmse":
            model.fit(self.X_train, self.y_train)
            train_score = metrics[metric](self.y_train, model.predict(self.X_train), squared=False if metric == "rmse" else True)
            test_score = metrics[metric](self.y_test, model.predict(self.X_test), squared=False if metric == "rmse" else True)
            
            self.__model_names.append(model_name)
            self.__train_scores.append(train_score)
            self.__test_scores.append(test_score)
            
            if self.__has_validation:
                val_r2 = r2_score(self.y_val, model.predict(self.X_val))
                self.__val_scores.append(val_r2)