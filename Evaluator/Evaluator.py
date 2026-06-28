import os
import pandas as pd
from datetime import datetime


class Evaluator:
    """Evaluator for handling model evaluation and saving."""
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the Evaluator with training, testing, and optional validation data."""       
        
        self.__model_names = []
        self.__test_scores = []
        self.__train_scores = []
        
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.X_val = X_val
        self.y_val = y_val       
        
        if self.X_val is not None and self.y_val is not None:
            self.__has_validation = True 
        
        if self.__has_validation:
            self.__val_scores = []

        
        if os.isdir("models"):
            os.mkdir("models")
            
        if os.isdir("models/perfs"):
            os.mkdir("models/perfs")
            
        if os.isdir("models/saved"):
            os.mkdir("models/saved")
                    
        if os.isdir("figures"):
            os.mkdir("figures")
            

        