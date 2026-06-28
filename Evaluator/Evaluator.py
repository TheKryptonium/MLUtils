import os
from datetime import datetime


class Evaluator:
    """Evaluator for handling model evaluation and saving."""
    
    def __init__(self, X_train, y_train, X_test, y_test, X_val=None, y_val=None):
        """Initialize the Evaluator with training, testing, and optional validation data."""       
        if os.isdir("models"):
            os.mkdir("models")
            
        if os.isdir("models/perfs"):
            os.mkdir("models/perfs")
            
        if os.isdir("models/saved"):
            os.mkdir("models/saved")
                    
        if os.isdir("figures"):
            os.mkdir("figures")
            
        self.model_names = []
        self.test_scores = []
        self.train_scores = []
        self.val_scores = []
        