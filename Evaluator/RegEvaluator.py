import datetime
from sklearn import metrics
from Evaluator import Evaluator
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import joblib
from DummyModel import RegModel
from sklearn.metrics import root_mean_squared_error as rmse 
from sklearn.metrics import r2_score


class RegEvaluator(Evaluator):
    """Evaluator for handling regression model evaluation and saving."""
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RegEvaluator with training, testing, and optional validation data."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
        self.__model_names = []
        self.__models = []
        
        self.__test_rmse = []
        self.__train_rmse = []
        
        self.__train_r2 = []
        self.__test_r2 = []
        
        if self.__has_validation:
            self.__val_r2 = []
            self.__val_rmse = []
        
    
    def evaluate(self, model, metric: str="rmse"):
        """Evaluate the given regression model."""
        
        model_name  = model.__class__.__name__

        if metric == "rmse":
            model.fit(self.X_train, self.y_train)
            train_score = rmse(self.y_train, model.predict(self.X_train), squared=False)
            test_score = rmse(self.y_test, model.predict(self.X_test), squared=False)
            
            self.__model_names.append(model_name)
            self.__models.append(model)
            self.__train_rmse.append(train_score)
            self.__test_rmse.append(test_score)
            
            if self.__has_validation:
                val_score= rmse(self.y_val, model.predict(self.X_val), squared=False)
                self.__val_rmse.append(val_score)
            
                
        if metric == "r2":
            model.fit(self.X_train, self.y_train)
            train_score = r2_score(self.y_train, model.predict(self.X_train))
            test_score = r2_score(self.y_test, model.predict(self.X_test))
            
            self.__model_names.append(model_name)
            self.__models.append(model)
            self.__train_r2.append(train_score)
            self.__test_r2.append(test_score)
            
            if self.__has_validation:
                val_r2 = r2_score(self.y_val, model.predict(self.X_val))
                self.__val_r2.append(val_r2)
            
            if metric not in ["rmse", "r2"]:
                raise ValueError("Invalid metric. Choose either 'rmse' or 'r2'.")
            
        return f'Train {metric.upper()}: {train_score}, Test {metric.upper()}: {test_score}, Validation {metric.upper()}: {val_score if self.__has_validation else "N/A"}'
            
    
    def save_perf(self, fname=None)-> pd.DataFrame:
        """Save the performance metrics of evaluated models to a CSV file."""
        if self.__has_validation:
            perf_df = pd.DataFrame({
                "Name": self.__model_names,
                "Model":self.__models,
                "Train RMSE": self.__train_rmse,
                "Test RMSE": self.__test_rmse,
                "Validation RMSE": self.__val_rmse,
                "Train R2": self.__train_r2,
                "Test R2": self.__test_r2,
                "Validation R2": self.__val_r2
            }).sort_values(by="Test RMSE", ascending=False)
        else:
            perf_df = pd.DataFrame({
                "Name": self.__model_names,
                "Model": self.__models,
                "Train RMSE": self.__train_rmse,
                "Test RMSE": self.__test_rmse,
                "Train R2": self.__train_r2,
                "Test R2": self.__test_r2
            }).sort_values(by="Test RMSE", ascending=False)
        
        
        if fname is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f'performance_{timestamp}'
        
                
        perf_df.to_csv(f'models/perfs/{fname}.csv', index=False)
        
        
        return perf_df
    
    
    def visualize_perf(self):
        """"Visualize performance metrics of evaluated models graphically"""
        
        perf_df = self.save_perf()
        px.histogram(perf_df,
                    x='RMSE',
                    y='Model',
                    title='Model Ranking performance by RMSE')
    
    def best_model(self):
        """Return the model which presents the best RMSE performance"""
        return self.save_perf().iloc[0]
    
    # def observ_model(self, feature: str,model=None)->None:
    #         """"Compare the model predictions with the real test values"""
    #         model = self.best_model()['Model']

    #         if feature not in list(self.__X_train.columns):
    #             raise ValueError(f"{feature} is not a column in this dataset")

    #         plt.title(f"{model.__class__.__name__} observations:")
    #         model.predict(self.__y_test).plot()
    #         self.__y_test.plot()
    #         plt.legend(['Predictions', 'Truth']) 


    
    def save_model(self, fname: str, model=None)->None:
        """Save a model"""
        if model is None:
            model = self.best_model()['Modeld']
        
        joblib.dump(model, f'models/saved/{fname}.pkl',compress=3)
    