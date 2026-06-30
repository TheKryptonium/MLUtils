import datetime
from Evaluator import Evaluator
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from DummyModel.ClassModel import ClassModel
from sklearn.metrics import accuracy_score, f1_score , confusion_matrix


class ClassEvaluator(Evaluator):
    """Evaluator for handling regression model evaluation and saving."""
    
    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, X_val: pd.DataFrame=None, y_val: pd.Series=None):
        """Initialize the RegEvaluator with training, testing, and optional validation data."""
        super().__init__(X_train, y_train, X_test, y_test, X_val, y_val)
        
        self.__model_names = []
        self.__models = []
        
        self.__test_acc = []
        self.__train_acc = []
        
        self.__train_f1 = []
        self.__test_f1 = []
        
        if self.__has_validation:
            self.__val_f1 = []
            self.__val_acc = []
        
    
    def evaluate(self, model, metric: str="accuracy")-> str:
        """Evaluate the given regression model."""
        
        model_name  = model.__class__.__name__

        if metric == "accuracy":
            model.fit(self.X_train, self.y_train)
            train_score = accuracy_score(self.y_train, model.predict(self.X_train), squared=False)
            test_score = accuracy_score(self.y_test, model.predict(self.X_test), squared=False)
            
            self.__model_names.append(model_name)
            self.__models.append(model)
            self.__train_acc.append(train_score)
            self.__test_acc.append(test_score)
            
            if self.__has_validation:
                val_score= accuracy_score(self.y_val, model.predict(self.X_val), squared=False)
                self.__val_acc.append(val_score)
            
                
        if metric == "f1_score":
            model.fit(self.X_train, self.y_train)
            train_score = f1_score(self.y_train, model.predict(self.X_train))
            test_score = f1_score(self.y_test, model.predict(self.X_test))
            
            self.__model_names.append(model_name)
            self.__models.append(model)
            self.__train_f1.append(train_score)
            self.__test_f1.append(test_score)
            
            if self.__has_validation:
                val_f1 = f1_score(self.y_val, model.predict(self.X_val))
                self.__val_f1.append(val_f1)
            
            if metric not in ["accuracy", "f1_score"]:
                raise ValueError("Invalid metric. Choose either 'accuracy_score' or 'f1_score'.")
            
        return f'Train {metric.upper()}: {train_score}, Test {metric.upper()}: {test_score}, Validation {metric.upper()}: {val_score if self.__has_validation else "N/A"}'
            
    
    def save_perf(self, fname=None)-> pd.DataFrame:
        """Save the performance metrics of evaluated models to a CSV file."""
        if self.__has_validation:
            perf_df = pd.DataFrame({
                "Name": self.__model_names,
                "Model": self.__models,
                "Train Accuracy": self.__train_acc,
                "Test ACCuracy": self.__test_acc,
                "Validation Accuracy": self.__val_acc,
                "Train f1_score": self.__train_f1,
                "Test f1_score": self.__test_f1,
                "Validation f1_score": self.__val_f1
            }).sort_values(by="Test Accuracy", ascending=False)
        else:
            perf_df = pd.DataFrame({
                "Name": self.__model_names,
                "Model": self.__models,
                "Train Accuracy": self.__train_acc,
                "Test Accuracy": self.__test_acc,
                "Train f1_score": self.__train_f1,
                "Test f1_score": self.__test_f1
            }).sort_values(by="Test Accuracy", ascending=False)
        
        
        if fname is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f'performance_{timestamp}'
        
        
        perf_df.to_csv(f'models/perfs/{fname}.csv', index=False)
        
        return perf_df
    
    
    def visualize_perf(self, metric="accuracy")->None:
        """"Visualize performance metrics of evaluated models graphically"""
        
        if metric=="accuracy":
            perf_df = self.save_perf()
            px.histogram(perf_df,
                        x='Test Accuracy',
                        y='Name',
                        title='Model Ranking performance by test accuracy')
        
        if metric=="f1_score":
            perf_df = self.save_perf().sort_values(by='f1_score', ascending=False)
            px.histogram(perf_df,
                        x='Test Accuracy',
                        y='Name',
                        title='Model Ranking performance by test f1_score')            
    
    
    def best_model(self, metric="accuracy"):
        """Return the model which presents the best RMSE performance"""
        if metric=="accuracy":
            return self.save_perf().iloc[0]
        if metric=='f1_score':
            return self.save_perf().sort_values(by="Test f1_score", ascending=False).iloc[0] 
        
    
    # def observ_model(self, model=None):
    #     """Visualize the confusion matrix of a specified model"""
    #     if model is None:
    #         model = self.best_model()['Model'] 
        
    #     conf_matrix  = confusion_matrix(self.__y_test, model.predict(self.__X_test))
        
    #     plt.title(f'Confusion Matrix of {model.__class__.__name__}')
    #     sns.heatmap(conf_matrix,cmap='Blues')
        
        
    def save_model(self, fname: str, model=None)->None:
        """Save a model"""
        if model is None:
            model = self.best_model()['Model']
        
        joblib.dump(model, f'models/saved/{fname}.pkl',compress=3)
    