import joblib
import pandas as pd
from crewai import Agent

# This agent handles the actual machine learning model execution. 
# It is designed to be Non-LLM based (llm=False) for speed and accuracy.

class PredictionAgent(Agent):
    def __init__(self):
        # 1. Load the trained model and preprocessor pipeline
        try:
            self.model = joblib.load("../model/model.pkl") 
            self.preprocessor = joblib.load("../model/preprocessor.pkl")
        except FileNotFoundError:
            raise Exception("ML Model files not found. Ensure model/model.pkl and model/preprocessor.pkl exist.")

        # 2. Initialize the CrewAI Agent
        super().__init__(
            role="Sales Forecasting Engine",
            goal="Accurately predict Weekly Sales for input data using a trained XGBoost model.",
            backstory="You are a highly specialized, non-LLM machine learning engine. Your only task is to execute the sales prediction using the saved model and preprocessor.",
            allow_delegation=False,
            verbose=False, 
            llm=False # Critical: This agent uses the ML model, not the LLM
        )
        
    def execute_prediction_task(self, input_df: pd.DataFrame):
        """Executes the prediction task and returns the DataFrame with predictions."""
        
        # Prepare data for prediction: ensure data structure matches training
        X_data = input_df.drop(columns=['Weekly_Sales'], errors='ignore')
        
        # Transform the data using the saved preprocessor
        X_processed = self.preprocessor.transform(X_data)
        
        # Predict
        predictions = self.model.predict(X_processed)
        
        # Add predictions back to the input dataframe
        input_df['Predicted_Sales'] = predictions
        
        # We only return the resulting DataFrame; no Streamlit calls here.
        return input_df

# Instantiate the agent once for use in the pipeline
prediction_agent_instance = PredictionAgent()