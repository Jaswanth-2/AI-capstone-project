import pandas as pd
from crewai import Crew, Process, Task
from google import genai
import os

# Load LLM agents
from agent.insight_agent import insight_agent 
from agent.report_agent import report_agent 
# Load ML agent (Tool)
from agent.prediction_agent import prediction_agent_instance

# The os.environ settings (CREWAI_PROVIDER, OPENAI_API_KEY) were moved to agent_app.py
# to ensure they are set BEFORE the agents are initialized.

# 3. Get actual Gemini API Key from environment
gemini_api_key = os.getenv("GEMINI_API_KEY")

try:
    if not gemini_api_key:
        # If the key is somehow not loaded, we stop here.
        raise ValueError("GEMINI_API_KEY not found in environment.")

    # 4. Configure Gemini SDK using the key
    genai.configure(api_key=gemini_api_key)
    llm_model = genai.GenerativeModel('gemini-1.5-flash')
    
    # 5. Inject the LLM into the LLM-based agents
    insight_agent.llm = llm_model
    report_agent.llm = llm_model
    
except Exception as e:
    print(f"Error configuring Gemini or CrewAI LLM: {e}")
    llm_model = None

def run_multi_agent_analysis(input_df: pd.DataFrame):
    """
    Runs the full multi-agent workflow: ML Prediction -> Insight -> Report.
    Returns the final report text and the DataFrame with predictions.
    """
    if llm_model is None:
        return "❌ ERROR: LLM Model is not configured. Check GEMINI_API_KEY and pipeline.py.", input_df

    # 1. Run the ML Prediction (outside CrewAI Task for tight integration)
    df_with_predictions = prediction_agent_instance.execute_prediction_task(input_df.copy())

    # Prepare data sample and key statistics for the LLM agents
    prediction_summary = df_with_predictions[['Date', 'Weekly_Sales', 'Predicted_Sales']].tail(10).to_string()
    
    # 2. Insight Task (LLM Agent) - Takes the prediction summary and general data structure
    insight_task = Task(
        description=f"""
        Analyze the following prediction summary and overall dataset features (like MarkDowns, CPI, and Holidays).
        Identify the highest and lowest predicted sales weeks. Provide two specific, actionable business insights and a summary of trends.
        
        Prediction Data Sample (Last 10 Rows):
        {prediction_summary}
        """,
        agent=insight_agent,
        expected_output="A summary of 3-4 key insights and 2 specific business actions (1-2 paragraphs total)."
    )

    # 3. Reporting Task (LLM Agent) - Uses the output of the Insight Agent
    report_task = Task(
        description="Generate a professional sales forecast executive summary report. Use the insights provided, highlight the overall prediction quality (R2 was 0.9542), and include a section for Strategic Recommendations.",
        agent=report_agent,
        context=[insight_task], 
        expected_output="A full, final professional sales analysis report in clean Markdown format."
    )

    # Create the Crew (only LLM agents participate in the coordinated workflow)
    project_crew = Crew(
        agents=[insight_agent, report_agent],
        tasks=[insight_task, report_task],
        process=Process.sequential,
        verbose=1 
    )

    # Kick off the workflow
    final_report = project_crew.kickoff(inputs={})
    
    return final_report, df_with_predictions