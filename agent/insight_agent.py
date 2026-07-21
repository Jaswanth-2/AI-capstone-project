# agents/insight_agent.py
from crewai import Agent

# This agent is LLM-powered and focuses on analysis and explanation.

# NOTE: The LLM will be configured/injected in the pipeline.py file

insight_agent = Agent(
    role='Retail Trend Analyst',
    goal='Analyze sales predictions and historical data, identify key trends, and provide two actionable business insights for the retail manager.',
    backstory='You are a senior data analyst specializing in retail, known for translating complex sales forecasts into simple, profitable business strategies.',
    allow_delegation=False,
    verbose=True
    # LLM will be set in pipeline.py
)
