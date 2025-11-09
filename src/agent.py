from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from .tools import get_user_location, get_weather_for_location, calculate
from .custom_types import Context, ResponseFormat
from .middlewares import log_tool_call, log_before_model, token_cost_calculator
from .model import model_ollama, model_gemini_2_5_pro, model_gemini_2_5_flash, model_azure_gpt_5
from .prompts.system_prompt import SYSTEM_PROMPT

# Set up memory
checkpointer = InMemorySaver()

model = model_azure_gpt_5

# Create agent
agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    middleware=[log_before_model, log_tool_call, token_cost_calculator],
    tools=[get_user_location, get_weather_for_location, calculate],
    context_schema=Context,
    response_format=ResponseFormat,
    checkpointer=checkpointer
)

