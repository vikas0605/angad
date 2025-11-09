import os
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv


load_dotenv()

# local ollama model
model_ollama = init_chat_model(
    "ollama:gpt-oss:20b",
    temperature=0
)

# os.environ["GOOGLE_API_KEY"]
model_gemini_2_5_pro = init_chat_model("google_genai:gemini-2.5-pro")
model_gemini_2_5_flash = init_chat_model("google_genai:gemini-2.5-flash")

# azure openai model configuration
# os.environ["AZURE_OPENAI_API_KEY"]
# os.environ["AZURE_OPENAI_ENDPOINT"]
# os.environ["OPENAI_API_VERSION"]
# os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"]

model_azure_gpt_5 = init_chat_model(
    "azure_openai:gpt-5",
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
)