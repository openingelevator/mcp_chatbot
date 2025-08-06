from langchain_openai import AzureChatOpenAI
from config.settings import settings

gpt_agent = AzureChatOpenAI(
    azure_deployment=settings.llm.gpt['4o']['model'],
    openai_api_version=settings.llm.gpt['4o']['api_version'],
    azure_endpoint=settings.llm.gpt['4o']['endpoint'],
    api_key=settings.llm.gpt['4o']['api_key'],
    temperature=0.7,
    streaming=True
)

def load_by_type(llm_type="gpt"):
    if llm_type == "gpt":
        return gpt_agent