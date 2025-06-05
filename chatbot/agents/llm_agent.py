from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Literal

from openai import AsyncAzureOpenAI, APIError
import yaml
from tenacity import retry, stop_after_attempt, retry_if_result, wait_random
from loguru import logger

from utils.misc import get_work_dir
from config.settings import settings

    
LLMType = Literal['GPT', 'DeepSeek', 'LangChain']


class BaseLLMAgent(ABC):
    @staticmethod
    def get_system_prompt(content: str) -> Dict[str, str]:
        return {'role': 'system', 'content': content}
    
    @staticmethod
    def get_user_message(content: str) -> Dict[str, str]:
        return {'role': 'user', 'content': content}
    
    @staticmethod
    def get_assistant_message(content: str) -> Dict[str, str]:
        return {'role': 'assistant', 'content': content}
    
    @abstractmethod
    async def get_chat_response(
        self, 
        messages: List[Dict[str, str]], 
        prompt: str,
    ) -> Optional[str]:
        pass

def load_by_type(type: LLMType) -> BaseLLMAgent:
    if type == 'GPT':
        return GPTAgent()
    elif type == 'LangChain':
        from .langchain_agent import LangChainAgent
        return LangChainAgent()
    else:
        raise ValueError(f'Unsupported LLM type: {type}')

class GPTAgent(BaseLLMAgent):
    def __init__(self) -> None:
        self.client = AsyncAzureOpenAI(
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
            api_version=settings.llm.gpt['4o']['api_version'],
        )
        self.model = settings.llm.gpt['4o']['model']
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_random(min=1, max=2),
        retry=retry_if_result(lambda x: x is None),
    )
    async def get_chat_response(
        self, 
        messages: List[Dict[str, str]], 
        prompt: str,
    ) -> Optional[str]:
        messages = [self.get_system_prompt(prompt)] + messages
        try:
            chat_completions = await self.client.chat.completions.create(
                model=self.model, messages=messages,
            )
            return chat_completions.choices[0].message.content
        except APIError as exc:
            # NOTE Chat with GPT might fail due to content filter.
            logger.warning(str(exc))
            return exc.message
        except Exception as exc:
            logger.exception(exc)
            
# async def main():
#     agent = GPTAgent()
#     messages = [
#         {
#             'role': 'user',
#             'content': 'what is the capital of France?'
#         }
#     ]
#     response = await agent.get_chat_response(messages, 'What is the capital of France?') 
#     print(response)

# if __name__ == '__main__':
#     import asyncio
#     asyncio.run(main())