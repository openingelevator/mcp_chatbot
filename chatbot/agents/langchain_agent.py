from typing import List, Dict, Optional, AsyncGenerator
from langchain_openai import AzureChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain.callbacks import AsyncIteratorCallbackHandler
from tenacity import retry, stop_after_attempt, retry_if_result, wait_random
from loguru import logger

from .llm_agent import BaseLLMAgent
from config.settings import settings

class LangChainAgent(BaseLLMAgent):
    def __init__(self) -> None:
        self.llm = AzureChatOpenAI(
            azure_deployment=settings.llm.gpt['4o']['model'],
            openai_api_version=settings.llm.gpt['4o']['api_version'],
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
        )

    def _convert_messages(self, messages: List[Dict[str, str]], system_prompt: str) -> List[SystemMessage | HumanMessage | AIMessage]:
        """将消息格式转换为 LangChain 格式"""
        converted_messages = [SystemMessage(content=system_prompt)]
        
        for msg in messages:
            if msg['role'] == 'user':
                converted_messages.append(HumanMessage(content=msg['content']))
            elif msg['role'] == 'assistant':
                converted_messages.append(AIMessage(content=msg['content']))
                
        return converted_messages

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
        """非流式接口"""
        try:
            converted_messages = self._convert_messages(messages, prompt)
            chat_llm = self.llm
            chat_llm.streaming = False
            
            response = await chat_llm.agenerate([converted_messages])
            return response.generations[0][0].text
        except Exception as exc:
            logger.exception(exc)
            return None

    async def get_streaming_chat_response(
        self,
        messages: List[Dict[str, str]],
        prompt: str,
    ) -> AsyncGenerator[str, None]:
        """流式接口"""
        try:
            converted_messages = self._convert_messages(messages, prompt)
            streaming_llm = self.llm
            streaming_llm.streaming = True
            
            async for chunk in streaming_llm.astream(converted_messages):
                if chunk.content:
                    yield chunk.content
            
        except Exception as exc:
            logger.exception(exc)
            yield f"Error: {str(exc)}" 