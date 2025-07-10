import itertools
import asyncio
from openai import AsyncAzureOpenAI
import time
from tqdm.asyncio import tqdm
from config.settings import settings
from typing import Type, TypeVar, AsyncGenerator, Any
from pydantic import BaseModel
import json
T = TypeVar('T', bound=BaseModel)

CONCURRENT_REQUEST_LIMIT = 15
MODEL_CONFIG = {
    "GPT4o-main": {
        "api_base": settings.llm.gpt['4o']['endpoint'],
        "api_key": settings.llm.gpt['4o']['api_key'],
        "model": "gpt-4o",
        "api_version": settings.llm.gpt['4o']['api_version']
    }
}

class APIModel:
    def __init__(self):
        self.model_pool = self.init_model_pool()
        self.semaphore = asyncio.Semaphore(CONCURRENT_REQUEST_LIMIT)

    # 初始化模型池
    def init_model_pool(self):
        clients = []
        for config in MODEL_CONFIG.values():
            client = AsyncAzureOpenAI(
                azure_endpoint=config["api_base"],
                api_key=config["api_key"],
                api_version=config["api_version"]
            )
            clients.append((client, config["model"]))
        return itertools.cycle(clients)  # 循环池

    # 异步请求，自动从池中获取模型
    async def request_with_fallback(
        self, 
        text, 
        temperature=0.7, 
        max_retries=3, 
        stream=False,
        messages=None,
        response_format=None
    ):
        attempts = 0
        while attempts < max_retries:
            client, model = next(self.model_pool)  # 从池中获取下一个模型
            # print(f"当前调用的模型: {model}")  # 打印出正在使用的模型名称
            async with self.semaphore:
                try:
                    start_time = time.time()
                    # 构建消息体
                    if messages is None:
                        messages = [{"role": "user", "content": text}]
                    
                    # 构建请求参数
                    params = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "stream": stream,
                    }
                    
                    # 如果有结构化输出格式，添加到请求参数中
                    if response_format:
                        params["response_format"] = {"type": "json_object"}
                    
                    # 执行异步请求
                    response = await client.chat.completions.create(**params)
                    
                    elapsed_time = time.time() - start_time
                    # print(f"请求耗时: {elapsed_time:.2f} 秒")  # 打印耗时
                    return response if stream else response.choices[0].message.content
                except Exception as e:
                    print(f"Request failed (attempt {attempts + 1}/{max_retries}): {e}")
                    attempts += 1
                    await asyncio.sleep(2)
        raise Exception("All models failed after maximum retries.")


    # 单条消息请求
    # async def chat(self, text, temperature=1):
    #     response = await self.request_with_fallback(text, temperature=temperature)
    #     return response
    async def chat(self, text, temperature=1):
        response = await self.request_with_fallback(text, temperature=temperature)
        while not response:  # 如果 response 为空，继续调用直到获取有效值
            response = await self.request_with_fallback(text, temperature=temperature)

        return response

    # 新增：流式聊天方法
    async def chat_stream(self, text, temperature=1) -> AsyncGenerator[Any, None]:
        """
        流式聊天方法，逐步返回模型生成的内容

        Args:
            text: 用户输入文本
            temperature: 温度参数
            
        Returns:
            生成器，产生模型响应的部分内容
        """
        stream_response = await self.request_with_fallback(
            text, 
            temperature=temperature, 
            stream=True
        )
        
        async for chunk in stream_response:
           if chunk is not None and len(chunk.choices) > 0:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    yield content


    # 批量请求
    async def batch_chat(self, text_batch, temperature=1):
        tasks = [self.chat(text, temperature=temperature) for text in text_batch]
        responses = []
        async for response in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
            responses.append(await response)
        return responses

    # 新增：结构化输出方法
    async def parse_structured_output(self, 
                                    messages, 
                                    response_model: Type[T],
                                    temperature=0.7) -> T:
        """
        使用模型解析结构化输出，返回符合指定Pydantic模型的数据
        
        Args:
            messages: 聊天消息列表
            response_model: Pydantic模型类型
            temperature: 温度参数
            
        Returns:
            解析后的结构化数据对象
        """
        
        # 获取客户端和模型
        client, model = next(self.model_pool)
        
        try:
            async with self.semaphore:
                completion = await client.beta.chat.completions.parse(
                    model=model,
                    messages=messages,
                    response_format=response_model,
                    temperature=temperature
                )
                
                # 获取解析后的结构化数据
                parsed_result = completion.choices[0].message.parsed
                
                return parsed_result
                
        except Exception as e:
            print(f"结构化解析失败: {e}")
            raise

    # 新增：流式结构化输出方法
    async def parse_structured_output_stream(self, 
                                          messages, 
                                          response_model: Type[T],
                                          temperature=0.7) -> AsyncGenerator[Any, None]:
        """
        使用模型解析结构化输出，以流式方式返回符合指定Pydantic模型的数据
        
        Args:
            messages: 聊天消息列表
            response_model: Pydantic模型类型
            temperature: 温度参数
            
        Returns:
            生成器，产生解析过程中的部分结果
        """
        
        # 获取客户端和模型
        client, model = next(self.model_pool)
        
        try:
            async with self.semaphore:
                # 获取模型的字段信息和类型
                schema = response_model.model_json_schema()
                json_format = {}
                for key, value in schema.get("properties").items():
                    json_format[key] = value.get("type", "")
                json_format_str = json.dumps(json_format)
                # 构建格式约束提示
                format_instructions = f"""
请以JSON格式返回结果，确保符合以下结构:
{json_format_str}
请直接返回有效的JSON，不要有任何其他文字说明，也不要将JSON放在markdown格式中
                    """
                # 添加格式约束到消息中
                format_messages = messages.copy()
                format_messages.append({"role": "user", "content": format_instructions})
                
                # 使用普通补全方法的流式模式
                stream = await client.chat.completions.create(
                    model=model,
                    messages=format_messages,
                    temperature=temperature,
                    stream=True
                )
                
                # 流式返回解析中的部分结果
                async for chunk in stream:
                    if chunk is not None and len(chunk.choices) > 0:
                        if chunk.choices[0].delta.content is not None:
                            content = chunk.choices[0].delta.content
                            yield content
        except Exception as e:
            print(f"流式结构化解析失败: {e}")
            raise

    # 新增：批量结构化输出方法
    async def batch_parse_structured_output(self, 
                                         messages_batch, 
                                         response_model: Type[T],
                                         temperature=0.7) -> list[T]:
        """
        批量处理结构化输出请求
        
        Args:
            messages_batch: 包含多组聊天消息的列表
            response_model: Pydantic模型类型
            temperature: 温度参数
            
        Returns:
            解析后的结构化数据对象列表
        """
        tasks = [self.parse_structured_output(messages, response_model, temperature) 
                for messages in messages_batch]
        
        responses = []
        async for response in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
            try:
                result = await response
                responses.append(result)
            except Exception as e:
                print(f"批量结构化解析中的单个请求失败: {e}")
                responses.append(None)  # 添加None表示失败的请求
                
        return responses