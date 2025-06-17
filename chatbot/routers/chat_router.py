import json
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from loguru import logger
from ..agents.langchain_agent import LangChainAgent
from ..agents.graph_agent import GraphAgent, AgentState
from ..models.chat_message_api import ChatRequest, ChatResponse, MCPChatResponse
from ..services.message_service import MessageService
from utils.api_response import ApiResponse
from utils.message_converter import convert_messages_to_langchain, convert_langchain_to_response

router = APIRouter(prefix="/chat", tags=["chat"])
agent = LangChainAgent()
message_service = MessageService()
system_prompt = 'You are a helpful assistant.'

@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天接口"""
    try:
        # 获取历史消息
        history_messages = await message_service.get_history_messages(request.session_id)
        
        messages = history_messages + [
            {
                "role": "user",
                "content": request.message_content
            }
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        # 用于收集完整的AI生成内容
        full_response = []
        
        async def generate():
            try:
                async for chunk in agent.get_streaming_chat_response(
                    messages=messages,
                    prompt=system_prompt
                ):
                    if chunk:
                        full_response.append(chunk)
                        content = json.dumps(
                            {
                                "type": "text",
                                "content": chunk
                            },
                            ensure_ascii=False
                        )
                        yield f"data: {content}\n\n"
                
                # 在流式输出完成后保存消息
                complete_response = "".join(full_response)
                # logger.info(f"complete_response: {complete_response}")
                
                # 批量保存用户消息和AI回复
                messages_to_save = [
                    {
                        "role": "user",
                        "content": request.message_content
                    },
                    {
                        "role": "assistant",
                        "content": complete_response
                    }
                ]
                
                await message_service.save_messages_batch(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    messages=messages_to_save
                )
            except Exception as e:
                logger.exception(e)
                yield f"data: Error: {str(e)}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("", response_model=ApiResponse[ChatResponse])
async def chat(request: ChatRequest):
    """非流式聊天接口"""
    try:
        # 获取历史消息
        history_messages = await message_service.get_history_messages(request.session_id)
        
        messages = history_messages + [
            {
                "role": "user",
                "content": request.message_content
            }
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        response = await agent.get_chat_response(
            messages=messages,
            prompt=system_prompt
        )
        
        # 批量保存用户消息和AI回复
        messages_to_save = [
            {
                "role": "user",
                "content": request.message_content
            },
            {
                "role": "assistant",
                "content": response
            }
        ]
        
        await message_service.save_messages_batch(
            session_id=request.session_id,
            user_id=request.user_id,
            messages=messages_to_save
        )
        
        return ApiResponse.success(data=ChatResponse(response=response), msg="聊天成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/mcp", response_model=ApiResponse[MCPChatResponse])
async def chat_with_mcp(request: ChatRequest, background_tasks: BackgroundTasks):
    """使用 MCP 工具进行对话"""
    session_id = request.session_id
    
    try:             
        # 获取 agent 实例
        agent = GraphAgent()
        await agent.initialize()
        
        # 运行对话
        logger.info(f"开始处理会话 {session_id} 的请求")
        history_messages = await message_service.get_history_messages(session_id)
        messages = history_messages + [
            {
                "role": "user",
                "content": request.message_content
            }
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        # 将messages转换为BaseMessage
        messages = convert_messages_to_langchain(messages)
        logger.info(f"messages: {messages}")
        initial_state = AgentState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        result = await agent.run(initial_state)
        
        # 准备批量保存的消息列表
        messages_to_save = convert_langchain_to_response(result["messages"])
        # 去除历史消息
        messages_to_save = messages_to_save[len(history_messages):]
        
        # 批量保存消息
        await message_service.save_messages_batch(
            session_id=session_id,
            user_id=request.user_id,
            messages=messages_to_save
        )
        
        # 注册清理任务
        background_tasks.add_task(agent.cleanup)
        
        return  ApiResponse.success(data=MCPChatResponse(
            iterations=result["iterations"],
            messages=messages_to_save
        ))
        
    except Exception as e:
        logger.exception(f"处理会话 {session_id} 的请求时发生错误: {str(e)}")
        # 如果发生错误，清理 agent
        await agent.cleanup()
        raise HTTPException(
            status_code=500,
            detail=f"处理请求时发生错误: {str(e)}"
        )
