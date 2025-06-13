from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from loguru import logger

from ..agents.langchain_agent import LangChainAgent
from ..agents.graph_agent import GraphAgent
from ..models.chat_message_api import ChatRequest, ChatResponse
from ..services.message_service import MessageService
from utils.api_response import ApiResponse

router = APIRouter(prefix="/chat", tags=["chat"])
agent = LangChainAgent()
message_service = MessageService()
system_prompt = 'You are a helpful assistant.'

# 存储活跃的 agent 实例
active_agents: Dict[str, GraphAgent] = {}

class MCPChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class MCPChatResponse(BaseModel):
    response: str
    session_id: str
    iterations: int
    messages: List[Dict[str, Any]]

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
                        yield f"data: {chunk}\n\n"
                
                # 在流式输出完成后保存消息
                complete_response = "".join(full_response)
                # logger.info(f"complete_response: {complete_response}")
                # 保存用户查询消息
                await message_service.save_messages(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    content=request.message_content,
                    role="user"
                )
                # 保存ai回复消息
                await message_service.save_messages(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    content=complete_response,
                    role="assistant"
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
        
        # 保存消息
        await message_service.save_messages(
            session_id=request.session_id,
            user_id=request.user_id,
            content=request.message_content,
            role="user"
        )
        await message_service.save_messages(
            session_id=request.session_id,
            user_id=request.user_id,
            content=response,
            role="assistant"
        )
        
        return ApiResponse.success(data=ChatResponse(response=response), msg="聊天成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/mcp", response_model=MCPChatResponse)
async def chat_with_mcp(request: MCPChatRequest, background_tasks: BackgroundTasks):
    """使用 MCP 工具进行对话"""
    session_id = request.session_id
    
    try:
        # 如果是新会话，创建新的 agent
        if session_id not in active_agents:            
            logger.info(f"创建新的 agent 实例，会话ID: {session_id}")
            agent = GraphAgent()
            await agent.initialize()
            active_agents[session_id] = agent
            
            # 注册清理任务
            background_tasks.add_task(cleanup_agent, session_id)
        
        # 获取 agent 实例
        agent = active_agents[session_id]
        
        # 运行对话
        logger.info(f"开始处理会话 {session_id} 的请求")
        result = await agent.run(request.message, session_id)
        
        return MCPChatResponse(
            response=result["response"],
            session_id=result["session_id"],
            iterations=result["iterations"],
            messages=[
                {
                    "role": msg.type,
                    "content": msg.content,
                    "name": getattr(msg, "name", None),
                    "tool_calls": msg.additional_kwargs.get("function_call")
                }
                for msg in result["messages"]
            ]
        )
        
    except Exception as e:
        logger.exception(f"处理会话 {session_id} 的请求时发生错误: {str(e)}")
        # 如果发生错误，清理 agent
        if session_id in active_agents:
            await cleanup_agent(session_id)
        raise HTTPException(
            status_code=500,
            detail=f"处理请求时发生错误: {str(e)}"
        )

async def cleanup_agent(session_id: str):
    """清理 agent 资源"""
    if session_id in active_agents:
        logger.info(f"清理会话 {session_id} 的资源")
        try:
            await active_agents[session_id].cleanup()
        except Exception as e:
            logger.exception(f"清理会话 {session_id} 的资源时发生错误: {str(e)}")
        finally:
            del active_agents[session_id]
            logger.info(f"会话 {session_id} 的资源已清理")

@router.delete("/mcp/{session_id}")
async def end_session(session_id: str):
    """结束指定会话"""
    if session_id not in active_agents:
        raise HTTPException(
            status_code=404,
            detail=f"会话不存在: {session_id}"
        )
    
    await cleanup_agent(session_id)
    return {"message": f"会话 {session_id} 已结束"}
