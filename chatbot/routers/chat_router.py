from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger

from ..agents.langchain_agent import LangChainAgent
from ..models.chat_message_api import ChatRequest, ChatResponse
from ..services.message_service import MessageService
from utils.api_response import ApiResponse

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
