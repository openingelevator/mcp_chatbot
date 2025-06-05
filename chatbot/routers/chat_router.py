from typing import List, Dict, Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

from ..agents.langchain_agent import LangChainAgent

router = APIRouter(prefix="/chat", tags=["chat"])
agent = LangChainAgent()
system_prompt = 'You are a helpful assistant.'

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天接口"""
    try:
        async def generate():
            try:
                async for chunk in agent.get_streaming_chat_response(
                    messages=[msg.model_dump() for msg in request.messages],
                    prompt=system_prompt
                ):
                    if chunk:
                        yield f"data: {chunk}\n\n"
            except Exception as e:
                logger.exception(e)
                yield f"data: Error: {str(e)}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("")
async def chat(request: ChatRequest):
    """非流式聊天接口"""
    try:
        response = await agent.get_chat_response(
            messages=[msg.model_dump() for msg in request.messages],
            prompt=system_prompt
        )
        return {"response": response}
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))
