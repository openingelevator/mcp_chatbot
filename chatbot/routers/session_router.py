from fastapi import APIRouter, HTTPException
from loguru import logger

from ..models.chat_message_api import (
    CreateSessionRequest,
    CreateSessionResponse,
    DeleteSessionResponse,
    UpdateSessionRequest,
    DeleteSessionRequest,
    GetSessionsResponse,
    SessionInfo,
    GetMessagesResponse,
)
from ..services.session_service import SessionService
from ..services.message_service import MessageService
from utils.api_response import ApiResponse

router = APIRouter(prefix="/session", tags=["session"])
session_service = SessionService()
message_service = MessageService()

@router.post("/add", response_model=ApiResponse[CreateSessionResponse])
async def create_session(request: CreateSessionRequest):
    """创建新的聊天会话"""
    try:
        session_id = await session_service.create_session(
            user_id=request.user_id,
            title=request.title
        )
        return ApiResponse.success(data=CreateSessionResponse(session_id=session_id), msg="创建会话成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/delete", response_model=ApiResponse[DeleteSessionResponse])
async def delete_session(request: DeleteSessionRequest):
    """删除聊天会话"""
    try:
        success = await session_service.delete_session(request.session_id, request.user_id)
        return ApiResponse.success(data=DeleteSessionResponse(success=success), msg="删除会话成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/update", response_model=ApiResponse[CreateSessionResponse])
async def update_session(request: UpdateSessionRequest):
    """修改会话标题"""
    try:
        await session_service.update_session(
            session_id=request.session_id,
            user_id=request.user_id,
            title=request.title
        )
        return ApiResponse.success(data=CreateSessionResponse(session_id=request.session_id), msg="修改会话标题成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/detail", response_model=ApiResponse[SessionInfo])
async def get_session_detail(session_id: str):
    """获取指定会话的详细信息"""
    try:
        result = await session_service.get_session(session_id)
        return ApiResponse.success(data=SessionInfo(**result), msg="获取会话详情成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/list", response_model=ApiResponse[GetSessionsResponse])
async def get_sessions(user_id: str, skip: int = 0, limit: int = 20):
    """获取用户的会话列表"""
    try:
        result = await session_service.get_sessions(user_id, skip, limit)
        return ApiResponse.success(data=GetSessionsResponse(**result), msg="获取会话列表成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/messages", response_model=ApiResponse[GetMessagesResponse])
async def get_session_messages(session_id: str, skip: int = 0, limit: int = 20):
    """获取会话的消息列表"""
    try:
        result = await message_service.get_messages(
            session_id, 
            skip=skip, 
            limit=limit
        )
        return ApiResponse.success(data=GetMessagesResponse(**result), msg="获取会话消息列表成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e)) 