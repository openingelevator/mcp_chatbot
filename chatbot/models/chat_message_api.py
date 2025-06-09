from typing import Optional, List
from pydantic import BaseModel, Field
from datetime import datetime

class ChatRequest(BaseModel):
    """聊天请求模型"""
    session_id: str
    user_id: str
    message_content: str

class ChatResponse(BaseModel):
    """聊天响应模型"""
    response: str

class CreateSessionRequest(BaseModel):
    """创建会话请求模型"""
    user_id: str
    title: Optional[str] = None

class CreateSessionResponse(BaseModel):
    """创建会话响应模型"""
    session_id: str

class UpdateSessionRequest(BaseModel):
    """修改会话请求模型"""
    user_id: str
    title: str

class DeleteSessionResponse(BaseModel):
    """删除会话响应模型"""
    success: bool

class SessionInfo(BaseModel):
    """会话信息模型"""
    session_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    last_message: Optional[str] = None

class GetSessionsResponse(BaseModel):
    """获取会话列表响应模型"""
    total: int
    sessions: List[SessionInfo]

class MessageInfo(BaseModel):
    """消息信息模型"""
    role: str
    content: str
    created_at: datetime

class GetMessagesResponse(BaseModel):
    """获取消息列表响应模型"""
    total: int
    messages: List[MessageInfo]

