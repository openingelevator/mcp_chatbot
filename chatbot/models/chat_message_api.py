from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime

# 基础请求模型
class BaseRequest(BaseModel):
    """基础请求模型"""
    user_id: str
    session_id: str

class ChatRequest(BaseRequest):
    """聊天请求模型"""
    message_content: str
    attachments: Optional[list[Any]] = None

# 请求模型
class CreateSessionRequest(BaseModel):
    """创建会话请求模型"""
    user_id: str
    title: Optional[str] = None

class UpdateSessionRequest(BaseRequest):
    """修改会话请求模型"""
    title: str


class DeleteSessionRequest(BaseRequest):
    """删除会话请求模型"""
    pass

# 响应模型
class ChatResponse(BaseModel):
    """聊天响应模型"""
    response: str
    
class SessionInfo(BaseModel):
    """会话信息模型"""
    session_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    last_message: Optional[Dict[str, Any]] = None

class GetSessionsResponse(BaseModel):
    """获取会话列表响应模型"""
    total: int
    sessions: List[SessionInfo]

class CreateSessionResponse(BaseModel):
    """创建会话响应模型"""
    session_id: str

class DeleteSessionResponse(BaseModel):
    """删除会话响应模型"""
    success: bool

class GetMessagesResponse(BaseModel):
    """获取消息列表响应模型"""
    total: int
    messages: List[Dict[str, Any]]
    
class MCPChatResponse(BaseModel):
    """MCP聊天响应模型"""
    iterations: int
    messages: List[Dict[str, Any]]
    