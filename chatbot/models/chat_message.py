from datetime import datetime
from typing import Optional, Any
from dataclasses import dataclass
from bson import ObjectId
from pydantic import BaseModel

@dataclass
class ChatSession:
    """聊天会话数据模型"""
    user_id: str 
    created_at: datetime 
    updated_at: datetime 
    title: str 
    _id: Optional[str] = None 

    @classmethod
    def from_dict(cls, data: dict) -> 'ChatSession':
        """从字典创建实例"""
        return cls(
            _id=str(data['_id']) if '_id' in data else None,
            user_id=data['user_id'],
            created_at=data['created_at'],
            updated_at=data['updated_at'],
            title=data['title']
        )

    def to_dict(self) -> dict:
        """转换为字典"""
        data = {
            'user_id': self.user_id,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'title': self.title
        }
        if self._id is not None:
            data['_id'] = self._id
        return data

class ChatMessage(BaseModel):
    """聊天消息模型"""
    session_id: str
    content: str
    created_at: datetime
    content_tag: Optional[str] = None
    step_index: Optional[int] = None
    step_text: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> 'ChatMessage':
        """从字典创建实例"""
        return cls(
            session_id=data['session_id'],
            role=data['role'],
            content=data['content'],
            created_at=data['created_at'],
            content_tag=data['content_tag'],
            step_index=data['step_index'],
            step_text=data['step_text']
        )

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at,
            "content_tag": self.content_tag,
            "step_index": self.step_index,
            "step_text": self.step_text
        }

class UserMessage(ChatMessage):
    """用户消息模型"""
    role: str = "user"
    attachments: Optional[list[Any]] = None

    def to_dict(self):
        data = super().to_dict()
        if self.attachments is not None:
            data["attachments"] = self.attachments
        return data

class AssistantMessage(ChatMessage):
    """助手消息模型"""
    role: str = "assistant"
    tool_calls: Optional[list[Any]] = None
    plan_data: Optional[dict] = None

    def to_dict(self):
        """重写to_dict方法以包含tool_calls字段"""
        data = super().to_dict()
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.plan_data is not None:
            data["plan_data"] = self.plan_data
        return data

class ToolMessage(ChatMessage):
    """工具消息模型"""
    role: str = "tool"
    tool_call_id: str
    tool_call_name: str

    def to_dict(self):
        """重写to_dict方法以包含工具相关字段"""
        data = super().to_dict()
        data["tool_call_id"] = self.tool_call_id
        data["tool_call_name"] = self.tool_call_name
        return data
    