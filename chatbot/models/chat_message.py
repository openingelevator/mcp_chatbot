from datetime import datetime
from typing import Optional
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
    role: str  # user 或 assistant
    content: str
    created_at: datetime
    sequence: int  # 消息序号，用于保证对话顺序

    @classmethod
    def from_dict(cls, data: dict) -> 'ChatMessage':
        """从字典创建实例"""
        return cls(
            session_id=data['session_id'],
            role=data['role'],
            content=data['content'],
            created_at=data['created_at'],
            sequence=data['sequence']
        )

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at,
            "sequence": self.sequence
        }
