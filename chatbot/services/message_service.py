from datetime import datetime, timezone
from fastapi import HTTPException
from loguru import logger
from bson import ObjectId

from .session_service import SessionService
from utils.database import mongo_cli
from ..models.message_factory import MessageFactory

class MessageService:
    def __init__(self):
        self.db = mongo_cli.get_database('mcp_chatbot')
        self.session_service = SessionService()
    
    async def save_messages(self, session_id: str, user_id: str, content: str, role: str, tool_call_id: str = None, tool_call_name: str = None):
        """保存用户消息和助手回复"""
        try:
            # 检查会话访问权限
            await self.session_service.check_session_access(session_id, user_id)
            
            # 获取当前会话的最大消息序号
            last_message = await self.db.chat_history_messages.find_one(
                {"session_id": session_id},
                sort=[("sequence", -1)]
            )
            next_sequence = (last_message["sequence"] + 1) if last_message else 0
            
            # 使用消息工厂创建消息对象
            message = MessageFactory.create_message(
                session_id=session_id,
                role=role,
                content=content,
                sequence=next_sequence,
                tool_call_id=tool_call_id,
                tool_call_name=tool_call_name
            )
            
            # 保存消息到数据库
            await self.db.chat_history_messages.insert_one(message.to_dict())
            
            # 如果是用户消息，更新会话信息
            if role == "user":
                current_time = datetime.now(timezone.utc)
                await self.db.chat_history_sessions.update_one(
                    {"_id": ObjectId(session_id)},
                    {"$set": {
                        "title": content[:50] if len(content) > 50 else content,
                        "updated_at": current_time
                    }}
                )
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_history_messages(self, session_id: str, limit: int = 10):
        """获取会话历史消息"""
        try:
            # 获取最近的消息，按序号排序
            cursor = self.db.chat_history_messages.find(
                {"session_id": session_id}
            ).sort("sequence", -1).limit(limit)
            
            messages = []
            async for msg in cursor:
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
            
            # 反转消息列表，使其按序号正序排列
            messages.reverse()
            return messages
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_messages(self, session_id: str, skip: int = 0, limit: int = 20):
        """获取会话消息列表，支持分页"""
        try:
            # 获取消息总数
            total = await self.db.chat_history_messages.count_documents({"session_id": session_id})
            
            # 获取分页的消息列表，按序号排序
            cursor = self.db.chat_history_messages.find(
                {"session_id": session_id}
            ).sort("sequence", -1).skip(skip).limit(limit)
            
            messages = []
            async for msg in cursor:
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                    "created_at": msg["created_at"]
                })
            
            # 反转消息列表，使其按序号正序排列
            messages.reverse()
            
            return {
                "total": total,
                "messages": messages
            }
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e)) 