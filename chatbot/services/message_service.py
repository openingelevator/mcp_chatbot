from datetime import datetime, timezone
from fastapi import HTTPException
from loguru import logger
from bson import ObjectId

from ..models.chat_message import ChatMessage
from .session_service import SessionService
from utils.database import mongo_cli

class MessageService:
    def __init__(self):
        self.db = mongo_cli.get_database('mcp_chatbot')
        self.session_service = SessionService()
    
    async def save_messages(self, session_id: str, user_id: str, user_content: str, assistant_content: str):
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
            
            current_time = datetime.now(timezone.utc)
            
            # 保存用户消息
            user_message = ChatMessage(
                session_id=session_id,
                role="user",
                content=user_content,
                created_at=current_time,
                sequence=next_sequence
            )
            await self.db.chat_history_messages.insert_one(user_message.to_dict())
            
            # 保存助手回复
            assistant_message = ChatMessage(
                session_id=session_id,
                role="assistant",
                content=assistant_content,
                created_at=current_time,
                sequence=next_sequence + 1
            )
            await self.db.chat_history_messages.insert_one(assistant_message.to_dict())
            
            # 更新会话的更新时间以及标题
            await self.db.chat_history_sessions.update_one(
                {"_id": ObjectId(session_id)},
                {"$set": {
                    "title": user_content[:50] if len(user_content) > 50 else user_content,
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