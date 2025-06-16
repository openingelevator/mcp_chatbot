from datetime import datetime, timezone
from fastapi import HTTPException
from loguru import logger
from bson import ObjectId
from typing import Any, List, Dict

from .session_service import SessionService
from utils.database import mongo_cli
from ..models.message_factory import MessageFactory

class MessageService:
    def __init__(self):
        self.db = mongo_cli.get_database('mcp_chatbot')
        self.session_service = SessionService()
    
    async def save_message(self, session_id: str, user_id: str, content: str, role: str, tool_call_id: str = None, tool_call_name: str = None, tool_calls: list[Any] = None):
        """保存消息"""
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
                tool_call_name=tool_call_name,
                tool_calls=tool_calls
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
    
    async def save_messages_batch(self, session_id: str, user_id: str, messages: List[Dict[str, Any]]):
        """批量保存消息"""
        try:
            # 检查会话访问权限
            await self.session_service.check_session_access(session_id, user_id)
            
            # 获取当前会话的最大消息序号
            last_message = await self.db.chat_history_messages.find_one(
                {"session_id": session_id},
                sort=[("sequence", -1)]
            )
            next_sequence = (last_message["sequence"] + 1) if last_message else 0
            
            # 准备批量插入的消息列表
            message_objects = []
            user_message_content = None
            
            for idx, msg in enumerate(messages):
                role = msg.get("role")
                content = msg.get("content", "")
                tool_call_id = msg.get("tool_call_id")
                tool_call_name = msg.get("tool_call_name")
                tool_calls = msg.get("tool_calls")
                
                # 记录用户消息内容用于更新会话标题
                if role == "user":
                    user_message_content = content
                
                # 使用消息工厂创建消息对象
                message = MessageFactory.create_message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    sequence=next_sequence + idx,
                    tool_call_id=tool_call_id,
                    tool_call_name=tool_call_name,
                    tool_calls=tool_calls
                )
                
                message_objects.append(message.to_dict())
            
            # 批量插入消息
            if message_objects:
                await self.db.chat_history_messages.insert_many(message_objects)
            
            # 如果有用户消息，更新会话信息
            if user_message_content:
                current_time = datetime.now(timezone.utc)
                await self.db.chat_history_sessions.update_one(
                    {"_id": ObjectId(session_id)},
                    {"$set": {
                        "title": user_message_content[:50] if len(user_message_content) > 50 else user_message_content,
                        "updated_at": current_time
                    }}
                )
                
            return len(message_objects)
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    def add_additional_fields(self, message: dict):
        """添加额外的字段"""
        msg_data = {
            "role": message["role"],
            "content": message["content"]
        }
        if message["role"] == "tool":
            msg_data["tool_call_id"] = message.get("tool_call_id", "")
            msg_data["tool_call_name"] = message.get("tool_call_name", "")
        elif message["role"] == "assistant" and "tool_calls" in message and message["tool_calls"]:
            msg_data["tool_calls"] = message["tool_calls"]
        return msg_data
    
    async def get_history_messages(self, session_id: str, limit: int = 10):
        """获取会话历史消息"""
        try:
            # 获取最近的消息，按序号排序
            cursor = self.db.chat_history_messages.find(
                {"session_id": session_id}
            ).sort("sequence", -1).limit(limit)
            
            messages = []
            async for msg in cursor:
                message_data = self.add_additional_fields(msg)                
                messages.append(message_data)
            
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
                msg_data = self.add_additional_fields(msg)
                msg_data["created_at"] = msg["created_at"]
                messages.append(msg_data)
            
            # 反转消息列表，使其按序号正序排列
            messages.reverse()
            
            return {
                "total": total,
                "messages": messages
            }
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e)) 