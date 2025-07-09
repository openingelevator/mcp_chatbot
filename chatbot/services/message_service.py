from datetime import datetime, timezone
from fastapi import HTTPException
from loguru import logger
from bson import ObjectId
from typing import Any, List, Dict
import json

from .session_service import SessionService
from utils.database import mongo_cli
from ..models.message_factory import MessageFactory

class MessageService:
    def __init__(self):
        self.db = mongo_cli.get_database('mcp_chatbot')
        self.session_service = SessionService()
    
    async def save_messages_batch(self, session_id: str, user_id: str, messages: List[Dict[str, Any]]):
        """批量保存消息"""
        try:
            # 检查会话访问权限
            await self.session_service.check_session_access(session_id, user_id)
            
            # 获取当前会话的最大消息序号
            last_message = await self.db.chat_history_messages.find_one(
                {"session_id": session_id},
                sort=[("index", -1)]
            )
            next_index = (last_message["index"] + 1) if last_message else 0
            
            # 准备批量插入的消息列表
            message_objects = []
            user_message_content = None
            
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content", "")
                tool_call_id = msg.get("tool_call_id")
                tool_call_name = msg.get("tool_call_name")
                tool_calls = msg.get("tool_calls")
                attachments = msg.get("attachments")
                content_tag = msg.get("content_tag")
                step_index = msg.get("step_index")
                step_text = msg.get("step_text")
                plan_data = msg.get("plan_data")
                # 记录用户消息内容用于更新会话标题
                if role == "user":
                    user_message_content = content
                
                # 使用消息工厂创建消息对象
                message = MessageFactory.create_message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    tool_call_id=tool_call_id,
                    tool_call_name=tool_call_name,
                    tool_calls=tool_calls,
                    attachments=attachments,
                    content_tag=content_tag,
                    step_index=step_index,
                    step_text=step_text,
                    plan_data=plan_data
                )
                
                message_objects.append(message.to_dict())
            
            # 批量插入消息
            if message_objects:
                merged_messages = self.merge_conversation_turns(message_objects, next_index, session_id)
                await self.db.chat_history_messages.insert_many(merged_messages)
            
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

    def merge_conversation_turns(self, messages: List[Dict[str, Any]], index: int = 0, session_id: str = None) -> List[Dict[str, Any]]:
        """合并对话轮次 - 将每个用户查询及其相关回复合并为一个对话轮次"""
        if not messages:
            return []
        
        merged_turns = []
        current_assistant_turn = None
        turn_index = index
        
        for message in messages:
            role = message["role"]
            
            if role == "user":
                # 如果有未完成的 assistant turn，先添加到结果中
                if current_assistant_turn and current_assistant_turn["messages"]:
                    current_assistant_turn["index"] = turn_index
                    merged_turns.append(current_assistant_turn)
                    turn_index += 1
                
                # 创建新的 user turn
                user_turn = {
                    "session_id": session_id,
                    "messages": [message],
                    "sender": "user",
                    "index": turn_index
                }
                merged_turns.append(user_turn)
                turn_index += 1
                
                # 重置 assistant turn
                current_assistant_turn = {
                    "session_id": session_id,
                    "messages": [],
                    "sender": "assistant",
                    "index": -1  # 将在添加时设置正确的 index
                }
                
            elif role == "assistant" or role == "tool":
                # 如果没有当前的 assistant turn，创建一个新的
                if current_assistant_turn is None:
                    current_assistant_turn = {
                        "session_id": session_id,
                        "messages": [],
                        "sender": "assistant",
                        "index": -1
                    }
                
                current_assistant_turn["messages"].append(message)

        # 处理最后的 assistant turn
        if current_assistant_turn and current_assistant_turn["messages"]:
            current_assistant_turn["index"] = turn_index
            merged_turns.append(current_assistant_turn)
        
        return merged_turns
    
    def convert_to_indepedent_messages(self, turn_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将数据库中整合的消息轮次转换为独立的消息"""
        independent_messages = []
        for turn in turn_messages:
            independent_messages.extend(turn["messages"])
        return independent_messages

    async def get_history_messages(self, session_id: str, limit: int = 20):
        """获取会话历史消息"""
        try:
            # 获取最近的消息，按序号排序
            cursor = self.db.chat_history_messages.find(
                {"session_id": session_id}
            ).sort("index", -1).limit(limit)
            
            messages = []
            async for msg in cursor:
                messages.append(msg)
            
            # 反转消息列表，使其按序号正序排列
            messages.reverse()
            messages = self.convert_to_indepedent_messages(messages)
            return messages
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_messages(self, session_id: str, skip: int = 0, limit: int = 20):
        """获取会话消息列表，支持分页"""
        try:        
            total = await self.db.chat_history_messages.count_documents({
                "session_id": session_id,
            })
            # 获取分页的消息列表，按序号排序
            cursor = self.db.chat_history_messages.find(
                {"session_id": session_id}
            ).sort("index", -1).skip(skip).limit(limit)
            
            turn_messages = []
            async for msg in cursor:
                turn_messages.append(msg)
                
            formatted_turn_messages = []
            for turn in turn_messages:
                formatted_turn = {
                    "uuid": str(turn["_id"]),
                    "content": [],
                    "sender": turn["sender"],
                    "index": turn["index"],
                }
                
                for msg in turn["messages"]:
                    formatted_msg = {}
                    
                    if msg.get("content_tag") is not None:
                        formatted_msg["content_tag"] = msg["content_tag"]
                        
                    if msg.get("plan_data") is not None:
                        formatted_turn["plan_data"] = msg["plan_data"]
                    
                    if msg.get("step_index") is not None:
                        formatted_msg["step_index"] = msg["step_index"]
                    
                    if msg.get("step_text") is not None:
                        formatted_msg["step_text"] = msg["step_text"]
                    
                    if msg["role"] == "user":
                        formatted_turn["content"].append({
                            "type": "text",
                            "text": msg["content"],
                            "created_at": msg["created_at"],
                            "attachments": msg.get("attachments", [])
                        })
                    elif msg["role"] == "assistant":
                        if msg['content'] != "":
                            formatted_turn["content"].append({
                                "type": "text",
                                "text": msg["content"],
                                "created_at": msg["created_at"],
                                **formatted_msg
                            })
                        
                        if msg.get('tool_calls') is not None and len(msg.get('tool_calls')) > 0:
                            for tool_call in msg['tool_calls']:
                                formatted_turn["content"].append({
                                    "type": "tool_use",
                                    "name": tool_call['function']['name'],
                                    "input": tool_call['function']['arguments'],
                                    "id": tool_call['id'],
                                    "created_at": msg["created_at"],
                                    **formatted_msg
                                })
                    elif msg["role"] == "tool":
                        if msg['content'] != "":
                            formatted_turn["content"].append({
                                "type": "tool_result",
                                "content": msg["content"],
                                "name": msg["tool_call_name"],
                                "id": msg["tool_call_id"],
                                "created_at": msg["created_at"],
                                **formatted_msg
                            })
                        
                formatted_turn_messages.append(formatted_turn)
            
            # 反转消息列表，使其按序号正序排列
            formatted_turn_messages.reverse()
            
            return {
                "total": total,
                "messages": formatted_turn_messages
            }
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e)) 