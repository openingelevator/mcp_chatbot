from datetime import datetime, timezone
from fastapi import HTTPException
from loguru import logger
from bson import ObjectId

from ..models.chat_message import ChatSession
from utils.database import mongo_cli

class SessionService:
    def __init__(self):
        self.db = mongo_cli.get_database('mcp_chatbot')
    
    async def create_session(self, user_id: str, title: str = None) -> str:
        """创建新的聊天会话"""
        try:
            session = ChatSession(
                user_id=user_id,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                title=title or "新会话"
            )
            
            result = await self.db.chat_history_sessions.insert_one(session.to_dict())
            return str(result.inserted_id)
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    async def delete_session(self, session_id: str, user_id: str) -> bool:
        """删除聊天会话及其消息"""
        try:
            # 检查会话是否存在且属于该用户
            session = await self.db.chat_history_sessions.find_one({"_id": session_id})
            if not session:
                raise HTTPException(status_code=404, detail="会话不存在")
            if session["user_id"] != user_id:
                raise HTTPException(status_code=403, detail="无权限删除该会话")
            
            # 删除会话及其相关消息
            await self.db.chat_history_sessions.delete_one({"_id": session_id})
            await self.db.chat_history_messages.delete_many({"session_id": session_id})
            return True
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    async def update_session(self, session_id: str, user_id: str, title: str) -> bool:
        """更新会话标题"""
        try:
            # 检查会话是否存在且属于该用户
            session = await self.db.chat_history_sessions.find_one({"_id": ObjectId(session_id)})
            if not session:
                raise HTTPException(status_code=404, detail="会话不存在")
            if session["user_id"] != user_id:
                raise HTTPException(status_code=403, detail="无权限修改该会话")
            
            # 更新会话标题
            await self.db.chat_history_sessions.update_one(
                {"_id": ObjectId(session_id)},
                {
                    "$set": {
                        "title": title,
                        "updated_at": datetime.now(timezone.utc)
                    }
                }
            )
            return True
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_sessions(self, user_id: str, skip: int = 0, limit: int = 20):
        """获取用户的会话列表"""
        try:
            # 获取会话总数
            total = await self.db.chat_history_sessions.count_documents({"user_id": user_id})
            
            # 获取分页的会话列表
            cursor = self.db.chat_history_sessions.find(
                {"user_id": user_id}
            ).sort("updated_at", -1).skip(skip).limit(limit)
            
            sessions = []
            async for session in cursor:
                
                session_info = {
                    "session_id": str(session["_id"]),
                    "title": session["title"],
                    "created_at": session["created_at"],
                    "updated_at": session["updated_at"],
                }
                sessions.append(session_info)
            
            return {
                "total": total,
                "sessions": sessions
            }
        except Exception as e:
            logger.exception(e)
            raise HTTPException(status_code=500, detail=str(e))
    
    async def check_session_access(self, session_id: str, user_id: str) -> bool:
        """检查用户是否有权限访问会话"""
        session = await self.db.chat_history_sessions.find_one({"_id": ObjectId(session_id)})
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        if session["user_id"] != user_id:
            raise HTTPException(status_code=403, detail="无权限访问该会话")
        return True 

    async def get_session(self, session_id: str):
        """获取指定会话的详细信息"""
        try:
            # 获取会话信息
            session = await self.db.chat_history_sessions.find_one({"_id": ObjectId(session_id)})
            
            if not session:
                logger.error(f"未找到会话: {session_id}")
                raise HTTPException(status_code=404, detail="会话不存在")
            
            last_message = await self.db.chat_history_messages.find_one(
                {"session_id": session_id},
                sort=[("created_at", -1)]
            )
            
            return {
                "session_id": str(session["_id"]),
                "title": session["title"],
                "created_at": session["created_at"],
                "updated_at": session["updated_at"],
                "last_message": last_message["content"] if last_message else None,
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.exception(f"获取会话详情时发生错误: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e)) 