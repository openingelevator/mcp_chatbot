from fastapi import APIRouter

from .render_router import router as render_router
from .chat_router import router as chat_router
from .session_router import router as session_router

# 创建主路由
router = APIRouter()

# 注册聊天路由
router.include_router(chat_router) 
router.include_router(session_router)
router.include_router(render_router)
