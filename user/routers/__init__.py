from fastapi import APIRouter
from .user_router import router as user_router

# 创建主路由
router = APIRouter()

# 注册用户路由
router.include_router(user_router) 