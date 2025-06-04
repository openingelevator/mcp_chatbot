from fastapi import Depends, HTTPException, status
from sqlmodel import Session
from .auth import get_current_user
from user.models.user import User
from user.models.database import get_session

class PermissionChecker:
    def __init__(self, session: Session = Depends(get_session)):
        self.session = session

    async def check_is_authenticated(
        self,
        current_user: User = Depends(get_current_user)
    ) -> User:
        """
        验证用户是否已登录
        """
        return current_user

    async def check_is_self(
        self,
        user_id: int,
        current_user: User = Depends(get_current_user)
    ) -> User:
        """
        验证是否是用户本人的操作
        """
        if current_user.id != user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to perform this action"
            )
        return current_user

# 创建权限检查器实例
permission = PermissionChecker() 