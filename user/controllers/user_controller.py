from fastapi import HTTPException, status
from sqlmodel import Session
from ..models.user import User
from ..models.user_api import UserCreate, UserLogin, UserUpdate, PasswordUpdate, UserResponse, TokenResponse, MessageResponse
from ..services.user_service import UserService
from utils.logger import get_logger

class UserController:
    def __init__(self, session: Session):
        self.user_service = UserService(session)
        self.logger = get_logger("user_controller")

    def register_user(self, user_data: UserCreate) -> UserResponse:
        self.logger.info(f"开始处理用户注册请求: {user_data.email}")
        
        # 检查邮箱是否已存在
        if self.user_service.get_user_by_email(user_data.email):
            self.logger.warning(f"注册失败：邮箱已存在 {user_data.email}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )
        
        # 检查用户名是否已存在
        if self.user_service.get_user_by_username(user_data.username):
            self.logger.warning(f"注册失败：用户名已存在 {user_data.username}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username already taken"
            )
        
        user = self.user_service.create_user(user_data)
        self.logger.info(f"用户注册成功: {user_data.email}")
        return user

    def login_user(self, login_data: UserLogin) -> TokenResponse:
        self.logger.info(f"开始处理用户登录请求: {login_data.email}")
        
        user = self.user_service.authenticate_user(login_data.email, login_data.password)
        
        if not user:
            self.logger.warning(f"登录失败：邮箱或密码错误 {login_data.email}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password"
            )
        
        token_response = self.user_service.create_user_token(user)
        self.logger.info(f"用户登录成功: {login_data.email}")
        return token_response

    def logout_user(self, token: str) -> MessageResponse:
        self.logger.info("开始处理用户登出请求")
        if self.user_service.logout_user(token):
            self.logger.info("用户登出成功")
            return MessageResponse(message="Logout successful")
        self.logger.warning("用户登出失败")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Logout failed"
        )

    def get_user_info(self, user_id: int) -> UserResponse:
        self.logger.info(f"获取用户信息: user_id={user_id}")
        user = self.user_service.get_user_by_id(user_id)
        if not user:
            self.logger.warning(f"用户不存在: user_id={user_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        self.logger.info(f"成功获取用户信息: user_id={user_id}")
        return UserResponse.model_validate(user)

    def update_user(self, user_id: int, user_data: UserUpdate) -> UserResponse:
        self.logger.info(f"更新用户信息: user_id={user_id}")
        user = self.user_service.update_user(user_id, user_data)
        if not user:
            self.logger.warning(f"更新失败，用户不存在: user_id={user_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        self.logger.info(f"用户信息更新成功: user_id={user_id}")
        return UserResponse.model_validate(user)

    def update_password(self, user_id: int, password_data: PasswordUpdate) -> MessageResponse:
        self.logger.info(f"更新用户密码: user_id={user_id}")
        user = self.user_service.update_password(user_id, password_data)
        if not user:
            self.logger.warning(f"密码更新失败: user_id={user_id}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid old password or user not found"
            )
        self.logger.info(f"密码更新成功: user_id={user_id}")
        return MessageResponse(message="Password updated successfully")