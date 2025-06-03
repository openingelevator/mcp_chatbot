from fastapi import HTTPException, status
from sqlmodel import Session
from ..models.user import UserCreate, UserRead, UserUpdate
from ..services.user_service import UserService

class UserController:
    def __init__(self, session: Session):
        self.user_service = UserService(session)

    def register_user(self, user_data: UserCreate) -> UserRead:
        # 检查邮箱是否已存在
        if self.user_service.get_user_by_email(user_data.email):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )
        
        # 检查用户名是否已存在
        if self.user_service.get_user_by_username(user_data.username):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username already taken"
            )
        
        return self.user_service.create_user(user_data)

    def login_user(self, email: str, password: str) -> dict:
        user = self.user_service.authenticate_user(email, password)
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password"
            )
        
        return {"message": "Login successful", "user_id": user.id}

    def logout_user(self) -> dict:
        return {"message": "Logout successful"} 