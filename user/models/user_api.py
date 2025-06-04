from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr, Field

# 基础用户模型
class UserBase(BaseModel):
    email: EmailStr
    username: str

# 请求模型
class UserCreate(UserBase):
    password: str = Field(..., min_length=6, description="用户密码，至少6个字符")

class UserLogin(BaseModel):
    email: EmailStr = Field(..., description="用户邮箱")
    password: str = Field(..., description="用户密码")

class UserUpdate(BaseModel):
    email: Optional[EmailStr] = Field(None, description="用户邮箱")
    username: Optional[str] = Field(None, min_length=3, description="用户名，至少3个字符")

class PasswordUpdate(BaseModel):
    old_password: str = Field(..., description="当前密码")
    new_password: str = Field(..., min_length=6, description="新密码，至少6个字符")

# 响应模型
class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int

class MessageResponse(BaseModel):
    message: str
    status: str = "success" 