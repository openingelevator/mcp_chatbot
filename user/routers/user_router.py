from fastapi import APIRouter, Depends, status
from sqlmodel import Session
from utils.database import get_session
from utils.api_response import ApiResponse
from ..models.user import User
from ..models.user_api import UserCreate, UserLogin, UserUpdate, PasswordUpdate, UserResponse, TokenResponse, MessageResponse
from ..controllers.user_controller import UserController
from utils.auth import oauth2_scheme
from utils.permissions import permission

router = APIRouter(
    prefix="/user",
    tags=["user"]
)

@router.post("/register", response_model=ApiResponse[UserResponse], status_code=status.HTTP_201_CREATED)
def register_user(
    user_data: UserCreate,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    result = controller.register_user(user_data)
    return ApiResponse.success(data=result, msg="用户注册成功")

@router.post("/login", response_model=ApiResponse[TokenResponse])
def login(
    login_data: UserLogin,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    result = controller.login_user(login_data)
    return ApiResponse.success(data=result, msg="登录成功")

@router.post("/logout", response_model=ApiResponse[MessageResponse])
def logout(
    token: str = Depends(oauth2_scheme),
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_authenticated)
):
    controller = UserController(session)
    result = controller.logout_user(token)
    return ApiResponse.success(data=result, msg="退出登录成功")

@router.get("/{user_id}", response_model=ApiResponse[UserResponse])
def get_user_info(
    user_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    result = controller.get_user_info(user_id)
    return ApiResponse.success(data=result)

@router.put("/{user_id}", response_model=ApiResponse[UserResponse])
def update_user(
    user_id: int,
    user_data: UserUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    result = controller.update_user(user_id, user_data)
    return ApiResponse.success(data=result, msg="用户信息更新成功")

@router.put("/{user_id}/password", response_model=ApiResponse[MessageResponse])
def update_password(
    user_id: int,
    password_data: PasswordUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    result = controller.update_password(user_id, password_data)
    return ApiResponse.success(data=result, msg="密码修改成功") 