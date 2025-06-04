from fastapi import APIRouter, Depends, status
from sqlmodel import Session
from ..models.database import get_session
from ..models.user import User
from ..models.user_api import UserCreate, UserLogin, UserUpdate, PasswordUpdate, UserResponse, TokenResponse, MessageResponse
from ..controllers.user_controller import UserController
from utils.auth import oauth2_scheme
from utils.permissions import permission

router = APIRouter(
    prefix="/user",
    tags=["user"]
)

@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register_user(
    user_data: UserCreate,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    return controller.register_user(user_data)

@router.post("/login", response_model=TokenResponse)
def login(
    login_data: UserLogin,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    return controller.login_user(login_data)

@router.post("/logout", response_model=MessageResponse)
def logout(
    token: str = Depends(oauth2_scheme),
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_authenticated)
):
    controller = UserController(session)
    return controller.logout_user(token)

@router.get("/{user_id}", response_model=UserResponse)
def get_user_info(
    user_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    return controller.get_user_info(user_id)

@router.put("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: int,
    user_data: UserUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    return controller.update_user(user_id, user_data)

@router.put("/{user_id}/password", response_model=MessageResponse)
def update_password(
    user_id: int,
    password_data: PasswordUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(permission.check_is_self)
):
    controller = UserController(session)
    return controller.update_password(user_id, password_data) 