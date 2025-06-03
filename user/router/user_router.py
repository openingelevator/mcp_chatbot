from fastapi import APIRouter, Depends, status
from sqlmodel import Session
from ..models.database import get_session
from ..models.user import UserCreate, UserRead
from ..controllers.user_controller import UserController

router = APIRouter(
    prefix="/user",
    tags=["user"]
)

@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register_user(
    user_data: UserCreate,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    return controller.register_user(user_data)

@router.post("/login")
def login(
    email: str,
    password: str,
    session: Session = Depends(get_session)
):
    controller = UserController(session)
    return controller.login_user(email, password)

@router.post("/logout")
def logout():
    controller = UserController(None)  # 登出不需要数据库会话
    return controller.logout_user() 