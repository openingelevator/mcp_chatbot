from datetime import datetime, timezone
from typing import Optional
from sqlmodel import Session, select
from passlib.context import CryptContext
from ..models.user import User
from ..models.user_api import UserCreate, UserUpdate, PasswordUpdate, TokenResponse
from config.settings import settings
from utils.auth import token_utils
from utils.logger import get_logger

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
JWT_TOKEN_TYPE = settings.jwt.token_type

class UserService:
    def __init__(self, session: Session):
        self.session = session
        self.logger = get_logger("user_service")

    def get_user_by_email(self, email: str) -> Optional[User]:
        self.logger.debug(f"查询邮箱: {email}")
        statement = select(User).where(User.email == email)
        return self.session.exec(statement).first()

    def get_user_by_username(self, username: str) -> Optional[User]:
        self.logger.debug(f"查询用户名: {username}")
        statement = select(User).where(User.username == username)
        return self.session.exec(statement).first()

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        self.logger.debug(f"查询用户ID: {user_id}")
        return self.session.get(User, user_id)

    def create_user(self, user_data: UserCreate) -> User:
        self.logger.info(f"创建新用户: {user_data.email}")
        hashed_password = pwd_context.hash(user_data.password)
        db_user = User(
            email=user_data.email,
            username=user_data.username,
            hashed_password=hashed_password,
            is_active=True,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc)
        )
        try:
            self.session.add(db_user)
            self.session.commit()
            self.session.refresh(db_user)
            self.logger.info(f"用户创建成功: {user_data.email}")
            return db_user
        except Exception as e:
            self.logger.error(f"用户创建失败: {user_data.email}, 错误: {str(e)}")
            raise

    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        return pwd_context.verify(plain_password, hashed_password)

    def authenticate_user(self, email: str, password: str) -> Optional[User]:
        self.logger.debug(f"尝试认证用户: {email}")
        user = self.get_user_by_email(email)
        if not user:
            self.logger.debug(f"用户不存在: {email}")
            return None
        if not self.verify_password(password, user.hashed_password):
            self.logger.debug(f"密码验证失败: {email}")
            return None
        self.logger.debug(f"用户认证成功: {email}")
        return user

    def create_user_token(self, user: User) -> TokenResponse:
        self.logger.debug(f"为用户创建token: user_id={user.id}")
        access_token = token_utils.create_access_token(data={"sub": str(user.id)})
        return TokenResponse(
            access_token=access_token,
            token_type=JWT_TOKEN_TYPE,
            user_id=user.id
        )

    def logout_user(self, token: str) -> bool:
        """
        将token加入黑名单
        """
        self.logger.debug("添加token到黑名单")
        return token_utils.add_to_blacklist(token)

    def update_user(self, user_id: int, user_data: UserUpdate) -> Optional[User]:
        self.logger.info(f"更新用户信息: user_id={user_id}")
        user = self.get_user_by_id(user_id)
        if not user:
            self.logger.warning(f"用户不存在: user_id={user_id}")
            return None

        try:
            update_data = user_data.model_dump(exclude_unset=True)
            for key, value in update_data.items():
                setattr(user, key, value)
            
            user.updated_at = datetime.now(timezone.utc)
            self.session.add(user)
            self.session.commit()
            self.session.refresh(user)
            self.logger.info(f"用户信息更新成功: user_id={user_id}")
            return user
        except Exception as e:
            self.logger.error(f"用户信息更新失败: user_id={user_id}, 错误: {str(e)}")
            raise

    def update_password(self, user_id: int, password_data: PasswordUpdate) -> Optional[User]:
        self.logger.info(f"更新用户密码: user_id={user_id}")
        user = self.get_user_by_id(user_id)
        if not user:
            self.logger.warning(f"用户不存在: user_id={user_id}")
            return None

        if not self.verify_password(password_data.old_password, user.hashed_password):
            self.logger.warning(f"旧密码验证失败: user_id={user_id}")
            return None

        try:
            user.hashed_password = pwd_context.hash(password_data.new_password)
            user.updated_at = datetime.now(timezone.utc)
            self.session.add(user)
            self.session.commit()
            self.session.refresh(user)
            self.logger.info(f"密码更新成功: user_id={user_id}")
            return user
        except Exception as e:
            self.logger.error(f"密码更新失败: user_id={user_id}, 错误: {str(e)}")
            raise 