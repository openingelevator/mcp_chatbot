from datetime import datetime, timedelta, timezone
from typing import Optional
from jose import JWTError, jwt
from fastapi import HTTPException, status, Depends
from fastapi.security import OAuth2PasswordBearer
from sqlmodel import Session
from user.models.database import get_session
from user.models.user import User
from config.settings import settings
from typing import Set

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=settings.jwt.token_url)

class TokenUtils:
    def __init__(self):
        self._blacklisted_tokens: Set[str] = set()
        self.secret_key = settings.jwt.secret_key
        self.algorithm = settings.jwt.algorithm
        self.token_expire_delta = settings.jwt.token_expire_delta

    def create_access_token(self, data: dict, expires_delta: Optional[timedelta] = None) -> str:
        """
        创建访问令牌
        :param data: 要编码的数据
        :param expires_delta: 过期时间增量
        :return: JWT令牌
        """
        to_encode = data.copy()
        expire = datetime.now(timezone.utc) + (expires_delta or self.token_expire_delta)
        to_encode.update({"exp": expire})
        return jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)

    def decode_token(self, token: str) -> Optional[dict]:
        """
        解码令牌
        :param token: JWT令牌
        :return: 解码后的数据或None（如果解码失败）
        """
        try:
            return jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
        except JWTError:
            return None

    def add_to_blacklist(self, token: str) -> bool:
        """
        将令牌加入黑名单
        :param token: JWT令牌
        :return: 是否成功添加
        """
        self._blacklisted_tokens.add(token)
        return True

    def is_blacklisted(self, token: str) -> bool:
        """
        检查令牌是否在黑名单中
        :param token: JWT令牌
        :return: 是否在黑名单中
        """
        return token in self._blacklisted_tokens

    def clear_blacklist(self) -> None:
        """
        清空黑名单
        """
        self._blacklisted_tokens.clear()

# 创建全局实例
token_utils = TokenUtils()

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    session: Session = Depends(get_session)
) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    # 检查token是否在黑名单中
    if token_utils.is_blacklisted(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 解码token
    payload = token_utils.decode_token(token)
    if payload is None:
        raise credentials_exception

    user_id: str = payload.get("sub")
    if user_id is None:
        raise credentials_exception
        
    user = session.get(User, int(user_id))
    if user is None:
        raise credentials_exception
    return user 