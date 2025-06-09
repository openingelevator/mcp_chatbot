from typing import Optional, TypeVar, Generic
from pydantic import BaseModel

T = TypeVar('T')

class ApiResponse(BaseModel, Generic[T]):
    """统一API响应模型
    
    Attributes:
        code: 状态码，默认200
        msg: 响应消息，默认"success"
        data: 响应数据，可选
    """
    code: int = 200
    msg: str = "success"
    data: Optional[T] = None

    @classmethod
    def success(cls, data: T = None, msg: str = "success") -> "ApiResponse[T]":
        """创建成功响应"""
        return cls(code=200, msg=msg, data=data)
    
    @classmethod
    def error(cls, code: int = 500, msg: str = "error", data: T = None) -> "ApiResponse[T]":
        """创建错误响应"""
        return cls(code=code, msg=msg, data=data) 