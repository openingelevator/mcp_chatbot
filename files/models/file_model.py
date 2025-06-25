from datetime import datetime, timezone
from typing import Optional, List
from enum import Enum
from sqlmodel import SQLModel, Field, Relationship
from pydantic import field_validator
import os
from pathlib import Path

class FileType(str, Enum):
    """文件类型枚举"""
    IMAGE = "image"  # 图片类型
    DOCUMENT = "document"  # 文档类型
    OTHER = "other"  # 其他类型

class FileBase(SQLModel):
    """文件基础模型"""
    filename: str = Field(index=True)  # 文件名
    original_filename: str  # 原始文件名
    file_path: str  # 文件存储路径
    file_size: int  # 文件大小(字节)
    file_type: FileType  # 文件类型
    mime_type: str  # MIME类型
    session_id: str = Field(index=True)  # 关联的会话ID
    user_id: int = Field(index=True)  # 上传文件的用户ID
    

class File(FileBase, table=True):
    """文件数据模型"""
    id: Optional[int] = Field(default=None, primary_key=True, sa_column_kwargs={"autoincrement": True})
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    @property
    def full_path(self) -> Path:
        """获取文件的完整路径"""
        return Path(self.file_path)
    
    @property
    def exists(self) -> bool:
        """检查文件是否存在"""
        return os.path.exists(self.file_path)
    
    @property
    def extension(self) -> str:
        """获取文件扩展名"""
        return os.path.splitext(self.filename)[1].lower()
    
    @property
    def is_image(self) -> bool:
        """判断是否为图片"""
        return self.file_type == FileType.IMAGE
    
    @property
    def is_document(self) -> bool:
        """判断是否为文档"""
        return self.file_type == FileType.DOCUMENT

