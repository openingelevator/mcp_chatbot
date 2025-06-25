from datetime import datetime
from pydantic import BaseModel
from .file_model import FileType
    

class FileUploadResponse(BaseModel):
    """文件上传响应模型"""
    id: int
    filename: str
    original_filename: str
    file_size: int
    file_type: FileType
    mime_type: str
    created_at: datetime
    url: str  # 文件访问URL
    

class FileDeleteResponse(BaseModel):
    """文件删除响应模型"""
    success: bool
    message: str


class FileDownloadResponse(BaseModel):
    """文件下载响应模型"""
    filename: str
    mime_type: str
    file_size: int
