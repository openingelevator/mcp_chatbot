import os
import shutil
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import UploadFile, HTTPException
from sqlmodel import Session, select
import uuid
import mimetypes
from pathlib import Path

from files.models.file_model import File, FileType
from config.settings import settings


class FileService:
    """文件处理服务"""
    
    def __init__(self, session: Session):
        self.session = session
        env_mode = os.getenv('ENV_MODE', 'dev')
        if env_mode == 'dev':
            self.upload_base_dir = settings.file.upload_base_dir['dev']
            self.file_host = settings.file.file_host['dev']
        else:
            self.upload_base_dir = settings.file.upload_base_dir['prod']
            self.file_host = settings.file.file_host['prod']
        self._ensure_upload_dir()
    
    def _ensure_upload_dir(self):
        """确保上传目录存在"""
        os.makedirs(self.upload_base_dir, exist_ok=True)
    
    def _get_file_path(self, filename: str, session_id: str, user_id: int) -> str:
        """获取文件存储路径"""
        # 创建用户目录
        user_dir = os.path.join(self.upload_base_dir, 'user_' + str(user_id))
        os.makedirs(user_dir, exist_ok=True)
        # 创建会话目录
        session_dir = os.path.join(user_dir, 'session_' + session_id)
        os.makedirs(session_dir, exist_ok=True)
        # 返回文件路径
        return os.path.join(session_dir, filename)
        
    
    def _get_unique_filename(self, original_filename: str) -> str:
        """生成唯一的文件名"""
        ext = os.path.splitext(original_filename)[1]
        return f"{uuid.uuid4().hex}{ext}"
    
    def _get_mime_type(self, filename: str) -> str:
        """获取文件的MIME类型"""
        mime_type, _ = mimetypes.guess_type(filename)
        return mime_type or "application/octet-stream"
    
    def _get_file_type(self, mime_type: str) -> FileType:
        """根据MIME类型判断文件类型"""
        if mime_type.startswith('image/'):
            return FileType.IMAGE
        elif mime_type.startswith(('application/', 'text/')):
            return FileType.DOCUMENT
        return FileType.OTHER
    
    async def upload_file(self, file: UploadFile, session_id: str, user_id: int) -> File:
        """上传文件"""
        if not file.filename:
            raise HTTPException(status_code=400, detail="文件名不能为空")
        
        # 生成唯一文件名
        unique_filename = self._get_unique_filename(file.filename)
        file_path = self._get_file_path(unique_filename, session_id, user_id)
        
        # 保存文件
        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"文件保存失败: {str(e)}")
        finally:
            file.file.close()
        
        # 获取文件信息
        file_size = os.path.getsize(file_path)
        mime_type = self._get_mime_type(file.filename)
        file_type = self._get_file_type(mime_type)
        
        # 创建文件记录
        db_file = File(
            filename=unique_filename,
            original_filename=file.filename,
            file_path=file_path,
            file_size=file_size,
            mime_type=mime_type,
            file_type=file_type,  # 明确设置文件类型
            session_id=session_id,
            user_id=user_id
        )
        
        # 保存到数据库
        self.session.add(db_file)
        self.session.commit()
        self.session.refresh(db_file)
        
        return db_file
    
    def save_file(self, file: File) -> File:
        """保存文件"""
        self.session.add(file)
        self.session.commit()
        self.session.refresh(file)
        return file
    
    def get_file(self, file_id: int) -> Optional[File]:
        """获取文件信息"""
        file = self.session.get(File, file_id)
        if not file:
            return None
        return file
    
    def get_file_by_filename(self, filename: str) -> Optional[File]:
        """通过文件名获取文件信息"""
        statement = select(File).where(File.filename == filename)
        results = self.session.exec(statement)
        file = results.first()
        return file
    
    def delete_file(self, file_id: int) -> bool:
        """删除文件"""
        file = self.session.get(File, file_id)
        if not file:
            return False
        
        # 删除物理文件
        if os.path.exists(file.file_path):
            try:
                os.remove(file.file_path)
            except Exception:
                pass  # 即使删除失败也继续删除数据库记录
        
        # 删除数据库记录
        self.session.delete(file)
        self.session.commit()
        
        return True
    
    def get_file_url(self, filename: str) -> str:
        """获取文件的访问URL"""
        return f"{self.file_host}/files/{filename}" 