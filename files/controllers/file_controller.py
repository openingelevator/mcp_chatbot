from fastapi import HTTPException, File as UploadFileType
from sqlmodel import Session
from fastapi.responses import FileResponse
import os
from loguru import logger
from files.models.file_api import FileUploadResponse, FileDeleteResponse
from files.services.file_service import FileService

ALLOWED_FILE_EXTENSIONS = {
    'image': ['jpg', 'jpeg', 'png'],
    'document': ['txt', 'pdf'],
    'other': ['mp4']
}

class FileController:
    """文件控制器"""
    
    def __init__(self, session: Session):
        self.session = session
        self.file_service = FileService(session)
    
    async def upload_file(
        self, 
        file: UploadFileType, 
        session_id: str, 
        user_id: str
    ) -> FileUploadResponse:
        """上传文件"""
        if not file:
            raise HTTPException(status_code=400, detail="没有提供文件")
        
        # 检查文件类型
        file_extension = file.filename.split('.')[-1].lower()
        mine_type = self.file_service._get_mime_type(file.filename)
        file_type = self.file_service._get_file_type(mine_type)
        if file_extension not in ALLOWED_FILE_EXTENSIONS[file_type]:
            raise HTTPException(status_code=400, detail="不支持的文件类型")
        
        # 上传文件
        db_file = await self.file_service.upload_file(
            file=file,
            session_id=session_id,
            user_id=user_id
        )
        
        # 构建响应
        return FileUploadResponse(
            id=db_file.id,
            filename=db_file.filename,
            original_filename=db_file.original_filename,
            file_size=db_file.file_size,
            file_type=db_file.file_type,
            mime_type=db_file.mime_type,
            created_at=db_file.created_at,
            url=self.file_service.get_file_url(db_file.filename)
        )
    
    
    
    def delete_file(
        self, 
        file_id: int, 
        user_id: str
    ) -> FileDeleteResponse:
        """删除文件"""
        # 获取文件信息
        file = self.file_service.get_file(file_id)
        if not file:
            raise HTTPException(status_code=404, detail="文件不存在")
        
        # 验证权限
        if file.user_id != user_id:
            raise HTTPException(status_code=403, detail="没有权限删除此文件")
        
        # 删除文件
        success = self.file_service.delete_file(file_id)
        
        return FileDeleteResponse(
            success=success,
            message="文件删除成功" if success else "文件删除失败"
        ) 
        
    def download_file(self, filename: str) -> FileResponse:
        """下载文件"""
        # 获取文件信息
        file = self.file_service.get_file_by_filename(filename)
        logger.info(f"下载文件: {file}")
        if not file:
            raise HTTPException(status_code=404, detail="文件不存在")
        
        # 检查文件是否存在
        if not os.path.exists(file.file_path):
            raise HTTPException(status_code=404, detail="文件不存在或已被删除")
        
        # 返回文件响应
        return FileResponse(
            path=file.file_path,
            filename=file.original_filename,
            media_type=file.mime_type
        ) 