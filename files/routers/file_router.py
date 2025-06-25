from fastapi import APIRouter, UploadFile, Depends, File, Form
from sqlmodel import Session
from utils.database import get_session
from fastapi.responses import FileResponse
import logging

from files.controllers.file_controller import FileController
from files.models.file_api import FileUploadResponse, FileDeleteResponse
from utils.api_response import ApiResponse

# 创建日志记录器
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/files", tags=["files"])

@router.post("/upload", response_model=ApiResponse[FileUploadResponse])
async def upload_file(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    user_id: str = Form(...),
    session: Session = Depends(get_session)
):
    """上传文件"""
    controller = FileController(session)
    result = await controller.upload_file(file, session_id, user_id)
    return ApiResponse.success(data=result, msg="文件上传成功")


@router.delete("/{file_id}", response_model=ApiResponse[FileDeleteResponse])
def delete_file(
    file_id: int ,
    user_id: str,
    session: Session = Depends(get_session)
):
    """删除文件"""
    controller = FileController(session)
    result = controller.delete_file(file_id, user_id)
    return ApiResponse.success(data=result, msg="文件删除成功")

@router.get("/{filename}", response_class=FileResponse)
def download_file(
    filename: str,
    session: Session = Depends(get_session)
):
    """下载文件
    
    通过文件名直接下载文件
    """
    controller = FileController(session)
    return controller.download_file(filename)

# 静态文件服务路由在main.py中注册 