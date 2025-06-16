from fastapi import APIRouter, HTTPException
from typing import Dict, Any
from loguru import logger
from utils.api_response import ApiResponse
from chatbot.mcp.mcp_client import load_mcp_client

router = APIRouter(prefix="/mcp", tags=["mcp"])

@router.get("/tools", response_model=ApiResponse[Dict[str, Any]])
async def get_mcp_tools():
    """获取 MCP 服务器提供的工具列表和详细信息"""
    try:
        # 加载 MCP 客户端
        mcp_client = await load_mcp_client()
        
        # 获取工具列表
        tool_names = mcp_client.list_tool_names()
        
        return ApiResponse.success(
            data={
                "tools_count": len(tool_names),
                "tools": tool_names
            },
            msg="成功获取 MCP 工具列表"
        )
    except Exception as e:
        logger.exception(f"获取 MCP 工具列表时发生错误: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"获取 MCP 工具列表时发生错误: {str(e)}"
        )

@router.get("/tools/{tool_name}", response_model=ApiResponse[Dict[str, Any]])
async def get_mcp_tool_detail(tool_name: str):
    """获取特定 MCP 工具的详细信息"""
    try:
        # 加载 MCP 客户端
        mcp_client = await load_mcp_client()
        
        # 获取工具列表
        tool_schemas = mcp_client.get_tool_schemas()
        
        # 查找指定名称的工具
        tool_info = None
        for tool in tool_schemas:
            function_info = tool["function"]
            if function_info["name"] == tool_name:
                tool_info = {
                    "name": function_info["name"],
                    "description": function_info["description"],
                    "parameters": function_info["parameters"]
                }
                break
        
        if not tool_info:
            raise HTTPException(
                status_code=404,
                detail=f"未找到名为 '{tool_name}' 的 MCP 工具"
            )
        
        return ApiResponse.success(
            data=tool_info,
            msg=f"成功获取 MCP 工具 '{tool_name}' 的详细信息"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"获取 MCP 工具详情时发生错误: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"获取 MCP 工具详情时发生错误: {str(e)}"
        )
