import os
from typing import Any, Optional, Dict, List
from contextlib import AsyncExitStack
from fastapi import HTTPException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from loguru import logger
from utils.misc import get_work_dir

class MCPClient:
    def __init__(self, server_script_path: str):
        self.server_script_path = server_script_path
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.stdio = None
        self.write = None
        
    async def connect(self):
        """连接到 MCP 服务器"""
        # 验证服务器路径
        if not os.path.exists(self.server_script_path):
            raise HTTPException(
                status_code=400,
                detail=f"MCP 服务器路径不存在: {self.server_script_path}"
            )
        is_python = self.server_script_path.endswith(".py")
        is_js = self.server_script_path.endswith(".js")
        if not (is_python or is_js):
            raise ValueError("Server script must be a .py or .js file")

        command = "python" if is_python else "node"
        server_params = StdioServerParameters(
            command=command, 
            args=[self.server_script_path], 
            env=None
        )
        
        try:
            # 建立连接
            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            self.stdio, self.write = stdio_transport
            
            # 初始化会话
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(self.stdio, self.write)
            )
            await self.session.initialize()
            
            # 获取可用工具列表
            tools_response = await self.session.list_tools()
            self.available_tools = tools_response.tools
            logger.info(f"Connected to MCP server with tools: {[tool.name for tool in self.available_tools]}")
            
        except Exception as e:
            logger.exception(f"Failed to connect to MCP server: {str(e)}")
            raise
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """调用 MCP 工具"""
        if not self.session:
            raise RuntimeError("MCP client not connected")
            
        try:
            result = await self.session.call_tool(tool_name, arguments=arguments)
            
            # 检查结果内容是否为空
            if not result.content or len(result.content) == 0:
                logger.warning(f"工具 {tool_name} 返回了空内容")
                return "工具执行成功，但没有返回内容"
                
            return result.content[0].text
        except Exception as e:
            logger.exception(f"Tool call failed: {str(e)}")
            raise
    
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """获取工具的函数模式定义"""
        if not self.available_tools:
            return []
            
        return [
            {
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": {
                        "type": tool.inputSchema["type"],
                        "required": tool.inputSchema["required"],
                        "properties": tool.inputSchema["properties"],
                    },
                },
                "type": "function",
            }
            for tool in self.available_tools
        ]
    
    def list_tool_names(self) -> List[str]:
        """获取工具列表"""
        return [tool.name for tool in self.available_tools]
    
    async def cleanup(self):
        """清理资源"""
        await self.exit_stack.aclose() 
        
        
# mcp_server_path = str(get_work_dir() / "mcp_servers/molecular_property_prediction/main.py")
# # mcp_server_path = str(get_work_dir() / "mcp_servers/test_server/test_server.py")
# logger.info(f"MCP server path: {mcp_server_path}")
# mcp_client = MCPClient(mcp_server_path)

# async def load_mcp_client():
#     if not mcp_client.session:
#         await mcp_client.connect()
#     return mcp_client