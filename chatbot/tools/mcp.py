from contextlib import AsyncExitStack
import json
from pathlib import Path
from typing import Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.types import ListToolsResult, TextContent

from loguru import logger
from chatbot.tools.base import BaseTool, ToolResult
from chatbot.tools.tool_collection import ToolCollection
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).parent.parent.parent

class MCPClientTool(BaseTool):
    """MCP工具，可以从客户端调用MCP服务器上的工具。"""

    session: Optional[ClientSession] = None
    server_id: str = ""  # 添加服务器标识符
    original_name: str = ""

    async def execute(self, **kwargs) -> ToolResult:
        """通过向MCP服务器发起远程调用来执行工具。"""
        if not self.session:
            return ToolResult(error="未连接到MCP服务器")

        try:
            logger.info(f"执行工具: {self.original_name}")
            result = await self.session.call_tool(self.original_name, kwargs)
            content_str = ", ".join(
                item.text for item in result.content if isinstance(item, TextContent)
            )
            return ToolResult(output=content_str or "没有返回输出。")
        except Exception as e:
            return ToolResult(error=f"执行工具时出错: {str(e)}")


class MCPClients(ToolCollection):
    """
    工具集合，连接到多个MCP服务器并通过模型上下文协议管理可用工具。
    """
    def __init__(self):
        super().__init__()  # 使用空工具列表初始化
        self.name = "mcp"  # 保持名称向后兼容
        self.sessions: Dict[str, ClientSession] = {}
        self.exit_stacks: Dict[str, AsyncExitStack] = {}
        self.description: str = "用于服务器交互的MCP客户端工具"

    async def connect_sse(self, server_url: str, server_id: str = "") -> None:
        """使用SSE传输连接到MCP服务器。"""
        if not server_url:
            raise ValueError("需要服务器URL。")

        server_id = server_id or server_url

        # 在新连接前始终确保干净断开
        if server_id in self.sessions:
            await self.disconnect(server_id)

        exit_stack = AsyncExitStack()
        self.exit_stacks[server_id] = exit_stack

        streams_context = sse_client(url=server_url)
        streams = await exit_stack.enter_async_context(streams_context)
        session = await exit_stack.enter_async_context(ClientSession(*streams))
        self.sessions[server_id] = session

        await self._initialize_and_list_tools(server_id)

    async def connect_stdio(
        self, command: str, args: List[str], server_id: str = ""
    ) -> None:
        """使用stdio传输连接到MCP服务器。"""
        if not command:
            raise ValueError("需要服务器命令。")

        server_id = server_id or command

        # 在新连接前始终确保干净断开
        if server_id in self.sessions:
            await self.disconnect(server_id)

        exit_stack = AsyncExitStack()
        self.exit_stacks[server_id] = exit_stack

        server_params = StdioServerParameters(command=command, args=args)
        stdio_transport = await exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        read, write = stdio_transport
        session = await exit_stack.enter_async_context(ClientSession(read, write))
        self.sessions[server_id] = session

        await self._initialize_and_list_tools(server_id)

    async def _initialize_and_list_tools(self, server_id: str) -> None:
        """初始化会话并填充工具映射。"""
        session = self.sessions.get(server_id)
        if not session:
            raise RuntimeError(f"服务器{server_id}的会话未初始化")

        await session.initialize()
        response = await session.list_tools()

        # 为每个服务器工具创建适当的工具对象
        for tool in response.tools:
            original_name = tool.name
            # tool_name = f"mcp_{server_id}_{original_name}"
            tool_name = original_name
            tool_name = self._sanitize_tool_name(tool_name)

            server_tool = MCPClientTool(
                name=tool_name,
                description=tool.description,
                parameters=tool.inputSchema,
                session=session,
                server_id=server_id,
                original_name=original_name,
            )
            self.tool_map[tool_name] = server_tool

        # 更新工具元组
        self.tools = tuple(self.tool_map.values())
        logger.info(
            f"已连接到服务器 {server_id}，工具列表: {[tool.name for tool in response.tools]}"
        )

    def _sanitize_tool_name(self, name: str) -> str:
        """清理工具名称以匹配MCPClientTool要求。"""
        import re

        # 用下划线替换无效字符
        sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", name)

        # 移除连续的下划线
        sanitized = re.sub(r"_+", "_", sanitized)

        # 移除开头/结尾的下划线
        sanitized = sanitized.strip("_")

        # 如果需要，截断到64个字符
        if len(sanitized) > 64:
            sanitized = sanitized[:64]

        return sanitized

    async def list_tools(self) -> ListToolsResult:
        """列出所有可用工具。"""
        tools_result = ListToolsResult(tools=[])
        for session in self.sessions.values():
            response = await session.list_tools()
            tools_result.tools += response.tools
        return tools_result

    async def disconnect(self, server_id: str = "") -> None:
        """断开与特定MCP服务器的连接，如果未提供server_id则断开所有服务器。"""
        if server_id:
            if server_id in self.sessions:
                try:
                    exit_stack = self.exit_stacks.get(server_id)

                    # 关闭exit_stack，它将处理会话清理
                    if exit_stack:
                        try:
                            await exit_stack.aclose()
                        except RuntimeError as e:
                            if "cancel scope" in str(e).lower():
                                logger.warning(
                                    f"从{server_id}断开连接时出现取消范围错误，继续清理: {e}"
                                )
                            else:
                                raise

                    # 清理引用
                    self.sessions.pop(server_id, None)
                    self.exit_stacks.pop(server_id, None)

                    # 移除与此服务器关联的工具
                    self.tool_map = {
                        k: v
                        for k, v in self.tool_map.items()
                        if v.server_id != server_id
                    }
                    self.tools = tuple(self.tool_map.values())
                    logger.info(f"已从MCP服务器{server_id}断开连接")
                except Exception as e:
                    logger.error(f"从服务器{server_id}断开连接时出错: {e}")
        else:
            # 以确定的顺序断开所有服务器
            for sid in sorted(list(self.sessions.keys())):
                await self.disconnect(sid)
            self.tool_map = {}
            self.tools = tuple()
            logger.info("已从所有MCP服务器断开连接")

class MCPServerConfig(BaseModel):
    """单个MCP服务器的配置"""

    type: str = Field(..., description="服务器连接类型（sse或stdio）")
    url: Optional[str] = Field(None, description="SSE连接的服务器URL")
    command: Optional[str] = Field(None, description="stdio连接的命令")
    args: List[str] = Field(
        default_factory=list, description="stdio命令的参数"
    )


class MCPSettings(BaseModel):
    """MCP（模型上下文协议）的配置"""

    server_reference: str = Field(
        "app.mcp.server", description="MCP服务器的模块引用"
    )
    servers: Dict[str, MCPServerConfig] = Field(
        default_factory=dict, description="MCP服务器配置"
    )

    @classmethod
    def load_server_config(cls) -> Dict[str, MCPServerConfig]:
        """从JSON文件加载MCP服务器配置"""
        config_path = PROJECT_ROOT / "config" / "mcp_config.json"
        try:
            config_file = config_path if config_path.exists() else None
            if not config_file:
                return {}

            with config_file.open() as f:
                data = json.load(f)
                servers = {}
                for server_id, server_config in data.get("mcpServers", {}).items():
                    servers[server_id] = MCPServerConfig(
                        type=server_config["type"],
                        url=server_config.get("url"),
                        command=server_config.get("command"),
                        args=server_config.get("args", []),
                    )
                return servers
        except Exception as e:
            raise ValueError(f"加载MCP服务器配置失败: {e}")
        
server_configs = MCPSettings.load_server_config()
mcp_clients = MCPClients()

async def initialize_mcp_clients() -> None:
    async def connect_mcp_server(
        server_url: str,
        server_id: str = "",
        use_stdio: bool = False,
        stdio_args: List[str] = None,
    ) -> None:
        """连接到 MCP 服务器并添加其工具"""
        if use_stdio:
            await mcp_clients.connect_stdio(
                server_url, stdio_args or [], server_id
            )
        else:
            await mcp_clients.connect_sse(server_url, server_id)
            
    for server_id, server_config in server_configs.items():
        try:
            if server_config.type == "sse":
                if server_config.url:
                    await connect_mcp_server(server_config.url, server_id)
                    logger.info(
                        f"连接到mcp服务器 {server_id} 使用url {server_config.url}"
                    )
            elif server_config.type == "stdio":
                if server_config.command:
                    await connect_mcp_server(
                        server_config.command,
                        server_id,
                        use_stdio=True,
                        stdio_args=server_config.args,
                    )
                    logger.info(
                        f"连接到mcp服务器 {server_id} 使用命令 {server_config.command}"
                    )
        except Exception as e:
            logger.error(f"连接到mcp服务器 {server_id} 失败: {e}")

async def load_mcp_clients():
    if not mcp_clients.sessions:
        await initialize_mcp_clients()
    return mcp_clients
