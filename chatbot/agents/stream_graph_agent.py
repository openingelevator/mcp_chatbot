from typing import Dict, List, Any, TypedDict, Annotated, AsyncGenerator
from enum import Enum
from datetime import datetime
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_core.messages import (
    AIMessage, BaseMessage, ToolMessage
)
from langchain_openai import AzureChatOpenAI
import json
from loguru import logger

from config.settings import settings
from chatbot.tools.mcp import MCPClients, server_configs
from chatbot.tools.python_execute import PythonExecute
from chatbot.tools.tool_collection import ToolCollection

# 定义流式事件类型
class StreamEventType(str, Enum):
    # 会话事件
    START = "start"
    COMPLETE = "complete"
    ERROR = "error"
    
    # 内容块事件
    CONTENT_BLOCK_START = "content_block_start"
    CONTENT_BLOCK_DELTA = "content_block_delta"
    CONTENT_BLOCK_STOP = "content_block_stop"
    
    # 工具事件
    TOOL_START = "tool_start"
    TOOL_RESULT = "tool_result"
    TOOL_END = "tool_stop"
    TOOL_ERROR = "tool_error"
    
    # 消息持久化
    MESSAGE_PERSIST = "message_persist"

# 内容类型
class ContentType(str, Enum):
    CONTENT = "content"  # LLM生成的文本内容
    TOOL = "tool"  # MCP工具调用及结果
    
    TOOL_CALL = "tool_call"  # MCP工具调用及结果
    TEXT_DELTA = "text_delta"
    INPUT_JSON_DELTA = "input_json_delta"

# 定义流式事件数据结构
class StreamEvent(TypedDict):
    type: StreamEventType  # 事件类型
    data: Dict[str, Any]  # 数据，包含content_type字段
    session_id: str
    timestamp: str

# 定义状态类型
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "对话历史"]
    iterations: Annotated[int, "迭代次数"]
    session_id: Annotated[str, "会话ID"]

class StreamGraphAgent:
    # 设置最大迭代次数
    MAX_ITERATIONS = 10
    
    def __init__(self, max_iterations: int = None):
        self.mcp_clients: MCPClients = MCPClients()
        self.available_tools: ToolCollection = ToolCollection(PythonExecute())
        self.connected_servers: Dict[str, str] = {}
        
        # 如果提供了自定义的最大迭代次数，则覆盖默认值
        if max_iterations is not None:
            self.MAX_ITERATIONS = max_iterations
            
        # 初始化 LLM
        self.llm = AzureChatOpenAI(
            azure_deployment=settings.llm.gpt['4o']['model'],
            openai_api_version=settings.llm.gpt['4o']['api_version'],
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
            temperature=0.7,
            streaming=True
        )
        
        # 创建图
        self.workflow = self._create_graph()
        
        self.graph_state = None
        
    async def initialize(self):
        """初始化 agent，连接到 MCP 服务器"""
        logger.info(f"正在初始化 GraphAgent...")
        
        for server_id, server_config in server_configs.items():
            try:
                if server_config.type == "sse":
                    if server_config.url:
                        await self.connect_mcp_server(server_config.url, server_id)
                        logger.info(
                            f"连接到mcp服务器 {server_id} 使用url {server_config.url}"
                        )
                elif server_config.type == "stdio":
                    if server_config.command:
                        await self.connect_mcp_server(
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

    
        # 绑定 MCP 工具到 LLM
        tool_schema = self.available_tools.to_params()
        self.llm_with_tools = self.llm.bind_tools(tool_schema)
        logger.info(f"已绑定 {len(tool_schema)} 个 MCP 工具到 LLM")
        
    async def connect_mcp_server(
        self,
        server_url: str,
        server_id: str = "",
        use_stdio: bool = False,
        stdio_args: List[str] = None,
    ) -> None:
        """Connect to an MCP server and add its tools."""
        if use_stdio:
            await self.mcp_clients.connect_stdio(
                server_url, stdio_args or [], server_id
            )
            self.connected_servers[server_id or server_url] = server_url
        else:
            await self.mcp_clients.connect_sse(server_url, server_id)
            self.connected_servers[server_id or server_url] = server_url

        # Update available tools with only the new tools from this server
        new_tools = [
            tool for tool in self.mcp_clients.tools if tool.server_id == server_id
        ]
        self.available_tools.add_tools(*new_tools)
    
    def _create_graph(self) -> StateGraph:
        logger.info("正在创建工作流图...")
        # 创建图实例
        workflow = StateGraph(AgentState)
        
        # 添加节点
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("mcp_call", self._mcp_call_node)
        logger.debug("已添加 agent 和 mcp_call 节点")
        
        # 设置条件边
        workflow.add_conditional_edges(
            "agent",
            self._should_use_tool,
            {
                "tool": "mcp_call",
                "end": END
            }
        )
        logger.debug("已设置条件边")
        workflow.add_edge("agent", END)
        # # 设置边
        workflow.add_edge("mcp_call", "agent")
        logger.debug("已设置 mcp_call 到 agent 的边")
        
        # 设置入口节点
        workflow.set_entry_point("agent")
        logger.info("工作流图创建完成")
        
        return workflow.compile()
    
    def get_graph_state(self):
        return self.graph_state
    
    def set_graph_state(self, state: AgentState):
        self.graph_state = state
    
    def _should_use_tool(self, state: AgentState) -> str:
        """决定下一步是使用工具还是结束"""
        # 检查是否达到最大迭代次数
        if state["iterations"] >= self.MAX_ITERATIONS:
            logger.warning(f"已达到最大迭代次数 {self.MAX_ITERATIONS}，强制结束工具调用循环")
            return "end"
            
        last_message = state["messages"][-1]
        decision = "tool" if isinstance(last_message, AIMessage) and last_message.additional_kwargs.get("tool_calls") else "end"
        logger.debug(f"状态决策: {decision}, 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        if decision == "tool":
            logger.debug(f"工具调用详情: {last_message.additional_kwargs.get('tool_calls')}")
        return decision
    
    async def _agent_node(self, state: AgentState) -> AsyncGenerator[AgentState, None]:
        """Agent 节点：调用模型"""
        messages = state["messages"]
        logger.info(f"执行 agent 节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        logger.debug(f"当前消息数量: {len(messages)}")
        # 调用模型
        try:
            # 使用正确的方式收集流式输出
            response_content = ''
            tool_calls = {}
    
            async for chunk in self.llm_with_tools.astream(messages):
                # 处理文本内容
                if hasattr(chunk, 'content') and chunk.content:
                    response_content += chunk.content
                    yield {
                        "type": ContentType.TEXT_DELTA,
                        "text": chunk.content,
                    }
                    
                if hasattr(chunk, 'additional_kwargs') and chunk.additional_kwargs:
                    if 'tool_calls' in chunk.additional_kwargs:
                        for tool_call in chunk.additional_kwargs['tool_calls']:
                            idx = tool_call["index"]
                            if idx not in tool_calls:
                                tool_calls[idx] = tool_call
                            else:
                                tool_calls[idx]['function']['arguments'] += tool_call['function']['arguments']
            
            tool_calls = [tool_call for tool_call in tool_calls.values() if tool_call['id'] is not None]
            if len(tool_calls) > 0:
                yield {
                    "type": ContentType.INPUT_JSON_DELTA,
                    "input_json": tool_calls,
                }
            response = AIMessage(content=response_content, additional_kwargs={"tool_calls": tool_calls})
            
            logger.info(f"LLM 响应: {response}")
            logger.debug(f"LLM 响应类型: {type(response).__name__}")
            
            # 更新状态
            new_state = {
                "messages": messages + [response],
                "iterations": state["iterations"] + 1,
                "session_id": state["session_id"]
            }
            logger.debug(f"agent 节点完成 - 新迭代次数: {new_state['iterations']}")
            self.set_graph_state(new_state)
            yield new_state
            
        except Exception as e:
            logger.exception(f"LLM 调用失败: {str(e)}")
            # 如果是因为消息序列不完整导致的错误，返回清理后的状态
            yield {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }

    async def _mcp_call_node(self, state: AgentState) -> AsyncGenerator[AgentState, None]:
        """MCP 调用节点：执行 MCP 工具调用"""
        messages = state["messages"]
        last_message = messages[-1]
        logger.info(f"执行 MCP 调用节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        
        # 获取工具调用信息
        tool_calls = last_message.additional_kwargs["tool_calls"]
        if not tool_calls:
            logger.warning("工具调用列表为空")
            yield {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
            return
        
        # 处理所有工具调用
        new_messages = messages.copy()
        tool_responses = []  # 收集所有工具响应
        
        for tool_call in tool_calls:
            tool_name = tool_call["function"]["name"]
            tool_args = json.loads(tool_call["function"]["arguments"])
            tool_id = tool_call["id"]
            
            logger.info(f"准备调用 MCP 工具: {tool_name} (ID: {tool_id})")
            logger.debug(f"工具参数: {tool_args}")
            
            try:
                # 执行 MCP 工具调用
                tool_output = await self.available_tools.execute(name=tool_name, tool_input=tool_args)
                logger.info(f"MCP 工具 {tool_name} 调用成功")
                logger.debug(f"工具输出: {tool_output}")
                
                # 创建工具响应消息
                tool_message = ToolMessage(
                    content=str(tool_output),
                    name=tool_name,
                    tool_call_id=tool_id
                )
                
                tool_responses.append(tool_message)
                
            except Exception as e:
                logger.exception(f"MCP 工具 {tool_name} 调用失败: {str(e)}")
                error_message = ToolMessage(
                    content=f"工具执行错误: {str(e)}",
                    name=tool_name,
                    tool_call_id=tool_id
                )
                tool_responses.append(error_message)
        
        # 确保所有工具调用都有响应
        if len(tool_responses) != len(tool_calls):
            logger.error(f"工具响应数量 ({len(tool_responses)}) 与工具调用数量 ({len(tool_calls)}) 不匹配")
            yield {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
            return
        
        yield {
            "type": ContentType.TOOL_CALL,
            "tool_calls": tool_responses,
        }
        
        # 按顺序添加所有工具响应
        new_messages.extend(tool_responses)
        logger.info(f"MCP 调用节点完成 - 新消息: {new_messages}")
        new_state = {
            "messages": new_messages,
            "iterations": state["iterations"] + 1,
            "session_id": state["session_id"]
        }
        logger.debug(f"MCP 调用节点完成 - 迭代次数: {new_state['iterations']}")
        self.set_graph_state(new_state)
        yield new_state

    async def stream_run(self, initial_state: AgentState) -> AsyncGenerator[StreamEvent, None]:
        """流式运行 agent，返回流式事件生成器"""
        logger.info(f"开始流式运行 agent - 会话ID: {initial_state['session_id']}")
        session_id = initial_state['session_id']
        
        # 发送开始事件
        start_event = StreamEvent(
            type=StreamEventType.START,
            data={"content_type": ContentType.CONTENT},
            session_id=session_id,
            timestamp=datetime.now().isoformat()
        )
        yield start_event
        
        try:
            iterations = 0
            async for event in self.workflow.astream_events(
                initial_state, 
                version="v1", 
            ):
                # 处理不同类型的事件
                node_name = event.get("name")
                node_type = event.get("event")                     
                
                if node_name == "agent" and node_type == "on_chain_start":
                    if event.get('tags', ['none'])[0].startswith('seq'):
                        yield StreamEvent(
                            type=StreamEventType.CONTENT_BLOCK_START,
                            data={"index": iterations, "content_type": ContentType.CONTENT},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                
                # 处理 agent 节点的内容块增量
                elif node_name == "agent" and node_type == "on_chain_stream":
                    chunk = event['data']['chunk']
                    message_type = chunk.get('type', '')
                    if message_type != '':
                        if message_type == ContentType.TEXT_DELTA:
                            yield StreamEvent(
                                type=StreamEventType.CONTENT_BLOCK_DELTA,
                                data={"index": iterations, "content_type": ContentType.TEXT_DELTA, "content": chunk.get('text', '')},
                                session_id=session_id,
                                timestamp=datetime.now().isoformat()
                            )
                        elif message_type == ContentType.INPUT_JSON_DELTA:
                            yield StreamEvent(
                                type=StreamEventType.CONTENT_BLOCK_DELTA,
                                data={"index": iterations, "content_type": ContentType.INPUT_JSON_DELTA, "input_json": chunk.get('input_json', [])},
                                session_id=session_id,
                                timestamp=datetime.now().isoformat()
                            )
                
                elif node_name == "agent" and node_type == "on_chain_end":
                    if event.get('tags', ['none'])[0].startswith('seq'):
                        yield StreamEvent(
                            type=StreamEventType.CONTENT_BLOCK_STOP,
                            data={"index": iterations, "content_type": ContentType.CONTENT},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                        iterations += 1
                
                # 处理 MCP 工具调用节点开始
                elif node_name == "mcp_call" and node_type == "on_chain_start":
                    if event.get('tags', ['none'])[0].startswith('seq'):
                        yield StreamEvent(
                            type=StreamEventType.TOOL_START,
                            data={"index": iterations, "content_type": ContentType.TOOL},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                
                # 处理 MCP 工具调用节点结束
                elif node_name == "mcp_call" and node_type == "on_chain_stream":
                    chunk = event['data']['chunk']
                    message_type = chunk.get('type', '')
                    if message_type == ContentType.TOOL_CALL:
                        tool_calls = [
                            {
                                'content': tool_call.content,
                                'name': tool_call.name,
                                'tool_call_id': tool_call.tool_call_id
                            } for tool_call in chunk.get('tool_calls', [])
                        ]
                        logger.info(f"MCP 工具调用节点结束: {tool_calls}")
                        yield StreamEvent(
                            type=StreamEventType.TOOL_RESULT,
                            data={"index": iterations, "content_type": ContentType.TOOL_CALL, "tool_calls": tool_calls},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                elif node_name == "mcp_call" and node_type == "on_chain_end":
                    if event.get('tags', ['none'])[0].startswith('seq'):
                        yield StreamEvent(
                            type=StreamEventType.TOOL_END,
                            data={"index": iterations, "content_type": ContentType.TOOL},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                        iterations += 1
                                        
            # 发送完成事件
            logger.info(f"Agent流式运行完成 - 会话ID: {session_id}")
            yield StreamEvent(
                type=StreamEventType.COMPLETE,
                data={"content_type": ContentType.CONTENT},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.exception(f"Agent流式运行出错: {str(e)}")
            # 发送错误事件
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={
                    "content_type": ContentType.CONTENT,
                    "error": str(e)
                },
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
    
    async def cleanup(self):
        """清理资源"""
        logger.info("正在清理 GraphAgent 资源...")
        await self.mcp_clients.disconnect()
        logger.info("资源清理完成")