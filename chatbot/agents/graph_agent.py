from typing import Dict, List, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import (
    AIMessage, 
    FunctionMessage, ToolMessage
)
from langchain_openai import AzureChatOpenAI
import json
from loguru import logger

from chatbot.tools.mcp import MCPClients, server_configs
from chatbot.tools.python_execute import PythonExecute
from chatbot.tools.tool_collection import ToolCollection
from config.settings import settings
from chatbot.agents.state import WorkflowState

class GraphAgent:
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
            temperature=0.7
        )
        
        # 创建图
        self.workflow = self._create_graph()
        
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
        """连接到 MCP 服务器并添加其工具"""
        if use_stdio:
            await self.mcp_clients.connect_stdio(
                server_url, stdio_args or [], server_id
            )
            self.connected_servers[server_id or server_url] = server_url
        else:
            await self.mcp_clients.connect_sse(server_url, server_id)
            self.connected_servers[server_id or server_url] = server_url

        new_tools = [
            tool for tool in self.mcp_clients.tools if tool.server_id == server_id
        ]
        self.available_tools.add_tools(*new_tools)
        
    def _create_graph(self) -> StateGraph:
        logger.info("正在创建工作流图...")
        # 创建图实例
        workflow = StateGraph(WorkflowState)
        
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
        
        # 设置边
        workflow.add_edge("mcp_call", "agent")
        logger.debug("已设置 mcp_call 到 agent 的边")
        
        # 设置入口节点
        workflow.set_entry_point("agent")
        logger.info("工作流图创建完成")
        
        return workflow.compile()
    
    def _should_use_tool(self, state: WorkflowState) -> str:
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
    
    async def _agent_node(self, state: WorkflowState) -> WorkflowState:
        """Agent 节点：调用模型"""
        messages = state["messages"]
        logger.info(f"执行 agent 节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        logger.debug(f"当前消息数量: {len(messages)}")
        # 调用模型
        try:
            response = await self.llm_with_tools.ainvoke(messages)
            logger.info(f"LLM 响应: {response}")
            logger.debug(f"LLM 响应类型: {type(response).__name__}")
            
            # 更新状态
            new_state = {
                "messages": messages + [response],
                "iterations": state["iterations"] + 1,
                "session_id": state["session_id"]
            }
            logger.debug(f"agent 节点完成 - 新迭代次数: {new_state['iterations']}")
            return new_state
            
        except Exception as e:
            logger.exception(f"LLM 调用失败: {str(e)}")
            # 如果是因为消息序列不完整导致的错误，返回清理后的状态
            return {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
    
    async def _mcp_call_node(self, state: WorkflowState) -> WorkflowState:
        """MCP 调用节点：执行 MCP 工具调用"""
        messages = state["messages"]
        last_message = messages[-1]
        logger.info(f"执行 MCP 调用节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        
        if not isinstance(last_message, AIMessage) or not last_message.additional_kwargs.get("tool_calls"):
            logger.warning("最后一条消息不是 AI 消息或没有工具调用")
            return {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
        
        # 获取工具调用信息
        tool_calls = last_message.additional_kwargs["tool_calls"]
        if not tool_calls:
            logger.warning("工具调用列表为空")
            return {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
        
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
                tool_result = await self.available_tools.execute(name=tool_name, tool_input=tool_args)
                logger.info(f"MCP 工具 {tool_name} 调用成功")
                logger.debug(f"工具输出: {tool_result.output}")
                
                if isinstance(tool_result.output, str):
                    tool_output = tool_result.output
                else:
                    tool_output = json.dumps(tool_result.output)
                # 创建工具响应消息
                tool_message = ToolMessage(
                    content=tool_output,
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
            return {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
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
        return new_state
    
    async def run(self, initial_state: WorkflowState) -> Dict[str, Any]:
        """运行 agent"""
        session_id = initial_state['session_id']
        logger.info(f"开始新的会话 - 会话ID: {session_id}")
        
        try:
            # 运行图
            logger.info("开始执行工作流图")
            final_state = await self.workflow.ainvoke(initial_state)
            logger.info(f"工作流执行完成 - 总迭代次数: {final_state['iterations']}")
            
            # 获取最后一条非函数消息作为响应
            response = None
            for message in reversed(final_state["messages"]):
                if not isinstance(message, FunctionMessage):
                    response = message.content
                    break
            
            if response is None:
                logger.warning("未找到有效的非函数消息响应")
                response = "没有生成有效响应"
            
            logger.info(f"会话 {session_id} 完成")
            return {
                "session_id": session_id,
                "iterations": final_state["iterations"],
                "messages": final_state["messages"]
            }
            
        except Exception as e:
            logger.exception(f"会话 {session_id} 执行出错: {str(e)}")
            error_msg = f"发生错误: {str(e)}"
            return {
                "session_id": session_id,
                "iterations": 0,
                "messages": initial_state["messages"]
            }
    
    async def cleanup(self):
        """清理资源"""
        logger.info("正在清理 GraphAgent 资源...")
        await self.mcp_clients.disconnect()
        logger.info("资源清理完成")