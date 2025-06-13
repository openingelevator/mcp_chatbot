from typing import Dict, List, Any, TypedDict, Annotated, Sequence, Union, Optional
from langgraph.graph import StateGraph, END
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, 
    FunctionMessage, BaseMessage, ToolMessage
)
from langchain_openai import AzureChatOpenAI
import json
import uuid
from loguru import logger

from config.settings import settings
from utils.misc import get_work_dir
from .mcp_client import MCPClient

# 定义状态类型
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "对话历史"]
    iterations: Annotated[int, "迭代次数"]
    session_id: Annotated[str, "会话ID"]

class GraphAgent:
    def __init__(self):
        mcp_server_path = "/internfs/zhengdaifeng/agent_app/mcp_chatbot/mcp_servers/test_server/test_server.py"
        self.mcp_client = MCPClient(mcp_server_path)
        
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
        await self.mcp_client.connect()
        logger.info("已连接到 MCP 服务器")
        # 绑定 MCP 工具到 LLM
        self.llm_with_tools = self.llm.bind_tools(
            self.mcp_client.get_tool_schemas()
        )
        logger.info(f"已绑定 {len(self.mcp_client.get_tool_schemas())} 个 MCP 工具到 LLM")
        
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
        
        # 设置边
        workflow.add_edge("mcp_call", "agent")
        logger.debug("已设置 mcp_call 到 agent 的边")
        
        # 设置入口节点
        workflow.set_entry_point("agent")
        logger.info("工作流图创建完成")
        
        return workflow.compile()
    
    def _should_use_tool(self, state: AgentState) -> str:
        """决定下一步是使用工具还是结束"""
        last_message = state["messages"][-1]
        decision = "tool" if isinstance(last_message, AIMessage) and last_message.additional_kwargs.get("tool_calls") else "end"
        logger.debug(f"状态决策: {decision}, 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        if decision == "tool":
            logger.debug(f"工具调用详情: {last_message.additional_kwargs.get('tool_calls')}")
        return decision
    
    async def _agent_node(self, state: AgentState) -> AgentState:
        """Agent 节点：调用模型"""
        messages = state["messages"]
        logger.info(f"执行 agent 节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        logger.debug(f"当前消息数量: {len(messages)}")
        # 调用模型
        try:
            response = await self.llm_with_tools.ainvoke(messages)
            logger.info(f"LLM 响应: {response}")
            logger.debug(f"LLM 响应类型: {type(response).__name__}")
            
            # if response.additional_kwargs.get("tool_calls"):
            #     tool_calls_messages = [
            #         FunctionMessage(
            #             content=str(tool_call),
            #             name=tool_call["function"]["name"],
            #             tool_call_id=tool_call["id"]
            #         )
            #         for tool_call in response.additional_kwargs["tool_calls"]
            #     ]
            #     return {
            #         "messages": messages + tool_calls_messages,
            #         "iterations": state["iterations"] + 1,
            #         "session_id": state["session_id"]
            #     }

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
    
    async def _mcp_call_node(self, state: AgentState) -> AgentState:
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
                tool_output = await self.mcp_client.call_tool(tool_name, tool_args)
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
            "iterations": state["iterations"],
            "session_id": state["session_id"]
        }
        logger.debug(f"MCP 调用节点完成 - 迭代次数: {new_state['iterations']}")
        return new_state
    
    async def run(self, user_input: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """运行 agent"""
        if not session_id:
            session_id = str(uuid.uuid4())
        logger.info(f"开始新的会话 - 会话ID: {session_id}")
        logger.debug(f"用户输入: {user_input}")
        
        # 初始化状态
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "iterations": 0,
            "session_id": session_id
        }
        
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
                "response": response,
                "session_id": session_id,
                "iterations": final_state["iterations"],
                "messages": final_state["messages"]
            }
            
        except Exception as e:
            logger.exception(f"会话 {session_id} 执行出错: {str(e)}")
            return {
                "response": f"发生错误: {str(e)}",
                "session_id": session_id,
                "iterations": 0,
                "messages": initial_state["messages"]
            }
    
    async def cleanup(self):
        """清理资源"""
        logger.info("正在清理 GraphAgent 资源...")
        await self.mcp_client.cleanup()
        logger.info("资源清理完成") 