from enum import Enum
from typing import Annotated, Dict, List, TypedDict, Any, AsyncGenerator
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, END
from chatbot.tools.mcp import MCPClients, server_configs
from chatbot.tools.tool_collection import ToolCollection
from chatbot.tools.python_execute import PythonExecute
from chatbot.tools.paticle_tool import ParticleTool
from langchain_openai import AzureChatOpenAI
from config.settings import settings
from loguru import logger
from chatbot.prompt.tool_call import SYSTEM_PROMPT, NEXT_STEP_PROMPT
import json
import os
from chatbot.tools.paticle_tool import POLYGONS_DATA_BASE_PATH
from chatbot.agents.stream_event import StreamEvent, StreamEventType, ContentType
from datetime import datetime
from chatbot.agents.state import AgentState, WorkflowState
    
class PlanExecuteAgent():
    def __init__(self):
        self.MAX_ITERATIONS = 20
        self.state = AgentState.IDLE
        self.mcp_clients: MCPClients = MCPClients()
        self.available_tools: ToolCollection = ToolCollection(
            ParticleTool(), 
            PythonExecute(), 
            # Terminate()
        )
        self.connected_servers: Dict[str, str] = {}
        
        # 初始化 LLM
        self.llm = AzureChatOpenAI(
            azure_deployment=settings.llm.gpt['4o']['model'],
            openai_api_version=settings.llm.gpt['4o']['api_version'],
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
            temperature=0.3,
            streaming=True
        )
        self.system_prompt = SYSTEM_PROMPT
        self.next_step_prompt = NEXT_STEP_PROMPT
        # 创建图
        self.workflow = self._create_graph()
        self.task_description = ""
        self.current_step_index = -1
        self.graph_state = None

    async def initialize(self):
        """初始化 agent，连接到 MCP 服务器"""
        logger.info(f"正在初始化 ExecuteAgent...")
        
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
    
    def get_available_tools(self) -> ToolCollection:
        return self.available_tools
    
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
        workflow.add_node("plan_execute", self._plan_execute_node)
        workflow.add_node("tool_call", self._tool_call_node)
        logger.debug("已添加 plan_execute 和 tool_call 节点")
        
        # 设置条件边
        workflow.add_conditional_edges(
            "plan_execute",
            self._should_use_tool,
            {
                "tool": "tool_call",
                "end": END
            }
        )
        logger.debug("已设置条件边")
        
        # 设置边
        workflow.add_edge("tool_call", "plan_execute")
        logger.debug("已设置 tool_call 到 plan_execute 的边")
        
        # 设置入口节点
        workflow.set_entry_point("plan_execute")
        logger.info("工作流图创建完成")
        return workflow.compile()
    
    def get_graph_state(self):
        return self.graph_state
    
    def set_graph_state(self, state: WorkflowState):
        self.graph_state = state
    
    def _should_use_tool(self, state: WorkflowState) -> str:
        # 检查是否达到最大迭代次数
        if state["iterations"] >= self.MAX_ITERATIONS:
            logger.warning(f"已达到最大迭代次数 {self.MAX_ITERATIONS}，强制结束工具调用循环")
            self.state = AgentState.FINISHED
            return "end"
            
        last_message = state["messages"][-1]
        tool_calls = last_message.additional_kwargs.get("tool_calls")
        decision = "tool" if isinstance(last_message, AIMessage) and tool_calls else "end"
        logger.debug(f"状态决策: {decision}, 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        if decision == "tool":
            logger.debug(f"工具调用详情: {last_message.additional_kwargs.get('tool_calls')}")
        elif decision == "end":
            self.state = AgentState.FINISHED
        return decision
    
    async def _plan_execute_node(self, state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
        """Agent 节点：调用模型"""
        messages = state["messages"] + [SystemMessage(content=self.next_step_prompt.format(task_description=self.task_description))]
        logger.info(f"执行 agent 节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        logger.debug(f"当前消息数量: {len(messages)}")
        yield StreamEvent(
                    type=StreamEventType.CONTENT_BLOCK_START,
                    data={"index": state["iterations"], "content_type": ContentType.CONTENT},
                    session_id=state["session_id"],
                    timestamp=datetime.now().isoformat()
            )
        # 调用模型
        try:
            # 使用正确的方式收集流式输出
            response_content = ''
            tool_calls = {}
    
            async for chunk in self.llm_with_tools.astream(messages):
                # 处理文本内容
                if hasattr(chunk, 'content') and chunk.content:
                    response_content += chunk.content
                    yield StreamEvent(
                        type=StreamEventType.CONTENT_BLOCK_DELTA,
                        data={"index": state["iterations"], 
                              "content_type": ContentType.TEXT_DELTA, 
                              "content": chunk.content},
                        session_id=state["session_id"],
                        timestamp=datetime.now().isoformat()
                    )
                    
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
                for tool_call in tool_calls:
                    yield StreamEvent(
                            type=StreamEventType.CONTENT_BLOCK_DELTA,
                            data={ "index": state["iterations"], 
                                    "content_type": ContentType.INPUT_JSON_DELTA, 
                                    "tool_name": tool_call["function"]["name"],
                                    "tool_id": tool_call["id"],
                                    "input_json": tool_call["function"]["arguments"]},
                            session_id=state["session_id"],
                            timestamp=datetime.now().isoformat()
                        ) 
                response = AIMessage(content=response_content, additional_kwargs={"tool_calls": tool_calls})
            else:
                response = AIMessage(content=response_content)
            logger.info(f"LLM 响应: {response}")
            logger.debug(f"LLM 响应类型: {type(response).__name__}")
            yield StreamEvent(
                    type=StreamEventType.CONTENT_BLOCK_STOP,
                    data={"index": state["iterations"], "content_type": ContentType.CONTENT},
                    session_id=state["session_id"],
                    timestamp=datetime.now().isoformat()
                )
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
                "messages": messages + [AIMessage(content=f"LLM 调用失败: {str(e)}")],
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }

    async def _tool_call_node(self, state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
        """工具调用节点：执行MCP或者函数调用"""
        messages = state["messages"]
        last_message = messages[-1]
        logger.info(f"执行工具调用节点 - 会话ID: {state['session_id']}, 迭代次数: {state['iterations']}")
        yield StreamEvent(
                type=StreamEventType.TOOL_START,
                data={"index": state["iterations"], "content_type": ContentType.TOOL},
                session_id=state["session_id"],
                timestamp=datetime.now().isoformat()
            )
        
        if not isinstance(last_message, AIMessage) or not last_message.additional_kwargs.get("tool_calls"):
            logger.warning("最后一条消息不是 AI 消息或没有工具调用")
            yield {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
        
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
                tool_result = await self.available_tools.execute(name=tool_name, tool_input=tool_args)
                logger.info(f"MCP 工具 {tool_name} 调用成功")
                # logger.debug(f"工具输出: {tool_result}")
                
                if tool_name == "mcp_AI4S_get_electron_microscope_recognize":
                    try:
                        tool_output_json = json.loads(tool_result.output)
                    except Exception as e:
                        logger.exception(f"工具输出解析失败: {str(e)}")
                        tool_output_json = {"error": str(e)}
                        
                    tool_output_file_name = f"{tool_id}.json"
                    with open(os.path.join(POLYGONS_DATA_BASE_PATH, tool_output_file_name), "w") as f:
                        json.dump(tool_output_json, f, indent=2, ensure_ascii=False)
                    tool_output_json["polygons_data_file"] = tool_output_file_name
                    tool_result.output = tool_output_json
                    # logger.debug(f"工具输出: {tool_result.output}")
                    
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
        
        for tool_response in tool_responses:
            yield StreamEvent(
                type=StreamEventType.TOOL_RESULT,
                data={"index": state["iterations"], 
                      "content_type": ContentType.TOOL_CALL, 
                      "tool_result":  {
                            'content': tool_response.content,
                            'name': tool_response.name,
                            'tool_call_id': tool_response.tool_call_id
                        }},
                session_id=state["session_id"],
                timestamp=datetime.now().isoformat()
            )
        
        # 确保所有工具调用都有响应
        if len(tool_responses) != len(tool_calls):
            logger.error(f"工具响应数量 ({len(tool_responses)}) 与工具调用数量 ({len(tool_calls)}) 不匹配")
            yield {
                "messages": messages,
                "iterations": state["iterations"],
                "session_id": state["session_id"]
            }
            return 
        
        # 按顺序添加所有工具响应
        new_messages.extend(tool_responses)
        # logger.info(f"MCP 调用节点完成 - 新消息: {new_messages}")
        yield StreamEvent(
                type=StreamEventType.TOOL_END,
                data={"index": state["iterations"], "content_type": ContentType.TOOL},
                session_id=state["session_id"],
                timestamp=datetime.now().isoformat()
            )
        new_state = {
            "messages": new_messages,
            "iterations": state["iterations"] + 1,
            "session_id": state["session_id"]
        }
        logger.debug(f"MCP 调用节点完成 - 迭代次数: {new_state['iterations']}")
        self.set_graph_state(new_state)
        yield new_state

    async def run(self, initial_state: WorkflowState, 
                  task_description: str,
                  current_step_index: int) -> AsyncGenerator[StreamEvent, None]:
        self.task_description = task_description
        self.current_step_index = current_step_index
        self.state = AgentState.RUNNING
        yield StreamEvent(
                type=StreamEventType.STEP_START,
                data={"content_type": ContentType.STEP, "content":self.task_description, "step_index": current_step_index},
                session_id=initial_state["session_id"],
                timestamp=datetime.now().isoformat()
            )
        
        session_id = initial_state['session_id']
        logger.info(f"开始新的会话 - 会话ID: {session_id}")
        if len(initial_state["messages"]) > 0 and initial_state["messages"][0].content != self.system_prompt:
            initial_state["messages"] = [SystemMessage(content=self.system_prompt)] + initial_state["messages"]
        # logger.info(f"初始状态: {initial_state}")
        try:
            # 运行图
            logger.info("开始执行工作流图")
            async for event in self.workflow.astream_events(
                initial_state, 
                version="v1", 
            ):
                # 处理不同类型的事件
                node_type = event.get("event") 
                if node_type == "on_chain_stream":
                    chunk = event['data']['chunk']
                    message_type = chunk.get('type', '')
                    if message_type != '':
                        yield chunk
            
            logger.info(f"工作流执行完成 - 总迭代次数: {self.graph_state.get('iterations', 0)}")            
            logger.info(f"会话 {session_id} 完成")
            
            yield StreamEvent(
                    type=StreamEventType.STEP_END,
                    data={"content_type": ContentType.STEP, "step_index": current_step_index},
                    session_id=initial_state["session_id"],
                    timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.exception(f"会话 {session_id} 执行出错: {str(e)}")
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={
                    "content_type": ContentType.CONTENT,
                    "error": str(e)
                },
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )