from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, cast
from langgraph.graph import StateGraph
from loguru import logger
from chatbot.agents.state import WorkflowState
from chatbot.agents.stream_event import ContentType, StreamEvent, StreamEventType
from langchain_core.messages import BaseMessage, AIMessageChunk, ToolMessage

from utils.message_converter import convert_langchain_to_response
from utils.stream_block_generator import generate_content_block, generate_plan_block, generate_tool_block


class BaseStableFlow(ABC):
    def __init__(self, init_plan: Dict[str, Any]):
        self.plan: Dict[str, Any] = init_plan
        self.workflow: StateGraph = None
        self.msg_list: List = []
    @abstractmethod    
    def _create_graph(self) -> StateGraph:
        pass
    
    def get_plan_text(self) -> str:
        response_plan_text = f"已创建规划: {self.plan['title']}\n 步骤: \n"
        steps = self.plan.get("steps", [])
        for i, step in enumerate(steps):
            response_plan_text += f"{i+1}. {step}\n"
        return response_plan_text
    
    def get_msg_list(self) -> List[Any]:
        return self.msg_list
    async def execute(self, initial_state: WorkflowState) -> AsyncGenerator[StreamEvent, None]:
        self.workflow = self._create_graph()
        plan_text = self.get_plan_text()
        node_map = self.plan["node_map"]
        
        yield StreamEvent(
            type=StreamEventType.START,
            data={"content_type": ContentType.CONTENT},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        
        logger.info("开始创建初始计划")
        
        logger.info(plan_text)
        async for event in generate_plan_block(initial_state, plan_text):
            yield event
        logger.info("成功创建初始计划")
        try:
            langgraph_step = 0
            session_id = initial_state["session_id"]
            user_message = initial_state["messages"][-1]
            logger.info(f"{user_message}")
            self.msg_list.extend(convert_langchain_to_response([user_message]))
            async for agent, mode, event_data in self.workflow.astream(
                initial_state,
                stream_mode=["messages", "custom"],
                subgraphs=True,
            ):
                if mode == "custom":
                    cur_step = event_data.get("langgraph_step")
                    if cur_step and cur_step > langgraph_step:
                        if langgraph_step > 0:
                            yield StreamEvent(
                                type=StreamEventType.STEP_END,
                                data={"content_type": ContentType.STEP, "step_index": langgraph_step},
                                session_id=session_id,
                                timestamp=datetime.now().isoformat()
                            )
                        langgraph_step = cur_step
                        initial_state["iterations"] = cur_step
                        node_name = event_data.get("langgraph_node", "")
                        yield StreamEvent(
                            type=StreamEventType.STEP_START,
                            data={"content_type": ContentType.STEP, "step_index": cur_step, "content": node_map.get(node_name, "")},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
                    msg_type = event_data.get("msg_type")
                    if msg_type == "ai":
                        msg_tag = event_data.get("msg_tag")
                        if msg_tag == "start":
                            yield StreamEvent(
                                type=StreamEventType.CONTENT_BLOCK_START,
                                data={"index": langgraph_step, "content_type": ContentType.CONTENT},
                                session_id=session_id,
                                timestamp=datetime.now().isoformat()
                            )
                        elif msg_tag == "stop":
                            yield StreamEvent(
                                type=StreamEventType.CONTENT_BLOCK_STOP,
                                data={"index": langgraph_step, "content_type": ContentType.CONTENT},
                                session_id=session_id,
                                timestamp=datetime.now().isoformat()
                            )
                    elif msg_type == 'tool':
                        tool_name, tool_result, tool_call_id = event_data.get("tool_data")
                        async for event in generate_tool_block(initial_state, tool_name, tool_result, tool_call_id):
                            yield event
                    elif msg_type == 'mix':
                        text_content, tool_content = event_data.get("mix_data")
                        async for event in generate_content_block(initial_state, text_content, tool_content):
                            yield event
                    elif msg_type == 'text':
                        text_content = event_data.get("text_data")
                        async for event in generate_content_block(initial_state, text_content=text_content):
                            yield event
                    continue
                
                message_chunk, message_metadata = cast(
                    tuple[BaseMessage, dict[str, any]], event_data
                )
                    
                if isinstance(message_chunk, AIMessageChunk):
                    if message_chunk.content:
                        yield StreamEvent(
                            type=StreamEventType.CONTENT_BLOCK_DELTA,
                            data={"index": langgraph_step, "content_type": ContentType.TEXT_DELTA, "content": message_chunk.content},
                            session_id=session_id,
                            timestamp=datetime.now().isoformat()
                        )
            
            yield StreamEvent(
                type=StreamEventType.STEP_END,
                data={"content_type": ContentType.STEP, "step_index": langgraph_step},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
        
            yield StreamEvent(
                type=StreamEventType.COMPLETE,
                data={"content_type": ContentType.CONTENT},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"工作流执行错误: {e}")
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"content_type": ContentType.CONTENT, "content": str(e)},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
        
        