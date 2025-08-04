from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Literal, cast
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph
from loguru import logger
from chatbot.models.state import WorkflowState
from chatbot.models.stream_event import ContentType, StreamEvent, StreamEventType
from langchain_core.messages import BaseMessage, AIMessageChunk, AIMessage, SystemMessage
from langgraph.types import Command
from langgraph.config import get_stream_writer

from chatbot.prompt.reporter import SYSTEM_PROMPT as REPORT_PROMPT
from chatbot.prompt.coordinator import SYSTEM_PROMPT as COORDINATOR_PROMPT
from utils.message_converter import convert_langchain_to_response
from utils.stream_block_generator import generate_content_block, generate_plan_block, generate_tool_block
from config.settings import settings


class BaseStableFlow(ABC):
    def __init__(self, init_plan: Dict[str, Any]):
        self.plan: Dict[str, Any] = init_plan
        self.workflow: StateGraph = None
        self.msg_list: List = []
        self.llm = AzureChatOpenAI(
                azure_deployment=settings.llm.gpt['4o']['model'],
                openai_api_version=settings.llm.gpt['4o']['api_version'],
                azure_endpoint=settings.llm.gpt['4o']['endpoint'],
                api_key=settings.llm.gpt['4o']['api_key'],
                temperature=0.3
            )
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
    
    async def planner_node(self, state) -> Dict[str, Any]:
        logger.info("开始创建初始计划")
        writer = get_stream_writer()
        
        plan_text = self.get_plan_text()
        writer({"msg_type": "plan", "plan_data": plan_text})
        logger.info(plan_text)
        plan_message = AIMessage(content=plan_text)
        logger.info("成功创建初始计划")
        
        plan_data = {
            "title": self.plan.get("title", ""),
            "step_list": self.plan.get("steps", [])
        }
        self.msg_list.append({"role": "assistant", "content": plan_text, 
                              "content_tag": "initial_plan", "plan_data": plan_data})
        return {
            "messages": state["messages"] + [plan_message]
        }
    
    async def coordinate_node(self, state) -> Command[Literal["planner_node", "final_report"]]:
        message_context = state["messages"]
        user_input = state["user_input"]
        system_prompt = COORDINATOR_PROMPT.format(user_input=user_input)
        messages = message_context + [SystemMessage(content=system_prompt)]
        decision = await self.llm.ainvoke(messages)
        logger.info(f"决策结果: {decision.content}")
        if decision.content == "workflow":
            return Command(goto="planner_node")
        elif decision.content == "report":
            return Command(goto="final_report")
        
    async def final_report(self, state) -> Dict[str, Any]:
        logger.info("总结报告")
        writer = get_stream_writer()
        iterations = state["iterations"]
        writer({"langgraph_step": iterations + 1, "langgraph_node": "final_report"})
        
        user_input = state["user_input"]
        messages = state["messages"]
        system_prompt = REPORT_PROMPT.format(user_input=user_input)
        system_message = SystemMessage(content=system_prompt)
        new_messgaes = messages + [system_message]
        # logger.debug(f"分子优化过程: {new_messgaes}")
        
        writer({"msg_type": "ai", "msg_tag": "start"})
        final_answer = await self.llm.ainvoke(new_messgaes)
        writer({"msg_type": "ai", "msg_tag": "stop"})
        
        logger.info(f"Final Report: {final_answer}")
        
        self.msg_list.append({"role": "assistant", "content": final_answer.content,
                              "step_index": iterations, "step_text": "总结报告"})
        return {
                "final_answer": final_answer, 
                "messgaes": messages + [final_answer],
                "iterations": iterations + 1
        }
        
    async def execute(self, initial_state: WorkflowState) -> AsyncGenerator[StreamEvent, None]:
        self.workflow = self._create_graph()
        node_map = self.plan["node_map"]
        
        yield StreamEvent(
            type=StreamEventType.START,
            data={"content_type": ContentType.CONTENT},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        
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
                    elif msg_type == 'plan':
                        plan_text = event_data.get("plan_data")
                        async for event in generate_plan_block(initial_state, plan_text):
                            yield event
                    continue
                
                message_chunk, message_metadata = cast(
                    tuple[BaseMessage, dict[str, any]], event_data
                )
                    
                if isinstance(message_chunk, AIMessageChunk):
                    langgraph_node = message_metadata["langgraph_node"]
                    if langgraph_node == "coordinate_node":
                        continue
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
                data={"content_type": ContentType.CONTENT, "content": f"分子工作流执行错误: {str(e)}"},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )
    