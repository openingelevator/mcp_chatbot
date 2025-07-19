import json
from datetime import datetime
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Union, AsyncGenerator

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage, BaseMessage

from chatbot.flow.base import BaseFlow
from loguru import logger
from chatbot.tools.planning import PlanningTool
from langchain_openai import AzureChatOpenAI
from config.settings import settings
from chatbot.agents.execute_agent import PlanExecuteAgent
from chatbot.agents.state import AgentState, WorkflowState
from chatbot.agents.stream_event import StreamEvent, StreamEventType, ContentType
from utils.message_converter import convert_langchain_to_response


class PlanStepStatus(str, Enum):
    """Enum class defining possible statuses of a plan step"""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"

    @classmethod
    def get_all_statuses(cls) -> list[str]:
        """Return a list of all possible step status values"""
        return [status.value for status in cls]

    @classmethod
    def get_active_statuses(cls) -> list[str]:
        """Return a list of values representing active statuses (not started or in progress)"""
        return [cls.NOT_STARTED.value, cls.IN_PROGRESS.value]

    @classmethod
    def get_status_marks(cls) -> Dict[str, str]:
        """Return a mapping of statuses to their marker symbols"""
        return {
            cls.COMPLETED.value: "[✓]",
            cls.IN_PROGRESS.value: "[→]",
            cls.BLOCKED.value: "[!]",
            cls.NOT_STARTED.value: "[ ]",
        }


class PlanningFlow(BaseFlow):
    """A flow that manages planning and execution of tasks using agents."""
    llm: Optional[AzureChatOpenAI] = None
    planning_tool: Optional[PlanningTool] = None
    execute_agent: Optional[PlanExecuteAgent] = None
    executor_keys: List[str] = []
    active_plan_id: str = ""
    current_step_index: Optional[int] = None
    llm_with_planning_tool: Optional[AzureChatOpenAI] = None
    msg_list: List[BaseMessage] = []

    def __init__(
        self, **data
    ):
        logger.debug("初始化 PlanningFlow")
        
        # Set executor keys before super().__init__
        if "executors" in data:
            data["executor_keys"] = data.pop("executors")

        # Set plan ID if provided
        if "plan_id" in data:
            data["active_plan_id"] = data.pop("plan_id")

        # Initialize the planning tool if not provided
        if "planning_tool" not in data:
            planning_tool = PlanningTool()
            data["planning_tool"] = planning_tool
        
        # Prepare execute_agent for agents dictionary
        execute_agent = PlanExecuteAgent()
        data["agents"] = {
            "execute_agent": execute_agent
        }
        
        # Call parent's init with the processed data
        super().__init__(**data)
        
        # 在super().__init__之后设置其他属性
        self.llm = AzureChatOpenAI(
            azure_deployment=settings.llm.gpt['4o']['model'],
            openai_api_version=settings.llm.gpt['4o']['api_version'],
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
            temperature=0.3,
            streaming=True
        )
        self.planning_tool = planning_tool
        self.execute_agent = self.agents.get("execute_agent")
        self.executor_keys = data.get("executor_keys", list())
        self.active_plan_id = data.get("active_plan_id", f"plan_{int(time.time())}")
        self.current_step_index = None
        self.llm_with_planning_tool = None
        self.msg_list = []
        
        logger.debug(f"创建新计划ID: {self.active_plan_id}")

        # Set executor_keys to all agent keys if not specified
        if not self.executor_keys:
            self.executor_keys = list(self.agents.keys())

    async def initialize(self):
        logger.info("初始化 PlanningFlow")
        await self.execute_agent.initialize()
        logger.info(f"planning_tool: {self.planning_tool.to_param()}")
        available_tools = self.execute_agent.get_available_tools()
        available_tools.add_tools(self.planning_tool)
        self.llm_with_planning_tool = self.llm.bind_tools(available_tools.to_params())
        logger.debug(f"已绑定{len(available_tools.tools)}个工具到 规划LLM")
        logger.info("PlanningFlow 初始化完成")

    def get_msg_list(self) -> List[Any]:
        return self.msg_list
    
    def get_executor(self, step_type: Optional[str] = None) -> PlanExecuteAgent:
        """
        Get an appropriate executor agent for the current step.
        Can be extended to select agents based on step type/requirements.
        """
        # If step type is provided and matches an agent key, use that agent
        if step_type and step_type in self.agents:
            return self.agents[step_type]

        # Otherwise use the first available executor or fall back to primary agent
        for key in self.executor_keys:
            if key in self.agents:
                return self.agents[key]

        # Fallback to primary agent
        return self.primary_agent

    async def execute(self, initial_state: WorkflowState) -> AsyncGenerator[StreamEvent, None]:
        """Execute the planning flow with agents."""
        logger.info("开始执行 PlanningFlow")
        yield StreamEvent(
            type=StreamEventType.START,
            data={"content_type": ContentType.CONTENT},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        last_message = initial_state["messages"][-1]
        logger.debug(f"last_message: {last_message}")
        self.msg_list.append(last_message)
        input_text = ""
        if isinstance(last_message, HumanMessage):
            if isinstance(last_message.content, str):
                input_text = last_message.content
            elif isinstance(last_message.content, list):
                input_text = json.dumps(last_message.content)
        
        message_context = initial_state["messages"]
        message_context = message_context[:-1] if len(message_context) > 1 else []
        self.execute_agent.set_graph_state(initial_state)
        try:
            if not self.primary_agent:
                raise ValueError("No primary agent available")

            # Create initial plan if input provided
            if input_text:
                logger.info("创建初始计划")
                yield StreamEvent(
                    type=StreamEventType.CONTENT_BLOCK_START,
                    data={"content_type": ContentType.PLAN, "content": "开始创建初始计划"},
                    session_id=initial_state["session_id"],
                    timestamp=datetime.now().isoformat()
                )
                await self._create_initial_plan(input_text, message_context)
                plan_text = await self._get_response_plan_text()
                yield StreamEvent(
                    type=StreamEventType.CONTENT_BLOCK_DELTA,
                    data={"content_type": ContentType.PLAN_CREATE, "content":plan_text},
                    session_id=initial_state["session_id"],
                    timestamp=datetime.now().isoformat()
                )
                
                plan_data = self.planning_tool.plans[self.active_plan_id]
                meta_plan_data = {
                    "plan_id": plan_data.get("plan_id", ""),
                    "title": plan_data.get("title", "Untitled Plan"),
                    "step_list": plan_data.get("steps", [])
                }
                self.msg_list.append(AIMessage(content=plan_text, 
                                                additional_kwargs={"content_tag": "initial_plan",
                                                                    "plan_data": meta_plan_data}))
                # Verify plan was created successfully
                if self.active_plan_id not in self.planning_tool.plans:
                    logger.error(
                        f"计划创建失败。计划ID {self.active_plan_id} 未在规划工具中找到。"
                    )
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        data={"content_type": ContentType.CONTENT, "error": f"Failed to create plan for: {input_text}"},
                        session_id=initial_state["session_id"],
                        timestamp=datetime.now().isoformat()
                    )
                    return
                yield StreamEvent(
                    type=StreamEventType.CONTENT_BLOCK_STOP,
                    data={"content_type": ContentType.PLAN, "content": "成功创建初始计划"},
                    session_id=initial_state["session_id"],
                    timestamp=datetime.now().isoformat()
                )
                logger.info(f"成功创建计划: {self.active_plan_id}")

            step_count = 0
            step_index = 0
            logger.info("开始执行计划步骤")
            self.msg_list = convert_langchain_to_response(self.msg_list)
            while True:
                # Get current step to execute
                logger.debug(f"获取当前步骤信息 (迭代 {step_count})")
                self.current_step_index, step_info = await self._get_current_step_info()
                if self.current_step_index is None:
                    logger.info("没有更多步骤或计划已完成，结束执行")
                    break
                
                logger.info(f"执行步骤 {self.current_step_index}: {step_info.get('text', 'Unknown step')}")
                self.execute_agent.state = AgentState.RUNNING
                executor = self.execute_agent

                async for event in self._execute_step(executor, 
                                                       step_info, 
                                                       input_text, 
                                                       message_context, 
                                                       step_index, 
                                                       initial_state["session_id"]):
                    yield event
                if step_count == 0:
                    message_context_len = len(message_context) + 1
                else:
                    message_context_len = len(message_context)
                update_message_context = executor.get_graph_state()["messages"]
                save_msg_list = [msg for msg in  update_message_context[message_context_len:] if msg.type != "system"]
                save_msg_list = convert_langchain_to_response(save_msg_list)
                for msg in save_msg_list:
                    msg["step_index"] = step_count
                    msg["step_text"] = step_info.get("text", f"Step {step_count}")
                    self.msg_list.append(msg)
                message_context = update_message_context
                step_index = executor.get_graph_state()["iterations"] 
                # Check if agent wants to terminate
                # if hasattr(executor, "state") and executor.state == AgentState.FINISHED:
                #     logger.info(f"执行器状态为 FINISHED，终止执行")
                #     executor.state = AgentState.IDLE
                #     break
                
                step_count += 1
                logger.debug(f"完成步骤迭代 {step_count}")
            
            yield StreamEvent(
                        type=StreamEventType.COMPLETE,
                        data={"content_type": ContentType.CONTENT},
                        session_id=initial_state["session_id"],
                        timestamp=datetime.now().isoformat()
                    )
            logger.info("PlanningFlow 执行完成")
        except Exception as e:
            logger.error(f"PlanningFlow 执行错误: {str(e)}", exc_info=True)
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"content_type": ContentType.CONTENT, "error": str(e)},
                session_id=initial_state["session_id"],
                timestamp=datetime.now().isoformat()
            )

    async def _create_initial_plan(self, request: str, message_context: List[BaseMessage]) -> None:
        """Create an initial plan based on the request using the flow's LLM and PlanningTool."""
        logger.info(f"创建初始计划，ID: {self.active_plan_id}")
        
        system_message_content = [
            "你是一个规划助手。请创建一个简洁、可操作的计划，并包含明确的步骤。",
            "请专注于关键里程碑，而不是详细的子步骤。",
            "请优化清晰度和效率。"
        ]
        system_message_content = "\n".join(system_message_content)

        system_message = SystemMessage(content=system_message_content)

        user_message = HumanMessage(content=
            f"使用planning工具创建一个合理的计划，并包含明确的步骤来完成任务: {request}，备注：1. 使用中文描述计划 2. 规划时请合理利用历史上下文信息"
        )

        messages = message_context +[system_message, user_message] 
        # Call LLM with PlanningTool
        response = await self.llm_with_planning_tool.ainvoke(messages)
        logger.debug(f"LLM 响应类型: {response}")
        # Process tool calls if present
        tool_calls = response.additional_kwargs.get("tool_calls")
        if tool_calls:
            for tool_call in tool_calls:
                tool_name = tool_call["function"]["name"]
                
                if tool_name == "planning":
                    logger.info("处理规划工具调用")
                    # Parse the arguments
                    tool_args = json.loads(tool_call["function"]["arguments"])
                    if isinstance(tool_args, str):
                        try:
                            tool_args = json.loads(tool_args)
                        except json.JSONDecodeError:
                            logger.error(f"Failed to parse tool arguments: {tool_args}")
                            continue

                    # Ensure plan_id is set correctly and execute the tool
                    tool_args["plan_id"] = self.active_plan_id

                    # Execute the tool via ToolCollection instead of directly
                    result = await self.planning_tool.execute(**tool_args)
                    
                    logger.info(f"计划创建结果: {str(result)}")
                    return

        # If execution reached here, create a default plan
        logger.warning("创建默认计划")

        # Create default plan using the ToolCollection
        await self.planning_tool.execute(
            **{
                "command": "create",
                "plan_id": self.active_plan_id,
                "title": f"默认计划",
                "steps": ["分析请求", "执行任务", "验证结果"],
            }
        )
        logger.info("默认计划创建完成")

    async def _get_current_step_info(self) -> tuple[Optional[int], Optional[dict]]:
        """
        Parse the current plan to identify the first non-completed step's index and info.
        Returns (None, None) if no active step is found.
        """
        if (
            not self.active_plan_id
            or self.active_plan_id not in self.planning_tool.plans
        ):
            logger.error(f"Plan with ID {self.active_plan_id} not found")
            return None, None

        try:
            # Direct access to plan data from planning tool storage
            plan_data = self.planning_tool.plans[self.active_plan_id]
            steps = plan_data.get("steps", [])
            step_statuses = plan_data.get("step_statuses", [])

            # Find first non-completed step
            for i, step in enumerate(steps):
                if i >= len(step_statuses):
                    status = PlanStepStatus.NOT_STARTED.value
                else:
                    status = step_statuses[i]

                if status in PlanStepStatus.get_active_statuses():
                    # Extract step type/category if available
                    step_info = {"text": step}

                    # Try to extract step type from the text (e.g., [SEARCH] or [CODE])
                    # import re

                    # type_match = re.search(r"\[([A-Z_]+)\]", step)
                    # if type_match:
                    #     step_info["type"] = type_match.group(1).lower()

                    # Mark current step as in_progress
                    try:
                        await self.planning_tool.execute(
                            command="mark_step",
                            plan_id=self.active_plan_id,
                            step_index=i,
                            step_status=PlanStepStatus.IN_PROGRESS.value,
                        )
                    except Exception as e:
                        logger.warning(f"将步骤标记为进行中时出错: {e}")
                        # Update step status directly if needed
                        if i < len(step_statuses):
                            step_statuses[i] = PlanStepStatus.IN_PROGRESS.value
                            logger.debug(f"直接更新步骤 {i} 状态为进行中")
                        else:
                            while len(step_statuses) < i:
                                step_statuses.append(PlanStepStatus.NOT_STARTED.value)
                            step_statuses.append(PlanStepStatus.IN_PROGRESS.value)
                            logger.debug(f"扩展状态列表并设置步骤 {i} 为进行中")

                        plan_data["step_statuses"] = step_statuses

                    return i, step_info

            return None, None  # No active step found

        except Exception as e:
            logger.warning(f"查找当前步骤索引时出错: {e}", exc_info=True)
            return None, None

    async def _execute_step(self, executor: PlanExecuteAgent, 
                            step_info: dict, 
                            request: str, 
                            message_context: List[BaseMessage], 
                            step_index: int,
                            session_id: str) -> AsyncGenerator[StreamEvent, None]:
        """Execute the current step with the specified agent using agent.run()."""
        logger.info(f"执行步骤 {self.current_step_index}")
        # Prepare context for the agent with current plan status
        plan_status = await self._get_plan_text()
        step_text = step_info.get("text", f"Step {self.current_step_index}")
        logger.debug(f"步骤文本: {step_text}")

        # Create a prompt for the agent to execute the current step
        step_prompt = f"""
        用户请求:
        {request}
        
        当前计划状态:
        {plan_status}

        你的当前任务:
        你正在执行步骤 {self.current_step_index}: "{step_text}"

        请使用适当的工具执行当前步骤。当你完成时，提供你完成的总结。
        """

        # Use agent.run() to execute the step
        try:
            messages = message_context + [SystemMessage(content=step_prompt)]
            async for event in executor.run(WorkflowState(messages=messages, session_id=session_id, iterations=step_index), step_text, self.current_step_index):
                yield event
            # Mark the step as completed after successful execution
            await self._mark_step_completed()
            if executor.state == AgentState.FINISHED:
                executor.state = AgentState.IDLE

        except Exception as e:
            logger.error(f"Error executing step {self.current_step_index}: {e}")
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"content_type": ContentType.CONTENT, "error": str(e)},
                session_id=session_id,
                timestamp=datetime.now().isoformat()
            )

    async def _mark_step_completed(self) -> None:
        """Mark the current step as completed."""
        if self.current_step_index is None:
            return

        try:
            # Mark the step as completed
            await self.planning_tool.execute(
                command="mark_step",
                plan_id=self.active_plan_id,
                step_index=self.current_step_index,
                step_status=PlanStepStatus.COMPLETED.value,
            )
            logger.info(
                f"已将步骤 {self.current_step_index} 标记为已完成，计划 {self.active_plan_id}"
            )
        except Exception as e:
            logger.warning(f"更新计划状态失败: {e}")
            # Update step status directly in planning tool storage
            if self.active_plan_id in self.planning_tool.plans:
                plan_data = self.planning_tool.plans[self.active_plan_id]
                step_statuses = plan_data.get("step_statuses", [])

                # Ensure the step_statuses list is long enough
                while len(step_statuses) <= self.current_step_index:
                    step_statuses.append(PlanStepStatus.NOT_STARTED.value)

                # Update the status
                step_statuses[self.current_step_index] = PlanStepStatus.COMPLETED.value
                plan_data["step_statuses"] = step_statuses

    async def _get_plan_text(self) -> str:
        """Get the current plan as formatted text."""
        try:
            result = await self.planning_tool.execute(
                command="get", plan_id=self.active_plan_id
            )
            return result.output if hasattr(result, "output") else str(result)
        except Exception as e:
            logger.error(f"获取计划时出错: {e}")
            return self._generate_plan_text_from_storage()
        
    async def _get_response_plan_text(self) -> str:
        if not self.active_plan_id:
            return ""
        plan_data = self.planning_tool.plans.get(self.active_plan_id)
        
        if not plan_data:
            return ""
        plan_title = plan_data.get("title", "Untitled Plan")
        response_plan_text = f"已创建规划: {plan_title}\n 步骤: \n"
        steps = plan_data.get("steps", [])
        for i, step in enumerate(steps):
            response_plan_text += f"{i+1}. {step}\n"
       
        return response_plan_text

    def _generate_plan_text_from_storage(self) -> str:
        """Generate plan text directly from storage if the planning tool fails."""
        try:
            if self.active_plan_id not in self.planning_tool.plans:
                return f"Error: Plan with ID {self.active_plan_id} not found"

            plan_data = self.planning_tool.plans[self.active_plan_id]
            title = plan_data.get("title", "Untitled Plan")
            steps = plan_data.get("steps", [])
            step_statuses = plan_data.get("step_statuses", [])
            step_notes = plan_data.get("step_notes", [])

            # Ensure step_statuses and step_notes match the number of steps
            while len(step_statuses) < len(steps):
                step_statuses.append(PlanStepStatus.NOT_STARTED.value)
            while len(step_notes) < len(steps):
                step_notes.append("")

            # Count steps by status
            status_counts = {status: 0 for status in PlanStepStatus.get_all_statuses()}

            for status in step_statuses:
                if status in status_counts:
                    status_counts[status] += 1

            completed = status_counts[PlanStepStatus.COMPLETED.value]
            total = len(steps)
            progress = (completed / total) * 100 if total > 0 else 0

            plan_text = f"Plan: {title} (ID: {self.active_plan_id})\n"
            plan_text += "=" * len(plan_text) + "\n\n"

            plan_text += (
                f"Progress: {completed}/{total} steps completed ({progress:.1f}%)\n"
            )
            plan_text += f"Status: {status_counts[PlanStepStatus.COMPLETED.value]} completed, {status_counts[PlanStepStatus.IN_PROGRESS.value]} in progress, "
            plan_text += f"{status_counts[PlanStepStatus.BLOCKED.value]} blocked, {status_counts[PlanStepStatus.NOT_STARTED.value]} not started\n\n"
            plan_text += "Steps:\n"

            status_marks = PlanStepStatus.get_status_marks()

            for i, (step, status, notes) in enumerate(
                zip(steps, step_statuses, step_notes)
            ):
                # Use status marks to indicate step status
                status_mark = status_marks.get(
                    status, status_marks[PlanStepStatus.NOT_STARTED.value]
                )

                plan_text += f"{i}. {status_mark} {step}\n"
                if notes:
                    plan_text += f"   Notes: {notes}\n"

            return plan_text
        except Exception as e:
            logger.error(f"Error generating plan text from storage: {e}")
            return f"Error: Unable to retrieve plan with ID {self.active_plan_id}"

    async def _finalize_plan(self) -> str:
        """Finalize the plan and provide a summary using the flow's LLM directly."""
        plan_text = await self._get_plan_text()

        # Create a summary using the flow's LLM directly
        try:
            system_message = SystemMessage(
                "你是一个规划助手。你的任务是总结完成的计划。"
            )

            user_message = HumanMessage(
                f"计划已经完成。以下是最终计划状态:\n\n{plan_text}\n\n请提供你完成的总结和任何最终的思考。"
            )

            response = await self.llm.ainvoke([system_message, user_message])
            self.msg_list.append(AIMessage(content=response.content))
            return f"Plan completed:\n\n{response}"
        except Exception as e:
            logger.error(f"Error finalizing plan with LLM: {e}")

            # Fallback to using an agent for the summary
            try:
                agent = self.primary_agent
                summary_prompt = f"""
                计划已经完成。以下是最终计划状态:

                {plan_text}

                请提供你完成的总结和任何最终的思考。
                """
                summary = await agent.run(summary_prompt)
                self.msg_list.append(AIMessage(content=summary))
                return f"Plan completed:\n\n{summary}"
            except Exception as e2:
                logger.error(f"使用代理完成计划时出错: {e2}", exc_info=True)
                return "Plan completed. Error generating summary."
