from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
from enum import Enum


# 定义状态类型
class WorkflowState(TypedDict):
    messages: Annotated[List[BaseMessage], "对话历史"]
    iterations: Annotated[int, "迭代次数"]
    session_id: Annotated[str, "会话ID"]
    

class AgentState(str, Enum):
    """Agent execution states"""
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"
    ERROR = "ERROR"
    