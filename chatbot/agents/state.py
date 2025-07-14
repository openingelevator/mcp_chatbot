from typing import TypedDict, Annotated, List, Dict, Any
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
    
# 定义简化的状态类型
class MoleculeWorkflowState(WorkflowState):
    user_input: str
    disease: str
    pdbs_with_requirements: List[Dict[str, Any]]
    pdbs_with_mols: List[Dict[str, Any]]
    step_index: int