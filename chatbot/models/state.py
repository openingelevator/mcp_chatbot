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
    
# 定义状态类型
class OPVWorkflowState(WorkflowState):
    user_input: str
    molecule_requirements: Dict[str, Any]
    similar_molecules: List[str]
    filtered_molecules: Dict[str, Any]
    predicted_properties: List[Dict[str, Any]]
    analysis_result: str
    final_result: Dict[str, Any]
    generated_molecules: List[str]  # 通过MolTransformer生成的分子
    edited_molecules: List[str]     # 编辑后的分子
    selected_molecules: List[Dict[str, Any]]  # 根据性质选择的分子
    optimized_molecules: List[Dict[str, Any]]  # 优化后的分子