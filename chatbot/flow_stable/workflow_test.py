from typing import AsyncGenerator, Any, Dict
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from chatbot.flow_stable.base import BaseStableFlow
from chatbot.flow_stable.disease2pdb import analyze_ligand_requirements_with_llm, analyze_pdbs_with_llm, retrieve_targets_from_disease
from chatbot.flow_stable.pdb2mol import optimize_molecules_for_pdbs
from chatbot.flow_stable.api_model import APIModel
from chatbot.agents.state import MoleculeWorkflowState as WorkflowState
from chatbot.agents.stream_event import StreamEvent, StreamEventType, ContentType
from datetime import datetime
from loguru import logger
from config.settings import settings
from langgraph.config import get_stream_writer

from utils.custom_writer import write_mix_data, write_text_data, write_tool_data


INIT_PLAN = {
        "title": "疾病分子优化",
        "description": "根据用户输入的疾病名称，推荐与疾病相关的PDB和配体要求，并生成并优化分子",
        "steps": ["抽取疾病名称", "获取与疾病相关的PDB和配体要求", "为PDB生成并优化分子", "总结报告"],
        "node_map": {
            "extract_disease": "抽取疾病名称",
            "get_pdbs_and_requirements": "获取与疾病相关的PDB和配体要求",
            "generate_and_optimize_molecules": "为PDB生成并优化分子",
            "final_report": "总结报告"
        }
}
SUBSTEP_TOOL_DATA = {
    "get_pdbs_and_requirements": [
        {"name": "retrieve_targets_from_disease", "desc": "获取疾病相关PDB编号"},
        {"name": "analyze_pdbs_with_llm", "desc": "获取简介并进行分析打分，提取评分前三的PDB信息"},
        {"name": "analyze_ligand_requirements_with_llm", "desc": "分析评分前三PDB的理想配体分子要求"}
    ],
    "generate_and_optimize_molecules": [
        {"name": "optimize_molecules_for_pdbs", "desc": "为PDB生成并优化分子"},
    ],
}
# 定义节点函数
async def extract_disease(state: WorkflowState) -> Dict[str, Any]:
    """从用户输入中提取疾病名称"""
    logger.info("从用户输入中提取疾病名称")
    writer = get_stream_writer()
    writer({"langgraph_step": 1, "langgraph_node": "extract_disease"})
    
    llm = APIModel()
    user_input = state["user_input"]
    
    prompt = f"""
    你是一个智能助手，用户会输入一句话，请你从中提取出疾病名称（只输出疾病名称本身，不要输出其他内容）。
    用户输入：{user_input}
    疾病名称：
    """
    disease = await llm.chat(prompt, temperature=0)
    writer(write_text_data(f"抽取到的疾病名称：{disease}"))
    logger.info(f"抽取到的疾病名称：{disease}")
    return {"disease": disease.strip()}


async def get_pdbs_and_requirements(state: WorkflowState) -> Dict[str, Any]:
    """获取与疾病相关的PDB和配体要求"""
    logger.info("获取与疾病相关的PDB和配体要求")
    writer = get_stream_writer()
    writer({"langgraph_step": 2, "langgraph_node": "get_pdbs_and_requirements"})
    SUBSTEP_TOOL = SUBSTEP_TOOL_DATA["get_pdbs_and_requirements"]
    
    disease = state["disease"]
    # 1. 获取疾病相关PDB编号
    writer(write_mix_data(SUBSTEP_TOOL[0]))
    pdb_ids = await retrieve_targets_from_disease(disease)
    writer(write_tool_data(SUBSTEP_TOOL[0], pdb_ids))
    
    if not isinstance(pdb_ids, list):
        logger.error("获取疾病相关PDB编号失败")
        return {"pdbs_with_requirements": []}
        
    # 2. 获取简介并大模型分析打分，选出前三
    writer(write_mix_data(SUBSTEP_TOOL[1]))
    top_pdbs = await analyze_pdbs_with_llm(pdb_ids, disease)
    writer(write_tool_data(SUBSTEP_TOOL[1], top_pdbs))
    
    # 3. 分析每个PDB的理想配体分子要求
    writer(write_mix_data(SUBSTEP_TOOL[2]))
    ligand_requirements = await analyze_ligand_requirements_with_llm(disease, top_pdbs)
    writer(write_tool_data(SUBSTEP_TOOL[2], ligand_requirements))
    
    pdbs_with_requirements = []
    for i, pdb_info in enumerate(top_pdbs):
        pdbs_with_requirements.append({
            'pdb_id': pdb_info['pdb_id'],
            'description': pdb_info['description'],
            'score': pdb_info['score'],
            'reason': pdb_info['reason'],
            'ligand_requirements': ligand_requirements[i]
        })        
    
    return {"pdbs_with_requirements": pdbs_with_requirements}


async def generate_and_optimize_molecules(state: WorkflowState) -> Dict[str, Any]:
    """为每个PDB生成并优化分子"""
    logger.info("为PDB生成并优化分子")
    writer = get_stream_writer()
    writer({"langgraph_step": 3, "langgraph_node": "generate_and_optimize_molecules"})
    SUBSTEP_TOOL = SUBSTEP_TOOL_DATA["generate_and_optimize_molecules"]
    
    disease = state["disease"]
    pdbs_with_requirements = state["pdbs_with_requirements"]
    
    writer(write_mix_data(SUBSTEP_TOOL[0]))
    pdbs_with_mols = await optimize_molecules_for_pdbs(pdbs_with_requirements, disease_name=disease)
    writer(write_tool_data(SUBSTEP_TOOL[0], pdbs_with_mols))
    
    return {"pdbs_with_mols": pdbs_with_mols}
    
async def final_report(state: WorkflowState) -> Dict[str, Any]:
    logger.info("总结报告")
    writer = get_stream_writer()
    writer({"langgraph_step": 4, "langgraph_node": "final_report"})
    
    user_input = state["user_input"]
    disease = state["disease"]
    pdbs_with_requirements = state["pdbs_with_requirements"]
    pdbs_with_mols = state["pdbs_with_mols"]
    prompt = f"""
    你是一个化学分子任务助手，你的任务是根据用户输入、推荐的PDB和配体要求，总结上述的分子优化过程，形成一个研究报告。
    用户输入：{user_input}
    疾病名称：{disease}
    推荐的PDB和配体要求：{pdbs_with_requirements}
    优化的分子：{pdbs_with_mols}   
    """
    llm = AzureChatOpenAI(
            azure_deployment=settings.llm.gpt['4o']['model'],
            openai_api_version=settings.llm.gpt['4o']['api_version'],
            azure_endpoint=settings.llm.gpt['4o']['endpoint'],
            api_key=settings.llm.gpt['4o']['api_key'],
            temperature=0.3
        )
    
    writer({"msg_type": "ai", "msg_tag": "start"})
    final_answer = await llm.ainvoke(prompt)
    writer({"msg_type": "ai", "msg_tag": "stop"})
    
    logger.info(f"Final Report: {final_answer}")
    return {"final_answer": final_answer}


class SimpleDisease2MolWorkflow(BaseStableFlow):
    def __init__(self):
        super().__init__(INIT_PLAN)
       
    def create_simple_workflow_graph(self):
        # 创建图
        graph = StateGraph(WorkflowState)
        
        # 添加前三个节点
        graph.add_node("extract_disease", extract_disease)
        graph.add_node("get_pdbs_and_requirements", get_pdbs_and_requirements)
        graph.add_node("generate_and_optimize_molecules", generate_and_optimize_molecules)
        graph.add_node("final_report", final_report)
        
        # 设置边
        graph.add_edge("extract_disease", "get_pdbs_and_requirements")
        graph.add_edge("get_pdbs_and_requirements", "generate_and_optimize_molecules")
        graph.add_edge("generate_and_optimize_molecules", "final_report")
        graph.add_edge("final_report", END)
        
        # 设置入口
        graph.set_entry_point("extract_disease")
        
        return graph.compile()
    def _create_graph(self) -> StateGraph:
        workflow = self.create_simple_workflow_graph()
        return workflow
    
    
    
    
            
        
