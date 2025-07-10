import asyncio
from typing import AsyncGenerator, Any
from langgraph.graph import StateGraph, END
from chatbot.flow_stable.disease2pdb import analyze_ligand_requirements_with_llm_stream, analyze_pdbs_with_llm_stream, retrieve_targets_from_disease
from chatbot.flow_stable.pdb2mol import optimize_molecules_for_pdbs
from chatbot.flow_stable.api_model import APIModel
from chatbot.agents.state import MoleculeWorkflowState as WorkflowState

# 定义节点函数
async def extract_disease(state: WorkflowState) -> AsyncGenerator[WorkflowState,None]:
    """从用户输入中提取疾病名称"""
    llm = APIModel()
    user_input = state["user_input"]
    
    prompt = f"""
    你是一个智能助手，用户会输入一句话，请你从中提取出疾病名称（只输出疾病名称本身，不要输出其他内容）。
    用户输入：{user_input}
    疾病名称：
    """
    disease = ""
    async for chunk in llm.chat_stream(prompt, temperature=0):
        if chunk:
            disease += chunk
            print(chunk, flush=True, end="")
    print(f"抽取到的疾病名称：{disease}")
    print("\n") 
    yield {"disease": disease.strip()}


async def get_pdbs_and_requirements(state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
    """
    获取与疾病相关的PDB和配体要求
    综合流程：
    1. 获取疾病相关PDB编号
    2. 获取简介并大模型分析打分，选出前三
    3. 分析每个PDB的理想配体分子要求
    4. 返回结果
    """
    disease = state["disease"]
    print("获取与疾病相关的PDB和配体要求")
    print("获取疾病相关PDB编号")
    pdb_ids = await retrieve_targets_from_disease(disease)
    print("已获取到的pdb_ids", pdb_ids)
    if not isinstance(pdb_ids, list):
        yield pdb_ids  # 错误信息
        return
    
    print("获取简介并大模型分析打分")
    top_pdbs = []
    async for chunk in analyze_pdbs_with_llm_stream(pdb_ids, disease):
        if isinstance(chunk, str):
            print(chunk, flush=True, end="")
        else:
            if chunk.get("status") == "final":
                top_pdbs = chunk.get("top_results", [])
    
    print("分析每个PDB的理想配体分子要求")
    ligand_requirements = []
    async for chunk in analyze_ligand_requirements_with_llm_stream(disease, top_pdbs):
        if isinstance(chunk, str):
            print(chunk, flush=True, end="")
        else:
            if chunk.get("status") == "final":
                ligand_requirements = chunk.get("all_results", [])
    
    pdbs_with_requirements = []
    for i, pdb_info in enumerate(top_pdbs):
        pdbs_with_requirements.append({
            'pdb_id': pdb_info['pdb_id'],
            'description': pdb_info['description'],
            'score': pdb_info['score'],
            'reason': pdb_info['reason'],
            'ligand_requirements': ligand_requirements[i]
        })        
    print("\n")  # 添加换行符以增加可读性
    
    yield {"pdbs_with_requirements": pdbs_with_requirements}

async def final_answer(state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
    user_input = state["user_input"]
    disease = state["disease"]
    pdbs_with_requirements = state["pdbs_with_requirements"]
    
    prompt = f"""
    你是一个智能助手，你的任务是根据用户输入以及推荐的PDB和配体要求，总结给出最终的答案。
    用户输入：{user_input}
    疾病名称：{disease}
    推荐的PDB和配体要求：{pdbs_with_requirements}
    """
    llm = APIModel()
    async for chunk in llm.chat_stream(prompt, temperature=0):
        if chunk:
            print(chunk, flush=True, end="")

# async def generate_and_optimize_molecules(state: WorkflowState) -> WorkflowState:
#     """为每个PDB生成并优化分子"""
#     disease = state["disease"]
#     pdbs_with_requirements = state["pdbs_with_requirements"]
    
#     pdbs_with_mols = await optimize_molecules_for_pdbs(pdbs_with_requirements, disease_name=disease)
#     print(f"分子生成与优化完成，共处理了{len(pdbs_with_mols)}个PDB")
    
#     # 输出pdbs_with_mols里的字段内容
#     print("生成的分子信息如下：")
#     for pdb_info in pdbs_with_mols:
#         print(f"==============================")
#         print(f"PDB ID: {pdb_info['pdb_id']}")
#         for molecule in pdb_info['molecules']:
#             print(f"原始分子: {molecule['original']}")
#             print(f"优化分子: {molecule['optimized']}")
#             print(f"理由: {molecule.get('reason', '无理由')}")
#             print(f"------------------------------")
#         print(f"==============================\n")
    
#     return {"pdbs_with_mols": pdbs_with_mols}

def create_simple_workflow_graph():
    # 创建图
    graph = StateGraph(WorkflowState)
    
    # 添加前三个节点
    graph.add_node("extract_disease", extract_disease)
    graph.add_node("get_pdbs_and_requirements", get_pdbs_and_requirements)
    graph.add_node("final_answer", final_answer)
    # graph.add_node("generate_and_optimize_molecules", generate_and_optimize_molecules)
    
    # 设置边
    graph.add_edge("extract_disease", "get_pdbs_and_requirements")
    # graph.add_edge("get_pdbs_and_requirements", "generate_and_optimize_molecules")
    # graph.add_edge("generate_and_optimize_molecules", END)
    graph.add_edge("get_pdbs_and_requirements", "final_answer")
    graph.add_edge("final_answer", END)
    
    # 设置入口
    graph.set_entry_point("extract_disease")
    
    return graph.compile()

class SimpleDisease2MolWorkflow:
    def __init__(self):
        self.workflow = create_simple_workflow_graph()
        
    async def run(self, initial_state: WorkflowState) -> AsyncGenerator[Any, None]:
        """运行简化版工作流"""
        
        # 运行工作流
        async for event in self.workflow.astream_events(initial_state,  version="v1"):
            node_type = event.get("event") 
            if node_type == "on_chain_stream":
                chunk = event['data']['chunk']
                yield chunk
            
        
