import asyncio
from typing import AsyncGenerator, Any
from langgraph.graph import StateGraph, END
from chatbot.flow_stable.disease2pdb import analyze_ligand_requirements_with_llm, analyze_pdbs_with_llm, retrieve_targets_from_disease
from chatbot.flow_stable.pdb2mol import optimize_molecules_for_pdbs
from chatbot.flow_stable.api_model import APIModel
from chatbot.agents.state import MoleculeWorkflowState as WorkflowState
from chatbot.agents.stream_event import StreamEvent, StreamEventType, ContentType
from datetime import datetime
from loguru import logger
import json

async def generate_content_block(state: WorkflowState, text_content: str = None, tool_content: dict = None) -> AsyncGenerator[StreamEvent, None]:
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_START,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    if text_content:
        yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_DELTA,
            data={"index": state["iterations"], "content_type": ContentType.TEXT_DELTA, "content": text_content},
            session_id=state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        
    if tool_content:
        yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_DELTA,
            data={"index": state["iterations"], "content_type": ContentType.INPUT_JSON_DELTA, 
                  "tool_name": tool_content.get("name", ""),
                  "tool_id": tool_content.get("tool_call_id", ""),
                  "input_json": json.dumps(tool_content.get("input_json", ""), ensure_ascii=False)},
            session_id=state["session_id"],
            timestamp=datetime.now().isoformat()
        )
    yield StreamEvent(  
        type=StreamEventType.CONTENT_BLOCK_STOP,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )

async def generate_tool_block(state: WorkflowState, tool_name: str, tool_result: Any, tool_call_id: str) -> AsyncGenerator[StreamEvent, None]:
    yield StreamEvent(
        type=StreamEventType.TOOL_START,
        data={"index": state["iterations"], "content_type": ContentType.TOOL},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield StreamEvent(
        type=StreamEventType.TOOL_RESULT,
        data={"index": state["iterations"], 
              "content_type": ContentType.TOOL_CALL, 
              "tool_result": {
                "name": tool_name,
                "tool_call_id": tool_call_id,
                "content": tool_result
            }},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield StreamEvent(
        type=StreamEventType.TOOL_END,
        data={"index": state["iterations"], "content_type": ContentType.TOOL},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )

# 定义节点函数
async def extract_disease(state: WorkflowState) -> AsyncGenerator[WorkflowState,None]:
    """从用户输入中提取疾病名称"""
    yield StreamEvent(
        type=StreamEventType.STEP_START,
        data={"content_type": ContentType.STEP, "step_index": 0, "content": "抽取疾病名称"},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    llm = APIModel()
    user_input = state["user_input"]
    
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_START,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    prompt = f"""
    你是一个智能助手，用户会输入一句话，请你从中提取出疾病名称（只输出疾病名称本身，不要输出其他内容）。
    用户输入：{user_input}
    疾病名称：
    """
    disease = ""
    async for chunk in llm.chat_stream(prompt, temperature=0):
        if chunk:
            disease += chunk
    logger.info(f"抽取到的疾病名称：{disease}")
    
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_DELTA,
        data={"index": state["iterations"], "content_type": ContentType.TEXT_DELTA, "content": disease},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_STOP,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    yield StreamEvent(
        type=StreamEventType.STEP_END,
        data={"content_type": ContentType.STEP, "step_index": 0},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield {"disease": disease.strip(), "iterations": state["iterations"] + 1}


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
    logger.info("获取与疾病相关的PDB和配体要求")
    yield StreamEvent(
        type=StreamEventType.STEP_START,
        data={"content_type": ContentType.STEP, "step_index": 1, "content": "获取与疾病相关的PDB和配体要求"},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    logger.info("获取疾病相关PDB编号")
    async for event in generate_content_block(state, text_content="获取疾病相关PDB编号", tool_content={"name": "retrieve_targets_from_disease", 
                                                      "tool_call_id": "call_retrieve_targets_from_disease",
                                                      "input_json": {"disease": disease}}):
        yield event
    state["iterations"] += 1
    
    pdb_ids = await retrieve_targets_from_disease(disease)
    logger.info("已获取到的pdb_ids", pdb_ids)
    
    async for event in generate_tool_block(state, "retrieve_targets_from_disease", 
                                           pdb_ids, "call_retrieve_targets_from_disease"):
        yield event
    
    state["iterations"] += 1
    if not isinstance(pdb_ids, list):
        yield pdb_ids  # 错误信息
        return
    logger.info("获取疾病相关PDB编号完成")
    
    logger.info("获取简介并大模型分析打分")
    async for event in generate_content_block(state, text_content="获取简介并大模型分析打分", tool_content={"name": "analyze_pdbs_with_llm", 
                                                      "tool_call_id": "call_analyze_pdbs_with_llm",
                                                      "input_json": {"pdb_ids": pdb_ids, "disease": disease}}):
        yield event
    
    state["iterations"] += 1
    top_pdbs = []
    all_pdb_infos = []
    async for chunk in analyze_pdbs_with_llm(pdb_ids, disease):
        if chunk.get("status") == "final":
            top_pdbs = chunk.get("top_results", [])
            all_pdb_infos = chunk.get("all_results", [])
    
    async for event in generate_tool_block(state, "analyze_pdbs_with_llm", 
                                           all_pdb_infos, "call_analyze_pdbs_with_llm"):
        yield event
    
    state["iterations"] += 1
    logger.info("获取简介并大模型分析打分完成")
    
    logger.info("分析评分前三PDB的理想配体分子要求")
    async for event in generate_content_block(state, text_content="分析每个PDB的理想配体分子要求", tool_content={"name": "analyze_ligand_requirements_with_llm", 
                                                      "tool_call_id": "call_analyze_ligand_requirements_with_llm",
                                                      "input_json": {"disease": disease, "top_pdbs": top_pdbs}}):
        yield event
    
    state["iterations"] += 1
    ligand_requirements = []
    async for chunk in analyze_ligand_requirements_with_llm(disease, top_pdbs):
        if chunk.get("status") == "final":
            ligand_requirements = chunk.get("all_results", [])
    
    async for event in generate_tool_block(state, "analyze_ligand_requirements_with_llm", 
                                           ligand_requirements, "call_analyze_ligand_requirements_with_llm"):
        yield event
    
    state["iterations"] += 1
    logger.info("分析评分前三PDB的理想配体分子要求完成")
    
    pdbs_with_requirements = []
    for i, pdb_info in enumerate(top_pdbs):
        pdbs_with_requirements.append({
            'pdb_id': pdb_info['pdb_id'],
            'description': pdb_info['description'],
            'score': pdb_info['score'],
            'reason': pdb_info['reason'],
            'ligand_requirements': ligand_requirements[i]
        })        
    logger.info("获取与疾病相关的PDB和配体要求完成")
    
    yield {"pdbs_with_requirements": pdbs_with_requirements, "iterations": state["iterations"]}


async def generate_and_optimize_molecules(state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
    """为每个PDB生成并优化分子"""
    yield StreamEvent(
        type=StreamEventType.STEP_START,
        data={"content_type": ContentType.STEP, "step_index": 2, "content": "为PDB生成并优化分子"},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    logger.info("为PDB生成并优化分子")
    disease = state["disease"]
    pdbs_with_requirements = state["pdbs_with_requirements"]
    pdbs_with_mols = []
    
    async for event in generate_content_block(state, tool_content={"name": "optimize_molecules_for_pdbs", 
                                                      "tool_call_id": "call_optimize_molecules_for_pdbs",
                                                      "input_json": {"pdbs_with_requirements": pdbs_with_requirements, "disease_name": disease}}):
        yield event
    
    state["iterations"] += 1
    yield StreamEvent(
        type=StreamEventType.TOOL_START,
        data={"index": state["iterations"], "content_type": ContentType.TOOL},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    async for chunk in optimize_molecules_for_pdbs(pdbs_with_requirements, disease_name=disease):
        if chunk.get("status") == "final":
            pdbs_with_mols = chunk.get("results", [])
        elif chunk.get("status") == "partial":
            pdb_with_mols = chunk.get("result", [])
            yield StreamEvent(
                type=StreamEventType.TOOL_RESULT,
                data={"index": state["iterations"], "content_type": ContentType.TOOL_CALL, 
                      "tool_result": {
                        "name": "optimize_molecules_for_pdbs",
                        "tool_call_id": "call_optimize_molecules_for_pdbs",
                        "content": pdb_with_mols
                      }},
                session_id=state["session_id"],
                timestamp=datetime.now().isoformat()
            )
    logger.info("为PDB生成并优化分子完成")
    yield StreamEvent(
        type=StreamEventType.TOOL_END,
        data={"index": state["iterations"], "content_type": ContentType.TOOL},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    yield StreamEvent(
        type=StreamEventType.STEP_END,
        data={"content_type": ContentType.STEP, "step_index": 2},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield {"pdbs_with_mols": pdbs_with_mols, "iterations": state["iterations"] + 1}
    
async def final_answer(state: WorkflowState) -> AsyncGenerator[WorkflowState, None]:
    yield StreamEvent(
        type=StreamEventType.STEP_START,
        data={"content_type": ContentType.STEP, "step_index": 3, "content": "总结报告"},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    
    user_input = state["user_input"]
    disease = state["disease"]
    pdbs_with_requirements = state["pdbs_with_requirements"]
    logger.info("总结报告")
    prompt = f"""
    你是一个智能助手，你的任务是根据用户输入、推荐的PDB和配体要求，总结上述的分子优化过程，形成一个研究报告。
    用户输入：{user_input}
    疾病名称：{disease}
    推荐的PDB和配体要求：{pdbs_with_requirements}
    """
    llm = APIModel()
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_START,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    final_answer = ""
    async for chunk in llm.chat_stream(prompt, temperature=0):
        if chunk:
            yield StreamEvent(
                type=StreamEventType.CONTENT_BLOCK_DELTA,
                data={"index": state["iterations"], "content_type": ContentType.TEXT_DELTA, "content": chunk},
                session_id=state["session_id"],
                timestamp=datetime.now().isoformat()
            )
            final_answer += chunk
    
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_STOP,
        data={"index": state["iterations"], "content_type": ContentType.CONTENT},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield StreamEvent(
        type=StreamEventType.STEP_END,
        data={"content_type": ContentType.STEP, "step_index": 2},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield {"final_answer": final_answer, "iterations": state["iterations"] + 1}


def create_simple_workflow_graph():
    # 创建图
    graph = StateGraph(WorkflowState)
    
    # 添加前三个节点
    graph.add_node("extract_disease", extract_disease)
    graph.add_node("get_pdbs_and_requirements", get_pdbs_and_requirements)
    graph.add_node("generate_and_optimize_molecules", generate_and_optimize_molecules)
    graph.add_node("final_answer", final_answer)
    
    # 设置边
    graph.add_edge("extract_disease", "get_pdbs_and_requirements")
    graph.add_edge("get_pdbs_and_requirements", "generate_and_optimize_molecules")
    graph.add_edge("generate_and_optimize_molecules", "final_answer")
    graph.add_edge("final_answer", END)
    
    # 设置入口
    graph.set_entry_point("extract_disease")
    
    return graph.compile()

class SimpleDisease2MolWorkflow:
    def __init__(self):
        self.INITIAL_PLAN = {
            "title": "疾病分子优化",
            "description": "根据用户输入的疾病名称，推荐与疾病相关的PDB和配体要求，并生成并优化分子",
            "steps": ["抽取疾病名称", "获取与疾病相关的PDB和配体要求", "为PDB生成并优化分子", "总结报告"]
        }
        self.workflow = create_simple_workflow_graph()
        
        response_plan_text = f"已创建规划: {self.INITIAL_PLAN['title']}\n 步骤: \n"
        steps = self.INITIAL_PLAN.get("steps", [])
        for i, step in enumerate(steps):
            response_plan_text += f"{i+1}. {step}\n"
        self.plan_text = response_plan_text
    
    
    async def run(self, initial_state: WorkflowState) -> AsyncGenerator[Any, None]:
        """运行简化版工作流"""
        yield StreamEvent(
            type=StreamEventType.START,
            data={"content_type": ContentType.CONTENT},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        
        logger.info("开始创建初始计划")
        yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_START,
            data={"content_type": ContentType.PLAN, "content": "开始创建初始计划"},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_DELTA,
            data={"content_type": ContentType.PLAN_CREATE, "content": self.plan_text},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        logger.info("成功创建初始计划", self.plan_text)
        yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_STOP,
            data={"content_type": ContentType.PLAN, "content": "成功创建初始计划"},
            session_id=initial_state["session_id"],
            timestamp=datetime.now().isoformat()
        )
        try:
            async for event in self.workflow.astream_events(initial_state,  version="v1"):
                node_type = event.get("event") 
                if node_type == "on_chain_stream":
                    chunk = event['data']['chunk']
                    if chunk.get("type", "") != "":
                        yield chunk
        
            yield StreamEvent(
                type=StreamEventType.COMPLETE,
                data={"content_type": ContentType.CONTENT},
                session_id=initial_state["session_id"],
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"工作流执行错误: {e}")
            yield StreamEvent(
                type=StreamEventType.ERROR,
                data={"content_type": ContentType.ERROR, "content": str(e)},
                session_id=initial_state["session_id"],
                timestamp=datetime.now().isoformat()
            )
            
        
