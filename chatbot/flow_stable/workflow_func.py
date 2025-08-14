from typing import Dict, Any, List, TypedDict, Optional
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from loguru import logger
from chatbot.flow_stable.api_model import APIModel
from chatbot.models.state import OPVWorkflowState as WorkflowState
from pydantic import BaseModel

from chatbot.flow_stable.base import BaseStableFlow
from chatbot.flow_stable.func_mol import edit_molecules, filter_molecules, \
    moltransformer_generation, optimize_molecules, \
    predict_and_select_molecules, query_similar_molecules
from config.settings import settings
from langgraph.config import get_stream_writer

from utils.custom_writer import write_mix_data, write_tool_data
from utils.message_generator import generate_history_messages

# 定义分子需求模型
class MoleculeRequirements(BaseModel):
    description: str  # 包含所有性质条件的描述
    example_smiles: str
    
INIT_PLAN = {
        "title": "OPV分子优化",
        "description": "根据用户输入的OPV分子需求，生成并优化分子",
        "steps": ["提取用户需求，查询相似分子并筛选", "生成、编辑、预测性质并优化分子", "分析优化后的分子并整合结果", "总结报告"],
        "node_map": {
            "requirements_and_filter": "提取用户需求，查询相似分子并筛选",
            "generate_and_optimize": "生成、编辑、预测性质并优化分子",
            "analyze_and_compile": "分析优化后的分子并整合结果",
            "final_report": "总结报告"
        }
}

SUBSTEP_TOOL_DATA = {
    "requirements_and_filter": [
        {"name": "extract_opv_molecule_requirements_RAG", "desc": "提取有机光伏分子需求"},
        {"name": "query_similar_molecules", "desc": "查询与示例分子相似的分子"},
        {"name": "filter_molecules", "desc": "从相似分子中筛选符合要求的分子"}
    ],
    "generate_and_optimize": [
        {"name": "moltransformer_generation", "desc": "使用MolTransformer生成新分子"},
        {"name": "edit_molecules", "desc": "编辑生成的分子以优化其性质"},
        {"name": "predict_and_select_molecules", "desc": "预测性质并选择最优分子"},
        {"name": "optimize_molecules", "desc": "优化选定的分子"}  
    ],
}

class OPVMolWorkflow(BaseStableFlow):
    def __init__(self):
        super().__init__(INIT_PLAN)
        
    def create_opv_workflow_graph(self):
        # 创建图
        graph = StateGraph(WorkflowState)
        
        # 添加合并后的节点
        graph.add_node("coordinate_node", self.coordinate_node)
        graph.add_node("planner_node", self.planner_node)
        graph.add_node("requirements_and_filter", self.requirements_and_filter)
        graph.add_node("generate_and_optimize", self.generate_and_optimize)
        graph.add_node("analyze_and_compile", self.analyze_and_compile)
        graph.add_node("final_report", self.final_report)
        
        # 设置边
        graph.add_edge("planner_node", "requirements_and_filter")
        graph.add_edge("requirements_and_filter", "generate_and_optimize")
        graph.add_edge("generate_and_optimize", "analyze_and_compile")
        graph.add_edge("analyze_and_compile", "final_report")
        
        graph.add_edge("final_report", END)
        # 设置入口
        graph.set_entry_point("coordinate_node")
        return graph.compile()
    def _create_graph(self) -> StateGraph:
        workflow = self.create_opv_workflow_graph()
        return workflow
    async def requirements_and_filter(self, state: WorkflowState) -> Dict[str, Any]:
        """从用户输入中提取需求，查询相似分子并筛选"""
        logger.info("从用户输入中提取需求，查询相似分子并筛选")
        writer = get_stream_writer()
        iterations = state["iterations"]
        writer({"langgraph_step": iterations + 1, "langgraph_node": "requirements_and_filter"})
        SUBSTEP_TOOL = SUBSTEP_TOOL_DATA["requirements_and_filter"]
        
        # 1. 提取需求
        llm = APIModel()
        user_input = state["user_input"]
        
        messages = [
            {"role": "system", "content": "你是一个有机光伏分子设计专家，需要根据用户的需求提供分子设计参数和示例。"},
            {"role": "user", "content": f"""
            请根据以下用户需求，分析该有机光伏分子应该满足的性质条件，给出具体数值范围，并提供一个案例分子的SMILES：
            
            用户需求: {user_input}
            
            请提供以下信息，将所有性质条件合并到一个描述中：
            1. 详细描述，必须包含以下性质的具体数值范围：
            - S₀ → S₁ 跃迁能量预测值范围（单位：eV）
            - HOMO-LUMO能隙预测值范围（单位：eV）
            - 电子重组能范围（单位：eV）
            - 空穴重组能范围（单位：eV）
            2. 一个符合条件的案例分子SMILES
            """}
        ]
        writer(write_mix_data(SUBSTEP_TOOL[0]))
        result = await llm.parse_structured_output(
            messages=messages,
            response_model=MoleculeRequirements,
            temperature=0
        )
        logger.info(f"结构化输出结果: {result}")
        molecule_requirements = result.model_dump()
        writer(write_tool_data(SUBSTEP_TOOL[0], molecule_requirements))
        
        # 2. 查询相似分子
        writer(write_mix_data(SUBSTEP_TOOL[1]))
        similar_molecules = await query_similar_molecules(molecule_requirements)
        writer(write_tool_data(SUBSTEP_TOOL[1], similar_molecules))
        
        # 3. 筛选分子
        writer(write_mix_data(SUBSTEP_TOOL[2]))
        filtered_molecules = await filter_molecules(molecule_requirements, similar_molecules)
        writer(write_tool_data(SUBSTEP_TOOL[2], filtered_molecules))
        
        
        langchain_msg_list ,response_msg_list = generate_history_messages(INIT_PLAN, SUBSTEP_TOOL, 
                                                                          [molecule_requirements, similar_molecules, filtered_molecules], 
                                                                          "requirements_and_filter")
        self.msg_list.extend(response_msg_list)
        return {
            "molecule_requirements": molecule_requirements,
            "similar_molecules": similar_molecules,
            "filtered_molecules": filtered_molecules,
            "messages": state["messages"] + langchain_msg_list,
            "iterations": iterations + 1
        }

    async def generate_and_optimize(self, state: WorkflowState) -> Dict[str, Any]:
        """生成、编辑、预测性质并优化分子"""
        logger.info("生成、编辑、预测性质并优化分子")
        writer = get_stream_writer()
        iterations = state["iterations"]
        writer({"langgraph_step": iterations + 1, "langgraph_node": "generate_and_optimize"})
        SUBSTEP_TOOL = SUBSTEP_TOOL_DATA["generate_and_optimize"]
        
        # 1. 使用MolTransformer生成新分子
        writer(write_mix_data(SUBSTEP_TOOL[0]))
        filtered_molecules = state["filtered_molecules"]["selected_molecules"]
        generated = await moltransformer_generation(filtered_molecules)
        writer(write_tool_data(SUBSTEP_TOOL[0], generated))
        
        # 2. 编辑生成的分子
        writer(write_mix_data(SUBSTEP_TOOL[1]))
        edited_molecules = await edit_molecules(generated)
        writer(write_tool_data(SUBSTEP_TOOL[1], edited_molecules))
        
        # 3. 预测性质并选择分子
        writer(write_mix_data(SUBSTEP_TOOL[2]))
        selected = await predict_and_select_molecules(edited_molecules)
        writer(write_tool_data(SUBSTEP_TOOL[2], selected))
        
        # 4. 优化选定的分子
        # optimized_molecules = selected
        writer(write_mix_data(SUBSTEP_TOOL[3]))
        optimized_molecules = await optimize_molecules(selected)
        writer(write_tool_data(SUBSTEP_TOOL[3], optimized_molecules))
        
        langchain_msg_list, response_msg_list = generate_history_messages(INIT_PLAN, SUBSTEP_TOOL, 
                                                                          [generated, edited_molecules, selected, optimized_molecules], 
                                                                          "generate_and_optimize")
        self.msg_list.extend(response_msg_list)
        return {
            "generated_molecules": generated,
            "edited_molecules": edited_molecules,
            "selected_molecules": selected,
            "optimized_molecules": optimized_molecules,
            "messages": state["messages"] + langchain_msg_list,
            "iterations": iterations + 1,
        }
        
    async def analyze_and_compile(self, state: WorkflowState) -> Dict[str, Any]:
        """分析优化后的分子并整合结果"""
        logger.info("分析优化后的分子并整合结果")
        writer = get_stream_writer()
        iterations = state["iterations"]
        writer({"langgraph_step": iterations + 1, "langgraph_node": "analyze_and_compile"})
        
        # 1. 分析优化后的分子
        optimized_molecules = state["optimized_molecules"]
        if isinstance(optimized_molecules, dict) and optimized_molecules.get("error"):
            optimized_molecules = []
        
        if not optimized_molecules:
            analysis_result = "没有有效的分子数据可供分析"
        else:
            llm = AzureChatOpenAI(
                azure_deployment=settings.llm.gpt['4o']['model'],
                openai_api_version=settings.llm.gpt['4o']['api_version'],
                azure_endpoint=settings.llm.gpt['4o']['endpoint'],
                api_key=settings.llm.gpt['4o']['api_key'],
                temperature=0.3
            )
            
            # 构建分析请求文本
            prompt = f"""
            你是一个有机光伏分子设计与合成专家，需要分析优化后的分子并提供合成路径建议。
            
            以下是根据用户需求"{state['user_input']}"经过优化设计得到的分子列表。
            请分析这些分子的结构特点、光电性质，并为每个分子提供一条可能的合成路径。
            
            分子数据:
            {optimized_molecules}
            
            请提供以下分析:
            1. 这些分子的共同结构特点和创新点
            2. 它们作为有机光伏材料的优势
            3. 为每个分子提供一条可能的合成路径（包括关键反应类型和步骤）
            4. 根据性质预测值，推荐最有应用前景的分子
            
            请以连贯的文本形式输出，确保内容全面且专业。
            """
            writer({"msg_type": "ai", "msg_tag": "start"})
            try:
                # 直接获取文本回复
                analysis_result = await llm.ainvoke(prompt)
                analysis_result = analysis_result.content
                logger.info(f"分析结果: {analysis_result}")
            except Exception as e:
                logger.error(f"分析优化分子时出错: {str(e)}")
                analysis_result = f"分析失败: {str(e)}"
            writer({"msg_type": "ai", "msg_tag": "stop"})
        # 2. 整合所有结果
        final_result = {
            "user_input": state["user_input"],
            "molecule_requirements": state["molecule_requirements"],
            "optimized_molecules": state["optimized_molecules"],
            "analysis_result": analysis_result
        }
        self.msg_list.append({"role": "assistant", "content": analysis_result,
                              "step_index": iterations,"step_text": "分析优化后的分子并整合结果"})
        return {
            "analysis_result": analysis_result,
            "final_result": final_result,
            "messages": state["messages"] + [analysis_result],
            "iterations": iterations + 1
        }