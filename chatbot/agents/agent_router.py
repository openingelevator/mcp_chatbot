from typing import Dict, Any, Optional, List, Union
import json
from loguru import logger

from chatbot.agents.stream_graph_agent import StreamGraphAgent
from chatbot.flow_stable.workflow_func import OPVMolWorkflow
from chatbot.flow_stable.workflow_test import SimpleDisease2MolWorkflow

from .llm_agent import BaseLLMAgent, load_by_type, LLMType
from ..flow.planning import PlanningFlow

class AgentRouter:
    """
    Agent路由器，使用LLM根据用户请求选择合适的agent或flow来处理问题
    """
    
    def __init__(self):
        """初始化AgentRouter"""
        self.llm_agent: Optional[BaseLLMAgent] = None
        self.stream_graph_agent: Optional[StreamGraphAgent] = None
        self.planning_flow: Optional[PlanningFlow] = None
        self.llm_type: LLMType = 'GPT'
        self.initialized_agents = set()
        
        # 定义agent信息
        self.agent_infos = {
            "graph_agent": (
                "A lightweight agent designed to handle simple, single-step tasks that do not require "
                "complex reasoning or the use of external tools. Suitable for straightforward queries, "
                "information retrieval, or basic decision-making processes where multi-step planning is unnecessary."
            ),
            "planning_flow": (
                "An advanced agent capable of managing complex, multi-step tasks that may involve "
                "tool orchestration, logical reasoning, and sequential decision-making. Ideal for tasks such as "
                "electron recognition tasks, property prediction workflows, or any process requiring "
                "planning across multiple stages and tools."
            ),
            "disease2mol_flow": (
                "A specialized agent that translates disease targets (e.g., lung cancer, Alzheimer's disease) "
                "into actionable drug discovery workflows. Given a disease, "
                "it retrieves relevant structural data (PDB files) and known ligands, identifies binding sites, "
                "and recommends potential drug candidates. "
            ),
            "opv_mol_flow": (
                "A specialized agent dedicated to organic photovoltaic (OPV) material design. Given user specifications such as "
                "desired bandgap, absorption spectrum, solubility, or charge transport properties, it generates novel "
                "molecular structures tailored for OPV applications. The agent optimizes molecules for key performance metrics "
                "including light absorption efficiency, energy level alignment (HOMO/LUMO), and stability, accelerating the "
                "discovery of high-performance organic semiconductors for solar cell technologies."
            )
        }
        
    async def initialize(self, llm_type: LLMType = 'GPT'):
        """初始化路由器，只初始化LLM Agent用于路由决策"""
        logger.info("正在初始化AgentRouter...")
        
        self.llm_type = llm_type
        
        # 只初始化LLM Agent用于路由决策
        self.llm_agent = load_by_type(llm_type)
        logger.info(f"已初始化LLM Agent，类型：{llm_type}")
        
        logger.info("AgentRouter基础初始化完成")
    
    async def _initialize_graph_agent(self):
        """按需初始化Graph Agent"""
        if "graph_agent" not in self.initialized_agents:
            logger.info("正在初始化Graph Agent...")
            self.stream_graph_agent = StreamGraphAgent()
            await self.stream_graph_agent.initialize()
            self.initialized_agents.add("graph_agent")
            logger.info("Graph Agent初始化完成")
    
    async def _initialize_planning_flow(self):
        """按需初始化Planning Flow"""
        if "planning_flow" not in self.initialized_agents:
            logger.info("正在初始化Planning Flow...")
            self.planning_flow = PlanningFlow()
            await self.planning_flow.initialize()
            self.initialized_agents.add("planning_flow")
            logger.info("Planning Flow初始化完成")
    
    async def _initialize_disease2mol_flow(self):
        """按需初始化Disease2Mol Flow"""
        if "disease2mol_flow" not in self.initialized_agents:
            logger.info("正在初始化Disease2Mol Flow...")
            self.disease2mol_flow = SimpleDisease2MolWorkflow()
            self.initialized_agents.add("disease2mol_flow")
            logger.info("Disease2Mol Flow初始化完成")
    
    async def _initialize_opv_mol_flow(self):
        """按需初始化OPV Mol Flow"""
        if "opv_mol_flow" not in self.initialized_agents:
            logger.info("正在初始化OPV Mol Flow...")
            self.opv_mol_flow = OPVMolWorkflow()
            self.initialized_agents.add("opv_mol_flow")
            logger.info("OPV Mol Flow初始化完成")
    
    async def route(self, query: str) -> Union[StreamGraphAgent, PlanningFlow]:
        """使用LLM根据用户查询选择合适的agent或flow，并返回实例"""
        # 确保LLM Agent已初始化
        if not self.llm_agent:
            await self.initialize(self.llm_type)
        
        # 从prompt模板文件中加载系统提示
        from chatbot.prompt.agent_router import SYSTEM_PROMPT
        
        # 准备agent信息
        agent_info_text = "\n".join([
            f"- {name}: {' '.join(desc) if isinstance(desc, tuple) else desc}"
            for name, desc in self.agent_infos.items()
        ])
        
        # 构建系统提示
        system_prompt = SYSTEM_PROMPT.format(
            user_request=query,
            agent_infos=agent_info_text
        )
        
        # 构建消息
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
        
        # 调用LLM进行路由决策
        response = await self.llm_agent.get_chat_response(messages, "")
        
        if response:
            response = response.strip().lower()
        
        # 验证响应是否为有效的agent/flow名称
        if response not in self.agent_infos:
            logger.warning(f"LLM返回了无效的agent名称: {response}，默认使用graph_agent")
            response = "graph_agent"
        
        logger.info(f"路由决策：将查询'{query}'路由到{response}处理")
        
        # 根据响应初始化并返回对应的agent
        match response:
            case "graph_agent":
                await self._initialize_graph_agent()
                return response, self.stream_graph_agent
            case "planning_flow":
                await self._initialize_planning_flow()
                return response, self.planning_flow
            case "disease2mol_flow":
                await self._initialize_disease2mol_flow()
                return response, self.disease2mol_flow
            case "opv_mol_flow":
                await self._initialize_opv_mol_flow()
                return response, self.opv_mol_flow
            case _:
                # 默认情况，返回 graph_agent
                await self._initialize_graph_agent()
                return response, self.stream_graph_agent