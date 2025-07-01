from typing import Dict, Any, Optional, List
import json
from loguru import logger

from .llm_agent import BaseLLMAgent, load_by_type, LLMType
from .graph_agent import GraphAgent
from ..flow.planning import PlanningFlow
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage

class AgentRouter:
    """
    Agent路由器，使用LLM根据用户请求选择合适的agent或flow来处理问题
    """
    
    def __init__(self):
        """初始化AgentRouter"""
        self.llm_agent: Optional[BaseLLMAgent] = None
        self.graph_agent: Optional[GraphAgent] = None
        self.planning_flow: Optional[PlanningFlow] = None
        self.llm_type: LLMType = 'GPT'
        self.initialized_agents = set()
        
        # 定义agent信息
        self.agent_infos = {
            "graph_agent": "can handle simple tasks that don't require multiple steps or tools",
            "planning_flow": "can handle complex tasks that require multiple steps or tools, such as electron recognition tasks"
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
            self.graph_agent = GraphAgent()
            await self.graph_agent.initialize()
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
    
    async def route(self, query: str) -> str:
        """使用LLM根据用户查询选择合适的agent或flow"""
        # 确保LLM Agent已初始化
        if not self.llm_agent:
            await self.initialize(self.llm_type)
        
        # 从prompt模板文件中加载系统提示
        from chatbot.prompt.agent_router import SYSTEM_PROMPT
        
        # 准备agent信息
        agent_info_text = "\n".join([f"- {name}: {desc}" for name, desc in self.agent_infos.items()])
        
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
        
        # 规范化响应
        if response:
            response = response.strip().lower()
            
        # 验证响应是否为有效的agent/flow名称
        if response not in self.agent_infos:
            logger.warning(f"LLM返回了无效的agent名称: {response}，默认使用graph_agent")
            return "graph_agent"
            
        logger.info(f"路由决策：将查询'{query}'路由到{response}处理")
        return response
    
    async def init_agent_or_flow(self, name: str) -> Any:
        """获取指定名称的agent或flow实例，如果尚未初始化则先初始化"""
        if name == "graph_agent":
            # 按需初始化Graph Agent
            await self._initialize_graph_agent()
        elif name == "planning_flow":
            # 按需初始化Planning Flow
            await self._initialize_planning_flow()
        else:
            logger.warning(f"未找到名为{name}的agent或flow，使用默认的graph_agent")
            # 按需初始化Graph Agent
            await self._initialize_graph_agent()
    
    async def process_query(self, query: str, session_id: str, **kwargs) -> Any:
        """处理用户查询"""
        # 使用LLM路由到合适的agent或flow
        agent_name = await self.route(query)
        await self.init_agent_or_flow(agent_name)
        logger.info(f"使用{agent_name}处理查询，会话ID：{session_id}")
        
        # 根据不同agent/flow类型调用不同的处理方法
        initial_state = {
                "messages": [HumanMessage(content=query)],
                "iterations": 0,
                "session_id": session_id
        }
        if agent_name == "graph_agent":
            return await self.graph_agent.run(initial_state)
        elif agent_name == "planning_flow":
            return await self.planning_flow.execute(initial_state)