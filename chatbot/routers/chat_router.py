import json
from typing import Tuple
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from loguru import logger
from langchain_core.messages import HumanMessage

from chatbot.agents.agent_router import AgentRouter
from chatbot.flow_stable.workflow_func import OPVMolWorkflow
from chatbot.flow_stable.workflow_test import SimpleDisease2MolWorkflow
from chatbot.models.init_state_factory import StateFactory
from ..agents.graph_agent import GraphAgent
from ..agents.stream_graph_agent import StreamGraphAgent, StreamEventType
from ..models.chat_message_api import ChatRequest, ChatResponse, MCPChatResponse
from ..services.message_service import MessageService
from utils.api_response import ApiResponse
from utils.message_converter import convert_messages_to_langchain, convert_langchain_to_response
from ..models.state import MoleculeWorkflowState, OPVWorkflowState, WorkflowState
from ..flow.planning import PlanningFlow

router = APIRouter(prefix="/chat", tags=["chat"])
message_service = MessageService()
system_prompt = 'You are a helpful assistant.'

@router.post("/mcp", response_model=ApiResponse[MCPChatResponse])
async def chat_with_mcp(request: ChatRequest, background_tasks: BackgroundTasks):
    """使用 MCP 工具进行对话"""
    session_id = request.session_id
    
    try:             
        # 获取 agent 实例
        agent = GraphAgent()
        await agent.initialize()
        
        # 运行对话
        logger.info(f"开始处理会话 {session_id} 的请求")
        history_messages = await message_service.get_history_messages(session_id)
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
        messages = history_messages + [
            user_query
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        # 将messages转换为BaseMessage
        messages = convert_messages_to_langchain(messages)
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        result = await agent.execute(initial_state)
        
        # 准备批量保存的消息列表，去除历史消息
        save_messages = agent.get_msg_list()
        save_messages[0]["attachments"] = request.attachments if request.attachments else []
        
        # 批量保存消息
        await message_service.save_messages_batch(
            session_id=session_id,
            user_id=request.user_id,
            messages=save_messages
        )
        
        return  ApiResponse.success(data=MCPChatResponse(
            iterations=result["iterations"],
            messages=save_messages
        ))
        
    except Exception as e:
        logger.exception(f"处理会话 {session_id} 的请求时发生错误: {str(e)}")
        # 如果发生错误，清理 agent
        # await agent.cleanup()
        raise HTTPException(
            status_code=500,
            detail=f"处理请求时发生错误: {str(e)}"
        )

async def generate(request: ChatRequest, initial_state: WorkflowState, agent: Tuple[PlanningFlow, StreamGraphAgent,
                                                                                    SimpleDisease2MolWorkflow,
                                                                                    OPVMolWorkflow]):
    try:
        # 流式运行agent
        session_id = request.session_id
        async for event in agent.execute(initial_state):
            # 将事件转换为JSON字符串
            event_json = json.dumps(
                event,
                ensure_ascii=False
            )
            yield f"data: {event_json}\n\n"
            if event['type'] == StreamEventType.COMPLETE:
                save_messages = agent.get_msg_list()
                save_messages[0]["attachments"] = request.attachments if request.attachments else []
                await message_service.save_messages_batch(
                    session_id=session_id,
                    user_id=request.user_id,
                    messages=save_messages
                )
    except Exception as e:
        logger.exception(f"流式处理过程中发生错误: {str(e)}")
        error_event = json.dumps(
            {
                "type": "error",
                "data": str(e)
            },
            ensure_ascii=False
        )
        yield f"data: {error_event}\n\n"

@router.post("/stream/mcp")
async def chat_with_mcp_stream(request: ChatRequest, background_tasks: BackgroundTasks):
    """使用 MCP 工具进行流式对话"""
    session_id = request.session_id
    
    try:             
        # 获取 StreamGraphAgent 实例
        agent = StreamGraphAgent()
        await agent.initialize()
        
        # 准备初始状态
        logger.info(f"开始处理会话 {session_id} 的流式请求")
        history_messages = await message_service.get_history_messages(session_id)
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
        messages = history_messages + [
            user_query
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        # 将messages转换为BaseMessage
        messages = convert_messages_to_langchain(messages)
        # 创建初始状态
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        agent.set_graph_state(initial_state)
        
        return StreamingResponse(
            generate(request, initial_state, agent),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"初始化流式对话时发生错误: {str(e)}"
        )



@router.post("/plan_flow")
async def plan_flow(request: ChatRequest, background_tasks: BackgroundTasks):
    """测试执行流程"""
    session_id = request.session_id
    
    try:             
        agent = PlanningFlow()
        await agent.initialize()
        
        # 准备初始状态
        logger.info(f"开始处理会话 {session_id} 的流式请求")
        history_messages = await message_service.get_history_messages(session_id)
        logger.info(f"历史消息数: {len(history_messages)}")
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
            
        messages = history_messages + [user_query]
        messages = convert_messages_to_langchain(messages)
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )

        return StreamingResponse(
            generate(request, initial_state, agent),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")
        
        raise HTTPException(
            status_code=500,
            detail=f"初始化流式对话时发生错误: {str(e)}"
        )
        
@router.post("/molecule_flow")
async def molecule_flow(request: ChatRequest, background_tasks: BackgroundTasks):
    """测试执行流程"""
    session_id = request.session_id
    
    try:             
        agent = SimpleDisease2MolWorkflow()
        history_messages = await message_service.get_history_messages(session_id)
        logger.info(f"历史消息数: {len(history_messages)}")
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
            
        messages = history_messages + [user_query]
        messages = convert_messages_to_langchain(messages)
        logger.info(f"messages: {messages}")
        
        initial_state = MoleculeWorkflowState(
            user_input=request.message_content,
            disease="",
            pdbs_with_requirements=[],
            pdbs_with_mols=[],
            messages=messages,
            iterations=0,
            session_id=session_id,
        )
        
        return StreamingResponse(
            generate(request, initial_state, agent),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")

@router.post("/func_mol_flow")
async def func_mol_flow(request: ChatRequest):
    """测试执行流程"""
    session_id = request.session_id
    
    try:             
        agent = OPVMolWorkflow()
        history_messages = await message_service.get_history_messages(session_id)
        logger.info(f"历史消息数: {len(history_messages)}")
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
            
        messages = history_messages + [user_query]
        messages = convert_messages_to_langchain(messages)
        logger.info(f"messages: {messages}")
        initial_state = OPVWorkflowState(
            user_input=request.message_content,
            molecule_requirements={},
            similar_molecules=[],
            filtered_molecules={},
            predicted_properties=[],
            selected_molecules=[],
            generated_molecules=[],
            optimized_molecules=[],
            session_id=session_id,
            iterations=0,
            messages=messages,
        )
        
        return StreamingResponse(
            generate(request, initial_state, agent),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")

async def generate_with_router(request, history_messages):
    try:
        # 流式运行agent
        session_id = request.session_id
        agent_router = AgentRouter()
        async for event in agent_router.route(request):
            event_json = json.dumps(
                event,
                ensure_ascii=False
            )
            yield f"data: {event_json}\n\n"
        
        agent_type = agent_router.route_res.get("agent_type")
        agent = agent_router.route_res.get("agent")
        route_analysis = agent_router.route_res.get("route_analysis")
        
        initial_state = StateFactory.create_state(
            state_type=agent_type,
            session_id=session_id,
            history_messages=history_messages,
            user_input=request.message_content
        )
        async for event in agent.execute(initial_state):
            event_json = json.dumps(
                event,
                ensure_ascii=False
            )
            yield f"data: {event_json}\n\n"
            if event['type'] == StreamEventType.COMPLETE:
                save_messages = agent.get_msg_list()
                save_messages[0]["attachments"] = request.attachments if request.attachments else []
                save_messages.insert(1, {"role": "assistant", "content": route_analysis})
                await message_service.save_messages_batch(
                    session_id=session_id,
                    user_id=request.user_id,
                    messages=save_messages
                )
            
    except Exception as e:
        logger.exception(f"流式处理过程中发生错误: {str(e)}")
        error_event = json.dumps(
            {
                "type": "error",
                "data": str(e)
            },
            ensure_ascii=False
        )
        yield f"data: {error_event}\n\n"

@router.post("/agent_flow")
async def agent_flow(request: ChatRequest):
    session_id = request.session_id
    try:
        # 准备初始状态
        logger.info(f"开始处理会话 {session_id} 的流式请求")
        history_messages = await message_service.get_history_messages(session_id)
        logger.info(f"历史消息数: {len(history_messages)}")
        user_query = {
                "role": "user",
                "content": request.message_content
        }
        if request.attachments:
            user_query["attachments"] = request.attachments
            
        messages = history_messages + [user_query]
        messages = convert_messages_to_langchain(messages)            
        
        return StreamingResponse(
            generate_with_router(request, messages),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")
        
        raise HTTPException(
            status_code=500,
            detail=f"初始化流式对话时发生错误: {str(e)}"
        )
        
