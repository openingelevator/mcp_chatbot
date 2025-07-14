import json
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from loguru import logger
from langchain_core.messages import HumanMessage

from chatbot.flow_stable.workflow_test import SimpleDisease2MolWorkflow
from ..agents.langchain_agent import LangChainAgent
from ..agents.graph_agent import GraphAgent
from ..agents.stream_graph_agent import StreamGraphAgent, StreamEventType
from ..models.chat_message_api import ChatRequest, ChatResponse, MCPChatResponse
from ..services.message_service import MessageService
from utils.api_response import ApiResponse
from utils.message_converter import convert_messages_to_langchain, convert_langchain_to_response
from ..agents.state import MoleculeWorkflowState, WorkflowState
from ..flow.planning import PlanningFlow

router = APIRouter(prefix="/chat", tags=["chat"])
agent = LangChainAgent()
message_service = MessageService()
system_prompt = 'You are a helpful assistant.'

@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天接口"""
    try:
        # 获取历史消息
        history_messages = await message_service.get_history_messages(request.session_id)
        
        messages = history_messages + [
            {
                "role": "user",
                "content": request.message_content
            }
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        # 用于收集完整的AI生成内容
        full_response = []
        
        async def generate():
            try:
                async for chunk in agent.get_streaming_chat_response(
                    messages=messages,
                    prompt=system_prompt
                ):
                    if chunk:
                        full_response.append(chunk)
                        content = json.dumps(
                            {
                                "type": "text",
                                "content": chunk
                            },
                            ensure_ascii=False
                        )
                        yield f"data: {content}\n\n"
                
                # 在流式输出完成后保存消息
                complete_response = "".join(full_response)
                # logger.info(f"complete_response: {complete_response}")
                
                # 批量保存用户消息和AI回复
                messages_to_save = [
                    {
                        "role": "user",
                        "content": request.message_content
                    },
                    {
                        "role": "assistant",
                        "content": complete_response
                    }
                ]
                
                await message_service.save_messages_batch(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    messages=messages_to_save
                )
            except Exception as e:
                logger.exception(e)
                yield f"data: Error: {str(e)}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("", response_model=ApiResponse[ChatResponse])
async def chat(request: ChatRequest):
    """非流式聊天接口"""
    try:
        # 获取历史消息
        history_messages = await message_service.get_history_messages(request.session_id)
        
        messages = history_messages + [
            {
                "role": "user",
                "content": request.message_content
            }
        ]
        logger.info(f"历史消息数: {len(history_messages)}")
        response = await agent.get_chat_response(
            messages=messages,
            prompt=system_prompt
        )
        
        # 批量保存用户消息和AI回复
        messages_to_save = [
            {
                "role": "user",
                "content": request.message_content
            },
            {
                "role": "assistant",
                "content": response
            }
        ]
        
        await message_service.save_messages_batch(
            session_id=request.session_id,
            user_id=request.user_id,
            messages=messages_to_save
        )
        
        return ApiResponse.success(data=ChatResponse(response=response), msg="聊天成功")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))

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
        logger.info(f"messages: {messages}")
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        result = await agent.run(initial_state)
        
        # 准备批量保存的消息列表，去除历史消息
        result["messages"] = result["messages"][len(history_messages):]
        messages_to_save = convert_langchain_to_response(result["messages"])
        messages_to_save[0]["attachments"] = request.attachments if request.attachments else []
        
        # 批量保存消息
        await message_service.save_messages_batch(
            session_id=session_id,
            user_id=request.user_id,
            messages=messages_to_save
        )
        
        # 注册清理任务
        # background_tasks.add_task(agent.cleanup)
        
        return  ApiResponse.success(data=MCPChatResponse(
            iterations=result["iterations"],
            messages=messages_to_save
        ))
        
    except Exception as e:
        logger.exception(f"处理会话 {session_id} 的请求时发生错误: {str(e)}")
        # 如果发生错误，清理 agent
        # await agent.cleanup()
        raise HTTPException(
            status_code=500,
            detail=f"处理请求时发生错误: {str(e)}"
        )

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
        logger.info(f"messages: {messages}")
        # 创建初始状态
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        agent.set_graph_state(initial_state)
        async def generate():
            try:
                # 流式运行agent
                async for event in agent.stream_run(initial_state):
                    # 将事件转换为JSON字符串
                    event_json = json.dumps(
                        event,
                        ensure_ascii=False
                    )
                    yield f"data: {event_json}\n\n"
                    if event['type'] == StreamEventType.COMPLETE:
                        final_state = agent.get_graph_state()
                        # 去除历史消息
                        final_state["messages"] = final_state["messages"][len(history_messages):]
                        messages_to_save = convert_langchain_to_response(final_state["messages"])
                        messages_to_save[0]["attachments"] = request.attachments if request.attachments else []
                        await message_service.save_messages_batch(
                            session_id=session_id,
                            user_id=request.user_id,
                            messages=messages_to_save
                        )
                
                # 清理资源
                # background_tasks.add_task(agent.cleanup)
                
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
                
                # 发生错误时也需要清理资源
                # background_tasks.add_task(agent.cleanup)
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")
        # 如果发生错误，清理 agent
        # if 'agent' in locals():
            # await agent.cleanup()
        raise HTTPException(
            status_code=500,
            detail=f"初始化流式对话时发生错误: {str(e)}"
        )



@router.post("/plan_flow")
async def plan_flow(request: ChatRequest, background_tasks: BackgroundTasks):
    """测试执行流程"""
    session_id = request.session_id
    
    try:             
        # 获取 StreamGraphAgent 实例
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
        logger.info(f"messages: {messages}")
        initial_state = WorkflowState(
            messages=messages,
            iterations=0,
            session_id=session_id
        )
        async def generate():
            try:
                # 流式运行agent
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
                
        
        return StreamingResponse(
            generate(),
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
        initial_state = MoleculeWorkflowState(
            user_input=request.message_content,
            disease="",
            pdbs_with_requirements=[],
            pdbs_with_mols=[],
            messages=[HumanMessage(content=request.message_content)],
            iterations=0,
            session_id=session_id,
        )
        async def generate():
            async for chunk in agent.run(initial_state):
                event_json = json.dumps(
                    chunk,
                    ensure_ascii=False
                )
                yield f"data: {event_json}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except Exception as e:
        logger.exception(f"初始化流式对话时发生错误: {str(e)}")