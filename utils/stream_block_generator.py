from datetime import datetime
import json
from typing import AsyncGenerator, Any
from chatbot.models.state import WorkflowState
from chatbot.models.stream_event import StreamEvent, StreamEventType, ContentType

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
    
    
async def generate_plan_block(state: WorkflowState, plan_text: str) -> AsyncGenerator[StreamEvent, None]:
    yield StreamEvent(
            type=StreamEventType.CONTENT_BLOCK_START,
            data={"content_type": ContentType.PLAN, "content": "开始创建初始计划"},
            session_id=state["session_id"],
            timestamp=datetime.now().isoformat()
        )
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_DELTA,
        data={"content_type": ContentType.PLAN_CREATE, "content": plan_text},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )
    yield StreamEvent(
        type=StreamEventType.CONTENT_BLOCK_STOP,
        data={"content_type": ContentType.PLAN, "content": "成功创建初始计划"},
        session_id=state["session_id"],
        timestamp=datetime.now().isoformat()
    )