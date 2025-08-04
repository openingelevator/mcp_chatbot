from typing import Dict, Any, TypedDict, Optional
from enum import Enum

# 定义流式事件类型
class StreamEventType(str, Enum):
    # 会话事件
    START = "start"
    COMPLETE = "complete"
    ERROR = "error"
    
    # 步骤事件
    STEP_START = "step_start"
    STEP_END = "step_end"
    STEP_ERROR = "step_error"
    
    # 内容块事件
    CONTENT_BLOCK_START = "content_block_start"
    CONTENT_BLOCK_DELTA = "content_block_delta"
    CONTENT_BLOCK_STOP = "content_block_stop"
    
    # 工具事件
    TOOL_START = "tool_start"
    TOOL_RESULT = "tool_result"
    TOOL_END = "tool_stop"
    TOOL_ERROR = "tool_error"
   

# 内容类型
class ContentType(str, Enum):
    CONTENT = "content"  # LLM生成的文本内容
    TOOL = "tool"  # MCP工具调用及结果
    PLAN = "plan"  # 计划
    STEP = "step"  # 步骤
    
    PLAN_CREATE = "plan_create"  # 创建计划
    TOOL_CALL = "tool_call"  # MCP工具调用及结果
    TEXT_DELTA = "text_delta"
    INPUT_JSON_DELTA = "input_json_delta"

# 定义流式事件数据结构
class StreamEvent(TypedDict):
    type: StreamEventType  # 事件类型
    data: Dict[str, Any]  # 数据，包含content_type字段
    session_id: str
    timestamp: str
    index: Optional[int] = None