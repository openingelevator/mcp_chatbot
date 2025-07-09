from datetime import datetime, timezone
from typing import Optional, Any
from .chat_message import UserMessage, AssistantMessage, ToolMessage, ChatMessage

class MessageFactory:
    """消息工厂类，用于创建不同类型的消息"""
    
    @staticmethod
    def create_message(
        session_id: str,
        role: str,
        content: str,
        tool_call_id: Optional[str] = None,
        tool_call_name: Optional[str] = None,
        tool_calls: Optional[list[Any]] = None,
        attachments: Optional[list[Any]] = None,
        content_tag: Optional[str] = None,
        step_index: Optional[int] = None,
        step_text: Optional[str] = None,
        plan_data: Optional[dict] = None
    ) -> ChatMessage:
        """
        根据角色创建对应的消息对象
        
        Args:
            role: 消息角色 (user/assistant/tool)
            content: 消息内容
            tool_call_id: 工具调用ID (仅用于tool角色)
            tool_call_name: 工具调用名称 (仅用于tool角色)
            tool_calls: 工具调用列表 (仅用于tool角色)
        Returns:
            ChatMessage: 对应类型的消息对象
        """
        current_time = datetime.now(timezone.utc)
        
        if role == "user":
            return UserMessage(
                session_id=session_id,
                content=content,
                role=role,
                created_at=current_time,
                attachments=attachments,
                content_tag=content_tag,
                step_index=step_index,
                step_text=step_text
            )
        elif role == "assistant":
            return AssistantMessage(
                session_id=session_id,
                content=content,
                role=role,
                created_at=current_time,
                tool_calls=tool_calls,
                content_tag=content_tag,
                step_index=step_index,
                step_text=step_text,
                plan_data=plan_data
            )
        elif role == "tool":
            if not tool_call_id or not tool_call_name:
                raise ValueError("tool_call_id and tool_call_name are required for tool messages")
            return ToolMessage(
                session_id=session_id,
                content=content,
                role=role,
                tool_call_id=tool_call_id,
                tool_call_name=tool_call_name,
                created_at=current_time,
                content_tag=content_tag,
                step_index=step_index,
                step_text=step_text
            )
        else:
            raise ValueError(f"Unsupported message role: {role}") 