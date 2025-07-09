from typing import List, Dict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from loguru import logger
import re
def convert_messages_to_langchain(messages: List[Dict[str, str]]) -> List[BaseMessage]:
    """将数据库消息格式转换为LangChain消息格式"""
    converted_messages = []
    
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        
        if role == "user":
            if msg.get("attachments") is None :
                converted_messages.append(HumanMessage(content=content))
                continue
            
            attachments = msg.get("attachments")
            # 目前只处理图片附件
            if len(attachments) > 0:
                content=[{"type": "text", "text": content}]
                # 拼接图片的原始链接使llm可以正确调用
                attachment_url_str = "<attachment_urls>"
                for attachment in attachments:
                    if attachment.get("file_type") == "image":
                        usr_str = f"<url>{attachment.get('url')}</url>"
                        attachment_url_str += f"{usr_str};"
                        content.append({"type": "image_url", "image_url": {"url": attachment.get("url")}})
                attachment_url_str += "</attachment_urls>"
                content.append({"type": "text", "text": attachment_url_str})
                converted_messages.append(HumanMessage(content=content))
            else:
                converted_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            # 创建AIMessage，如果有tool_calls则包含在additional_kwargs中
            additional_kwargs = {}
            if "tool_calls" in msg and msg["tool_calls"]:
                additional_kwargs["tool_calls"] = msg["tool_calls"]
            
            converted_messages.append(
                AIMessage(
                    content=content,
                    additional_kwargs=additional_kwargs
                )
            )
        elif role == "tool":
            # 对于工具消息，需要包含工具调用ID和名称
            tool_call_id = msg.get("tool_call_id", "")
            tool_call_name = msg.get("tool_call_name", "")
            converted_messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=tool_call_id,
                    name=tool_call_name
                )
            )
        else:
            logger.warning(f"未知的消息角色: {role}")
            # 默认作为用户消息处理
            converted_messages.append(HumanMessage(content=content))
    
    return converted_messages


def convert_langchain_to_response(messages: List[BaseMessage], attachments: List[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """将LangChain消息格式转换为数据库消息格式"""
    converted_messages = []
    for message in messages:
        role = message.type
        content = message.content
        msg_data = {}
        if role == "tool":
            tool_call_id = message.tool_call_id
            tool_call_name = message.name
            msg_data = {
                "role": "tool",
                "content": content,
                "tool_call_id": tool_call_id,
                "tool_call_name": tool_call_name
            }
        elif role == "ai":
            msg_data = {
                "role": "assistant",
                "content": content
            }
            tool_calls = message.additional_kwargs.get("tool_calls", [])
            if len(tool_calls) > 0:
                msg_data["tool_calls"] = tool_calls
            if message.additional_kwargs.get("content_tag", None) == "initial_plan":
                msg_data["content_tag"] = "initial_plan"
                msg_data["plan_data"] = message.additional_kwargs.get("plan_data", {})
            
        elif role == "human":
            msg_data = {
                "role": "user",
                "content": content
            }
            if attachments is not None:
                msg_data["attachments"] = attachments
            
            if isinstance(content, list) and len(content)>0:
                msg_data['content'] = content[0]['text']
            
        else:
            msg_data = {
                "role": "system",
                "content": content
            }
        
        converted_messages.append(msg_data)
    return converted_messages