
import json
from typing import Any, Dict, List, Tuple
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from utils.message_converter import convert_langchain_to_response
def generate_history_messages(init_plan: Dict[str, Any], 
                              substep_tools: Dict[str, Any], 
                              tool_results: List, 
                              node_name: str) -> Tuple[List[BaseMessage], List[Dict[str, Any]]]:
    step_text = init_plan["node_map"][node_name]
    step_index = 0
    for i, step in enumerate(init_plan["steps"]):
        if step == step_text:
            step_index = i
            break
    langchain_messages_list = []
    for i, substep_tool in enumerate(substep_tools):
        text_content = substep_tool["desc"]
        tool_name = substep_tool["name"]
        tool_call_id = f"call_{tool_name}"[:40]
        tool_result = tool_results[i]
        ai_message = AIMessage(content=text_content, additional_kwargs={"tool_calls": [
            {"id": tool_call_id, "function": {'arguments': '', 'name': tool_name}, 'type': 'function'}]})
        
        if isinstance(tool_result, str):
            tool_output = str(tool_result)
        else:
            tool_output = json.dumps(tool_result, ensure_ascii=False)
        tool_message = ToolMessage(
            content=tool_output,
            name=tool_name,
            tool_call_id=tool_call_id
        )
        langchain_messages_list.extend([ai_message, tool_message])
    
    response_msg_list = []
    for message in convert_langchain_to_response(langchain_messages_list):
        message["step_index"] = step_index
        message["step_text"] = step_text
        response_msg_list.append(message)
    
    return langchain_messages_list, response_msg_list