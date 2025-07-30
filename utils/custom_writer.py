def write_text_data(text):
    return {"msg_type": "text", "text_data": text}

def write_mix_data(substep_data):
    substep_name = substep_data.get("name")
    substep_desc = substep_data.get("desc")
    return {"msg_type": "mix", "mix_data": (substep_desc, {
        "name": substep_name,
        "tool_call_id": f"call_{substep_name}"[:40],
        "input_json": ""
    })}

def write_tool_data(substep_data, tool_result):
    substep_name = substep_data.get("name")
    return {"msg_type": "tool", "tool_data": (substep_name, 
                                              tool_result, f"call_{substep_name}"[:40])}