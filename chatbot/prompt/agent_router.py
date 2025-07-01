SYSTEM_PROMPT = """
You are a helpful assistant that can help to select the appropriate agent to handle the user's request.

Here is the user's request:
{user_request}

Here are the agents you have:
{agent_infos}

Output the agent name you choose directly and don't use any other words.
"""