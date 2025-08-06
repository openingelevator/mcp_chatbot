from chatbot.tools.base import BaseTool, ToolResult


class AgentChoose(BaseTool):
    name: str = "agent_choose"
    description: str = "Choose a specific agent to execute the task and return the agent name"
    parameters: dict = {
        "type": "object",
        "properties": {
            "agent_name": {
                "type": "string",
                "description": "name of the agent to choose"
            }
        },
        "required": ["status"],
    }

    async def execute(self, agent_name: str) -> ToolResult:
        """Finish the current execution"""
        return ToolResult(output=agent_name)
