from .llm_agent import (
    LLMType, 
    BaseLLMAgent as LLMAgent, 
    GPTAgent, 
)


def load_by_type(type: LLMType) -> LLMAgent:
    if type == 'GPT':
        return GPTAgent()
    else:
        raise ValueError(f'Unsupported LLM type: {type}')