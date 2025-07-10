from chatbot.flow_stable.api_model import APIModel
from pydantic import BaseModel
import json

api_model = APIModel()

class Test(BaseModel):
    text: str
    

async def test_stream():
    res = ""
    async for chunk in api_model.parse_structured_output_stream(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "巴黎有什么好玩的地方"}
        ],
        response_model=Test,
    ):
        res+=chunk
        print(chunk, flush=True, end="")
    print(json.loads(res))

# print(json.loads(res))

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_stream())
    