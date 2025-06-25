from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from contextlib import asynccontextmanager
from user.routers import router as user_router
from chatbot.routers import router as chat_router
from files.routers import router as file_router
from utils.database import create_db_and_tables, prepare_mongodb, shutdown_databases

@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_db_and_tables()
    await prepare_mongodb()
    
    yield
    
    # await shutdown_databases()

app = FastAPI(
    title="MCP Chatbot API",
    description="MCP Chatbot API服务",
    version="1.0.0",
    lifespan=lifespan
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(user_router)
app.include_router(chat_router)
app.include_router(file_router)

@app.get("/")
async def root():
    return {"message": "Welcome to MCP Chatbot API"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
