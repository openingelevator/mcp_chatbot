# MCP Chatbot

基于 LangGraph 和 MCP (Model Coordination Protocol) 构建的智能化学分子研究助手，专注于分子设计与优化任务。

## 项目介绍

MCP Chatbot 是一个智能化学分子研究助手，能够根据用户需求进行分子设计、优化和分析，核心特性如下：

- 使用 LangGraph 构建复杂工作流
- 集成 MCP 实现工具调用
- 支持流式响应和实时交互
- 基于 FastAPI 构建高性能后端服务
- 基于 MongoDB 存储会话与消息数据

![Agent Router](assets/agent_router.png)
*图1: Agent Router 架构*

### 核心功能

1. **疾病相关分子优化**：根据疾病名称推荐相关 PDB 结构和配体要求，并生成优化分子
2. **OPV 分子优化**：针对有机光伏分子需求进行分子设计和优化
3. **智能规划**：根据任务需求自动创建并执行任务计划
4. **Agent路由**：根据任务的复杂程度与需求，将任务分配给不同的工作流处理
5. **流式响应**：实时返回处理过程和结果

![Workflow Collection](assets/workflow_collection.png)
*图2: 工作流集合*

## 快速开始 (Quickstart)

### 环境要求

- Python 3.12+
- uv 包管理器
- redis 6.0+
- MongoDB 5.0+

### 安装依赖

```bash
# 使用 uv 安装依赖
uv sync
```

### 配置文件

在启动前，需要配置相关环境变量和配置文件：

1. 数据库配置 (`config/db.yml`)
2. JWT 配置 (`config/jwt.yml`)
3. LLM 配置 (`config/llm.yml`)
4. 文件存储配置 (`config/file.yml`)

参考 `config/example/` 目录下的示例文件创建相应配置。

### 启动数据库服务
```bash

cd mcp_chatbot

# 设置开发模式
export ENV_MODE=dev

# 如果使用云服务，可以设置为远程的访问地址
export MONGODB_URI=mongodb://localhost:27017/
export REDIS_URI=redis://localhost:6379/0

# 本地启动数据库
# 需先配置config/mongod_dev.conf或者mongod_prod.conf文件，指定数据库持久化路径
bash start.sh

```

### 启动后端服务

```bash
# 开发环境启动
uv run python main.py

# 或指定主机和端口
uv run python main.py --host 0.0.0.0 --port 8000
```
或者

```bash
source .venv/bin/activate

uvicorn main:app --host 0.0.0.0 --port 8000
```

服务默认运行在 `http://localhost:8000`。

### MCP集成
在`config/mcp_config.json`中集成MCP服务
```json

{
    "mcpServers": {
      "Test": {
        "type": "stdio",
        "command": "python",
        "args": ["main.py"]
      }
    }
}

```

## 部署方法

### 部署准备
```bash
# 在.env中填写配置，在docker-compose.yml可以指定其他的环境文件
cp .env.example .env

```

### Docker 部署

```bash
# 构建镜像
docker build -t mcp-chatbot .

# 运行容器
docker run -p 8000:8000 mcp-chatbot
```

### Docker Compose 部署

```bash
# 使用 docker-compose 启动服务（包括Redis和MongoDB）
docker-compose up -d
```


## 项目架构

```
.
├── chatbot/                # 核心聊天机器人模块
│   ├── agents/             # 智能体实现
│   ├── flow/               # 规划工作流实现
│   ├── flow_stable/        # 固定工作流实现
│   ├── models/             # 数据模型
│   ├── prompt/             # 提示词模板
│   ├── routers/            # API 路由
│   ├── services/           # 业务服务
│   └── tools/              # 工具实现
├── config/                 # 配置文件
├── files/                  # 文件管理模块
├── mcp_servers/            # MCP 服务端实现
├── user/                   # 用户管理模块
├── utils/                  # 工具函数
└── main.py                 # 应用入口
```

## API 接口文档

### 用户管理模块

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/user/register` | 用户注册 |
| POST | `/user/login` | 用户登录 |
| POST | `/user/logout` | 用户退出登录 |
| GET | `/user/{user_id}` | 获取用户信息 |
| PUT | `/user/{user_id}` | 更新用户信息 |
| PUT | `/user/{user_id}/password` | 修改用户密码 |

### 聊天会话模块

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/session/add` | 创建新的聊天会话 |
| POST | `/session/delete` | 删除聊天会话 |
| POST | `/session/update` | 修改会话标题 |
| GET | `/session/detail` | 获取指定会话的详细信息 |
| GET | `/session/list` | 获取用户的会话列表 |
| GET | `/session/messages` | 获取会话的消息列表 |

### 聊天消息模块

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/chat/stream/mcp` | 使用 MCP 工具进行流式对话 |
| POST | `/chat/plan_flow` | 规划流程执行 |
| POST | `/chat/molecule_flow` | 疾病相关分子优化流程 |
| POST | `/chat/func_mol_flow` | OPV 分子优化流程 |
| POST | `/chat/agent_flow` | 智能 Agent 路由流程 |

### 文件管理模块

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/files/upload` | 上传文件 |
| DELETE | `/files/{file_id}` | 删除文件 |
| GET | `/files/{filename}` | 下载文件 |

## 分子渲染模块

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/render/getMolBlock_with_3D` | 根据 SMILES 生成 3D 分子结构块 |