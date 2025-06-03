from sqlmodel import SQLModel, create_engine, Session
from pathlib import Path

# 创建数据库目录
DB_DIR = Path("data")
DB_DIR.mkdir(exist_ok=True)

# 数据库URL
DATABASE_URL = f"sqlite:///{DB_DIR}/app.db"

# 创建引擎
engine = create_engine(DATABASE_URL, echo=True)

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session 