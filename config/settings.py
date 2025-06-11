from datetime import timedelta
from pathlib import Path
from typing import Dict, Any
import yaml
from pydantic import BaseModel

class JWTSettings(BaseModel):
    secret_key: str
    algorithm: str
    access_token_expire_minutes: int
    token_url: str
    token_type: str

    @property
    def token_expire_delta(self) -> timedelta:
        return timedelta(minutes=self.access_token_expire_minutes)

class SqliteSettings(BaseModel):
    dev_url: str
    prod_url: str
    echo: bool
    pool_size: int

class RedisSettings(BaseModel):
    url: str
    expire_time: int
    db: int

class MongoDBSettings(BaseModel):
    url: str
    database: str

class LLMSettings(BaseModel):
    gpt: Dict[str, Any]
    embedding_function: Dict[str, Any]

class Settings(BaseModel):
    jwt: JWTSettings
    sqlite: SqliteSettings
    mongodb: MongoDBSettings
    llm: LLMSettings
    redis: RedisSettings

def load_config() -> Settings:
    db_config_path = Path(__file__).parent / "db.yml"
    jwt_config_path = Path(__file__).parent / "jwt.yml"
    llm_config_path = Path(__file__).parent / "llm.yml"
    with open(db_config_path, 'r') as f:
        db_config_data = yaml.safe_load(f)
    with open(jwt_config_path, 'r') as f:
        jwt_config_data = yaml.safe_load(f)
    with open(llm_config_path, 'r') as f:
        llm_config_data = yaml.safe_load(f)
    return Settings(
        jwt=JWTSettings(**jwt_config_data['jwt']),
        sqlite=SqliteSettings(**db_config_data['sqlite']),
        mongodb=MongoDBSettings(**db_config_data['mongodb']),
        llm=LLMSettings(**llm_config_data),
        redis=RedisSettings(**db_config_data['redis'])
    )

# 创建全局配置实例
settings = load_config() 