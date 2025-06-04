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

class DatabaseSettings(BaseModel):
    url: str
    echo: bool
    pool_size: int

class Settings(BaseModel):
    jwt: JWTSettings
    database: DatabaseSettings

def load_config() -> Settings:
    db_config_path = Path(__file__).parent / "db.yml"
    jwt_config_path = Path(__file__).parent / "jwt.yml"
    with open(db_config_path, 'r') as f:
        db_config_data = yaml.safe_load(f)
    with open(jwt_config_path, 'r') as f:
        jwt_config_data = yaml.safe_load(f)
    return Settings(
        jwt=JWTSettings(**jwt_config_data['jwt']),
        database=DatabaseSettings(**db_config_data['database'])
    )

# 创建全局配置实例
settings = load_config() 