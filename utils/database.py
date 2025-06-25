from sqlmodel import SQLModel, create_engine, Session
from config.settings import settings
import os
import redis
import pymongo
import pymongo.errors
from loguru import logger
from pathlib import Path
import urllib.parse
import subprocess

from utils.misc import get_work_dir

# 获取环境变量
env_mode = os.getenv('ENV_MODE', 'dev')

if env_mode == 'dev':
    DATABASE_URL = settings.sqlite.dev_url
    mongo_cfg_path = str(get_work_dir().joinpath('config', 'mongod_dev.conf'))
else:
    DATABASE_URL = settings.sqlite.prod_url
    mongo_cfg_path = str(get_work_dir().joinpath('config', 'mongod_prod.conf'))
    
engine = create_engine(DATABASE_URL, echo=settings.sqlite.echo)

async def create_db_and_tables():
    SQLModel.metadata.create_all(engine)
    logger.info('Created database tables')

def get_session():
    with Session(engine) as session:
        yield session 

def get_session_context():
    return Session(engine)



redis_url = urllib.parse.urlparse(url=os.getenv('REDIS_URL', 'redis://127.0.0.1:6379/0'))
redis_conn_pool = redis.BlockingConnectionPool(
    host=redis_url.hostname, 
    port=redis_url.port, 
    db=int(redis_url.path[1:]),
    password=redis_url.password,
    decode_responses=True,
)


def get_redis_connection():
    r = redis.Redis(connection_pool=redis_conn_pool)
    try:
        r.ping()
    except redis.exceptions.ConnectionError:
        logger.warning('Redis connection error')
    except Exception as exc:
        logger.exception(exc)
    else:
        return r


mongo_cli = pymongo.AsyncMongoClient(
    host=os.getenv('MONGODB_URI', 'mongodb://127.0.0.1:27017/'),
    serverSelectionTimeoutMS=1000,
)


async def ping_mongo_ok() -> bool:
    try:
        await mongo_cli.admin.command('ping')
    except pymongo.errors.ServerSelectionTimeoutError:
        logger.warning('MongoDB ping timeout')
        return False
    except Exception as exc:
        logger.exception(exc)
        return False
    else:
        return True



    

async def prepare_mongodb():
    if not await ping_mongo_ok() or mongo_cfg_path is None:
        return
    
    db = mongo_cli.get_database('mcp_chatbot')
    collection = db.get_collection('chat_history_messages')
    await collection.drop_indexes()
    await collection.create_indexes([
        pymongo.IndexModel(
            keys=[('session_id', pymongo.HASHED)],
            name='session_id',
        ),
        pymongo.IndexModel(
            keys=[('created_at', pymongo.DESCENDING)],
            name='created_at',
        )
    ])
    
    collection = db.get_collection('chat_history_sessions')
    await collection.drop_indexes()
    await collection.create_indexes([
        pymongo.IndexModel(
            keys=[('user_id', pymongo.HASHED)],
            name='user_id',
        ),
        pymongo.IndexModel(
            keys=[('created_at', pymongo.DESCENDING)],
            name='created_at',
        ),
        pymongo.IndexModel(
            keys=[('updated_at', pymongo.DESCENDING)],
            name='updated_at',
        )
    ])
   

async def shutdown_databases():
    redis_conn_pool.close()
    await mongo_cli.close()
    subprocess.run(['redis-cli', 'shutdown'])
    if await ping_mongo_ok() and mongo_cfg_path:
        subprocess.run(['mongod', '--config', mongo_cfg_path, '--shutdown'])
    logger.debug('Closed database connections')