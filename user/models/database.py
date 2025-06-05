from sqlmodel import SQLModel, create_engine, Session
from config.settings import settings

DATABASE_URL = settings.sqlite.url
engine = create_engine(DATABASE_URL, echo=settings.sqlite.echo)

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session 

def get_session_context():
    return Session(engine)