import os
from pathlib import Path


def get_work_dir() -> Path:
    return Path(os.getcwd()).absolute()


def get_project_root() -> Path:
    return get_work_dir().parent