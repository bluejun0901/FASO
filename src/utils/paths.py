import os
from pathlib import Path

from dotenv import load_dotenv


def resource_path(variable: str, default: str) -> Path:
    """Resolve a resource relative to the project root by default."""
    load_dotenv()
    project = Path(os.getenv("PROJECT_ROOT") or Path.cwd()).expanduser().resolve()
    path = Path(os.getenv(variable) or default).expanduser()
    return (project / path).resolve()


def csv_path(data_root: Path, config, split: str) -> Path:
    path = data_root / config.dataset_name
    return path / f"{split}.csv" if path.is_dir() else path
