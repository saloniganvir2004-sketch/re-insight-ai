from pathlib import Path


def validate_file(file_path: str) -> Path:
    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError("Path must point to a file.")

    if path.stat().st_size == 0:
        raise ValueError("File is empty.")

    return path