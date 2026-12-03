import json
import sys
from pathlib import Path

from analysis.inspector import inspect_file


def main():
    if len(sys.argv) != 2:
        print("Usage: python app.py <file_path>")
        sys.exit(1)

    file_path = Path(sys.argv[1])

    try:
        result = inspect_file(str(file_path))
        print(json.dumps(result, indent=4))

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()