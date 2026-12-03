from pathlib import Path
import string


def extract_strings(file_path: Path, min_length: int = 4) -> list[str]:
    if min_length < 1:
        raise ValueError("min_length must be at least 1.")

    data = file_path.read_bytes()
    results = []
    current = []

    for byte in data:
        char = chr(byte)

        if char in string.printable and char not in "\t\n\r\x0b\x0c":
            current.append(char)
        else:
            if len(current) >= min_length:
                results.append("".join(current))
            current = []

    if len(current) >= min_length:
        results.append("".join(current))

    return results