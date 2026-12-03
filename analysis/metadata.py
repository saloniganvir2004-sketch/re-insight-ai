"""Binary format, architecture, entropy, and header metadata extraction using LIEF."""

from __future__ import annotations

import math
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import lief


def calculate_shannon_entropy(data: bytes) -> float:
    """Compute Shannon entropy (0.0 to 8.0 bits/byte) for a byte buffer."""
    if not data:
        return 0.0
    length = len(data)
    counts = Counter(data)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 4)


def _clean_enum_name(value: Any, default: str = "Unknown") -> str:
    if value is None:
        return default
    text = str(value)
    if "." in text:
        text = text.split(".")[-1]
    return text or default


def _detect_format_from_header(header: bytes, binary: Any) -> str:
    if header.startswith(b"\x7fELF"):
        return "ELF"
    if header[:2] == b"MZ":
        return "PE"
    if header in (
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xca\xfe\xba\xbf",
    ) or (binary is not None and "MACHO" in str(type(binary)).upper()):
        return "Mach-O / Universal Binary"
    return "Unknown"


def _extract_architecture_and_details(binary: Any, file_format: str) -> dict[str, Any]:
    details: dict[str, Any] = {
        "architecture": "Unknown",
        "bits": None,
        "endianness": None,
        "binary_type": None,
        "entrypoint": None,
        "is_pie": None,
        "has_nx": None,
        "lief_parsed": binary is not None,
    }

    if binary is None:
        return details

    # Handle Universal / Fat Mach-O binary by inspecting slices
    if isinstance(binary, lief.MachO.FatBinary):
        slices = list(binary)
        if slices:
            arch_names = [_clean_enum_name(getattr(s.header, "cpu_type", None)) for s in slices]
            primary = slices[0]
            details["architecture"] = ", ".join(dict.fromkeys(arch_names))
            details["bits"] = 64 if getattr(primary.header, "is_64bit", False) else 32
            details["endianness"] = "little"
            details["binary_type"] = _clean_enum_name(getattr(primary.header, "file_type", None))
            details["entrypoint"] = hex(primary.entrypoint) if hasattr(primary, "entrypoint") else None
            details["is_pie"] = getattr(primary, "is_pie", None)
            details["has_nx"] = getattr(primary, "has_nx", None)
        return details

    header_obj = getattr(binary, "header", None)
    if header_obj is not None:
        if file_format == "ELF":
            details["architecture"] = _clean_enum_name(getattr(header_obj, "machine_type", None))
            id_class = _clean_enum_name(getattr(header_obj, "identity_class", None))
            details["bits"] = 64 if "64" in id_class else (32 if "32" in id_class else None)
            id_data = _clean_enum_name(getattr(header_obj, "identity_data", None))
            details["endianness"] = "big" if "MSB" in id_data else ("little" if "LSB" in id_data else None)
            details["binary_type"] = _clean_enum_name(getattr(header_obj, "file_type", None))
        elif file_format == "PE":
            details["architecture"] = _clean_enum_name(getattr(header_obj, "machine", None))
            opt = getattr(binary, "optional_header", None)
            if opt is not None:
                magic = _clean_enum_name(getattr(opt, "magic", None))
                details["bits"] = 64 if "PE32_PLUS" in magic or "64" in magic else 32
            details["endianness"] = "little"
            chars = [str(c) for c in getattr(header_obj, "characteristics_list", [])]
            details["binary_type"] = "DLL" if any("DLL" in c for c in chars) else "Executable"
        elif "Mach-O" in file_format:
            details["architecture"] = _clean_enum_name(getattr(header_obj, "cpu_type", None))
            if hasattr(header_obj, "is_64bit"):
                details["bits"] = 64 if header_obj.is_64bit else 32
            details["endianness"] = "little"
            details["binary_type"] = _clean_enum_name(getattr(header_obj, "file_type", None))
        else:
            details["architecture"] = _clean_enum_name(getattr(header_obj, "machine_type", None))

    if hasattr(binary, "entrypoint"):
        try:
            details["entrypoint"] = hex(int(binary.entrypoint))
        except Exception:
            details["entrypoint"] = None

    details["is_pie"] = getattr(binary, "is_pie", None)
    details["has_nx"] = getattr(binary, "has_nx", None)
    return details


def get_file_metadata(file_path: Path) -> dict[str, Any]:
    """Extract format, architecture, size, entropy, and binary header metadata."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise ValueError("Path must point to an existing file.")

    raw_bytes = file_path.read_bytes()
    header = raw_bytes[:4]

    # Silence LIEF stdout warnings for non-executable/malformed test files
    lief.logging.disable()
    try:
        binary = lief.parse(str(file_path))
    except Exception:
        binary = None

    file_format = _detect_format_from_header(header, binary)
    arch_details = _extract_architecture_and_details(binary, file_format)

    return {
        "filename": file_path.name,
        "file_size": file_path.stat().st_size,
        "file_format": file_format,
        "architecture": arch_details["architecture"],
        "bits": arch_details["bits"],
        "endianness": arch_details["endianness"],
        "binary_type": arch_details["binary_type"],
        "entrypoint": arch_details["entrypoint"],
        "is_pie": arch_details["is_pie"],
        "has_nx": arch_details["has_nx"],
        "file_entropy": calculate_shannon_entropy(raw_bytes),
        "lief_parsed": arch_details["lief_parsed"],
        "analyzed_on": platform.system(),
    }
