"""Advanced static binary analysis using LIEF (ELF, PE, Mach-O) without execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lief

from analysis.file_validator import validate_file
from analysis.hashing import calculate_hashes
from analysis.indicators import extract_suspicious_indicators
from analysis.metadata import calculate_shannon_entropy, get_file_metadata
from analysis.strings import extract_strings


def _safe_hex(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return hex(int(value))
    except Exception:
        return None


def _select_primary_binary(parsed: Any) -> Any:
    if isinstance(parsed, lief.MachO.FatBinary):
        slices = list(parsed)
        return slices[0] if slices else None
    return parsed


def _extract_sections(binary: Any) -> list[dict[str, Any]]:
    if binary is None or not hasattr(binary, "sections"):
        return []

    sections_out: list[dict[str, Any]] = []
    for sec in binary.sections:
        raw_bytes = bytes(getattr(sec, "content", b"") or b"")
        entropy = getattr(sec, "entropy", None)
        if entropy is None or (isinstance(entropy, float) and entropy == 0.0 and raw_bytes):
            entropy = calculate_shannon_entropy(raw_bytes)

        flags: list[str] = []
        if hasattr(sec, "flags_list"):
            flags = [str(f).split(".")[-1] for f in sec.flags_list]
        elif hasattr(sec, "characteristics_lists"):
            flags = [str(f).split(".")[-1] for f in sec.characteristics_lists]

        vsize = getattr(sec, "virtual_size", None)
        if vsize is None:
            vsize = getattr(sec, "size", 0)

        sections_out.append(
            {
                "name": getattr(sec, "name", "") or "(unnamed)",
                "virtual_address": _safe_hex(getattr(sec, "virtual_address", None)),
                "virtual_size": int(vsize or 0),
                "size": int(getattr(sec, "size", 0) or 0),
                "offset": _safe_hex(getattr(sec, "offset", getattr(sec, "file_offset", None))),
                "entropy": round(float(entropy or 0.0), 4),
                "flags": flags,
            }
        )
    return sections_out


def _extract_segments(binary: Any) -> list[dict[str, Any]]:
    if binary is None or not hasattr(binary, "segments"):
        return []

    segments_out: list[dict[str, Any]] = []
    for seg in binary.segments:
        flags: list[str] = []
        if hasattr(seg, "flags"):
            raw_flags = seg.flags
            if isinstance(raw_flags, int):
                if raw_flags & 4:
                    flags.append("READ")
                if raw_flags & 2:
                    flags.append("WRITE")
                if raw_flags & 1:
                    flags.append("EXEC")
            else:
                flags.append(str(raw_flags).split(".")[-1])
        if hasattr(seg, "init_protection"):
            prot = int(seg.init_protection)
            if prot & 1 and "READ" not in flags:
                flags.append("READ")
            if prot & 2 and "WRITE" not in flags:
                flags.append("WRITE")
            if prot & 4 and "EXEC" not in flags:
                flags.append("EXEC")

        seg_name = getattr(seg, "name", None)
        if not seg_name and hasattr(seg, "type"):
            seg_name = str(seg.type).split(".")[-1]

        segments_out.append(
            {
                "name": seg_name or "LOAD",
                "virtual_address": _safe_hex(getattr(seg, "virtual_address", None)),
                "virtual_size": int(getattr(seg, "virtual_size", 0) or 0),
                "file_offset": _safe_hex(getattr(seg, "file_offset", None)),
                "file_size": int(
                    getattr(seg, "file_size", getattr(seg, "physical_size", 0)) or 0
                ),
                "flags": flags,
            }
        )
    return segments_out


def _extract_imports_and_exports(binary: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    libraries: list[str] = []
    imported_functions: list[str] = []
    grouped: dict[str, list[str]] = {}
    exports: list[dict[str, Any]] = []

    if binary is None:
        return {"libraries": [], "functions": [], "grouped_by_library": {}}, []

    if hasattr(binary, "libraries"):
        for lib in binary.libraries:
            lib_name = getattr(lib, "name", str(lib))
            if lib_name and lib_name not in libraries:
                libraries.append(lib_name)

    if isinstance(binary, lief.PE.Binary) and hasattr(binary, "imports"):
        for imp in binary.imports:
            dll_name = getattr(imp, "name", "unknown.dll")
            if dll_name not in libraries:
                libraries.append(dll_name)
            entries = []
            for entry in getattr(imp, "entries", []):
                ename = getattr(entry, "name", "")
                if not ename and getattr(entry, "is_ordinal", False):
                    ename = f"ordinal_{entry.ordinal}"
                if ename:
                    entries.append(ename)
                    if ename not in imported_functions:
                        imported_functions.append(ename)
            grouped[dll_name] = entries

    if hasattr(binary, "imported_functions"):
        for fn in binary.imported_functions:
            fname = getattr(fn, "name", str(fn))
            if fname and fname not in imported_functions:
                imported_functions.append(fname)

    if hasattr(binary, "exported_functions"):
        for fn in binary.exported_functions:
            fname = getattr(fn, "name", str(fn))
            addr = _safe_hex(getattr(fn, "address", None))
            if fname:
                exports.append({"name": fname, "address": addr})

    return (
        {
            "library_count": len(libraries),
            "function_count": len(imported_functions),
            "libraries": libraries,
            "functions": imported_functions,
            "grouped_by_library": grouped,
        },
        exports,
    )


def _extract_symbols_and_functions(binary: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    symbols_out: list[dict[str, Any]] = []
    functions_out: list[dict[str, Any]] = []

    if binary is None:
        return symbols_out, functions_out

    if hasattr(binary, "symbols"):
        for sym in binary.symbols:
            name = getattr(sym, "name", "")
            if name:
                symbols_out.append(
                    {
                        "name": name,
                        "value": _safe_hex(getattr(sym, "value", None)),
                        "size": int(getattr(sym, "size", 0) or 0),
                    }
                )

    if hasattr(binary, "functions"):
        for fn in binary.functions:
            name = getattr(fn, "name", "") or ""
            addr = _safe_hex(getattr(fn, "address", None))
            size = int(getattr(fn, "size", 0) or 0)
            functions_out.append(
                {
                    "name": name if name else f"sub_{addr or 'unknown'}",
                    "address": addr,
                    "size": size,
                }
            )

    return symbols_out, functions_out


def analyze_binary_static(file_path: str | Path, min_string_length: int = 4) -> dict[str, Any]:
    """Perform comprehensive static analysis on ELF, PE, or Mach-O binaries without execution."""
    path = validate_file(str(file_path))
    hashes = calculate_hashes(path)
    metadata = get_file_metadata(path)
    strings = extract_strings(path, min_length=min_string_length)

    lief.logging.disable()
    try:
        parsed = lief.parse(str(path))
    except Exception:
        parsed = None

    primary = _select_primary_binary(parsed)
    sections = _extract_sections(primary)
    segments = _extract_segments(primary)
    imports, exports = _extract_imports_and_exports(primary)
    symbols, functions = _extract_symbols_and_functions(primary)

    indicators = extract_suspicious_indicators(
        metadata=metadata,
        sections=sections,
        segments=segments,
        imported_functions=imports["functions"],
        strings=strings,
    )

    return {
        "metadata": metadata,
        "hashes": hashes,
        "sha256": hashes["sha256"],
        "sections": sections,
        "segments": segments,
        "imports": imports,
        "exports": exports,
        "symbols": {
            "total_count": len(symbols),
            "items": symbols[:500],
        },
        "functions": {
            "total_count": len(functions),
            "items": functions[:1000],
        },
        "strings": {
            "total_count": len(strings),
            "items": strings[:1000],
            "categorized": indicators["categorized_strings"],
        },
        "suspicious_indicators": {
            "indicator_count": indicators["indicator_count"],
            "severity_counts": indicators["severity_counts"],
            "indicators": indicators["indicators"],
            "matched_api_categories": indicators["matched_api_categories"],
        },
    }
