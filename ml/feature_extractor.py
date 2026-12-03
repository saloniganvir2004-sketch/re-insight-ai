"""EMBER-2018 v2 (2,381-dim) static feature extractor compatible with LIEF 1.0."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import lief
import numpy as np
from sklearn.feature_extraction import FeatureHasher

from analysis.metadata import get_file_metadata
from ml.feature_names import DATA_DIRECTORY_NAMES, EMBER_FEATURE_DIM, get_ember_feature_names

_ALL_STRINGS_RE = re.compile(rb"[\x20-\x7f]{5,}")
_PATHS_RE = re.compile(rb"c:\\", re.IGNORECASE)
_URLS_RE = re.compile(rb"https?://", re.IGNORECASE)
_REGISTRY_RE = re.compile(rb"HKEY_")
_MZ_RE = re.compile(rb"MZ")


def _byte_histogram(bytez: bytes) -> np.ndarray:
    arr = np.frombuffer(bytez, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float32)
    total = counts.sum()
    return counts / total if total > 0 else counts


def _byte_entropy_histogram(bytez: bytes, step: int = 1024, window: int = 2048) -> np.ndarray:
    output = np.zeros((16, 16), dtype=np.int64)
    a = np.frombuffer(bytez, dtype=np.uint8)

    def _entropy_bin(block: np.ndarray) -> tuple[int, np.ndarray]:
        c = np.bincount(block >> 4, minlength=16)
        denom = float(len(block)) if len(block) > 0 else 1.0
        p = c.astype(np.float32) / denom
        wh = np.where(c)[0]
        h = float(np.sum(-p[wh] * np.log2(p[wh])) * 2.0) if len(wh) > 0 else 0.0
        hbin = min(15, max(0, int(h * 2)))
        return hbin, c

    if a.shape[0] == 0:
        return output.flatten().astype(np.float32)

    if a.shape[0] < window:
        hbin, c = _entropy_bin(a)
        output[hbin, :] += c
    else:
        shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
        strides = a.strides + (a.strides[-1],)
        blocks = np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)[::step, :]
        for block in blocks:
            hbin, c = _entropy_bin(block)
            output[hbin, :] += c

    flat = output.flatten().astype(np.float32)
    total = flat.sum()
    return flat / total if total > 0 else flat


def _string_features(bytez: bytes) -> np.ndarray:
    allstrings = _ALL_STRINGS_RE.findall(bytez)
    if allstrings:
        lengths = [len(s) for s in allstrings]
        avlength = float(sum(lengths)) / len(lengths)
        joined = np.frombuffer(b"".join(allstrings), dtype=np.uint8)
        shifted = np.clip(joined.astype(np.int32) - 0x20, 0, 95)
        c = np.bincount(shifted, minlength=96).astype(np.float32)
        csum = float(c.sum())
        p = c / csum if csum > 0 else c
        wh = np.where(c > 0)[0]
        h = float(np.sum(-p[wh] * np.log2(p[wh]))) if len(wh) > 0 else 0.0
        dist = c / csum if csum > 0 else c
    else:
        avlength = 0.0
        csum = 0.0
        h = 0.0
        dist = np.zeros(96, dtype=np.float32)

    return np.hstack(
        [
            float(len(allstrings)),
            avlength,
            csum,
            dist,
            h,
            float(len(_PATHS_RE.findall(bytez))),
            float(len(_URLS_RE.findall(bytez))),
            float(len(_REGISTRY_RE.findall(bytez))),
            float(len(_MZ_RE.findall(bytez))),
        ]
    ).astype(np.float32)


def _general_features(bytez: bytes, pe_binary: lief.PE.Binary | None) -> np.ndarray:
    if pe_binary is None:
        return np.asarray([len(bytez), 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    has_sig = int(bool(getattr(pe_binary, "has_signatures", False)))
    return np.asarray(
        [
            len(bytez),
            int(getattr(pe_binary, "virtual_size", 0) or 0),
            int(bool(getattr(pe_binary, "has_debug", False))),
            len(getattr(pe_binary, "exported_functions", [])),
            len(getattr(pe_binary, "imported_functions", [])),
            int(bool(getattr(pe_binary, "has_relocations", False))),
            int(bool(getattr(pe_binary, "has_resources", False))),
            has_sig,
            int(bool(getattr(pe_binary, "has_tls", False))),
            len(getattr(pe_binary, "symbols", [])),
        ],
        dtype=np.float32,
    )


def _header_features(pe_binary: lief.PE.Binary | None) -> np.ndarray:
    timestamp = 0.0
    machine = ""
    characteristics: list[str] = []
    subsystem = ""
    dll_chars: list[str] = []
    magic = ""
    opt_vals = [0.0] * 11

    if pe_binary is not None:
        hdr = getattr(pe_binary, "header", None)
        if hdr is not None:
            timestamp = float(getattr(hdr, "time_date_stamps", 0) or 0)
            machine = str(getattr(hdr, "machine", "")).split(".")[-1]
            characteristics = [
                str(c).split(".")[-1] for c in getattr(hdr, "characteristics_list", [])
            ]
        opt = getattr(pe_binary, "optional_header", None)
        if opt is not None:
            subsystem = str(getattr(opt, "subsystem", "")).split(".")[-1]
            dll_chars = [
                str(c).split(".")[-1] for c in getattr(opt, "dll_characteristics_lists", [])
            ]
            magic = str(getattr(opt, "magic", "")).split(".")[-1]
            opt_vals = [
                float(getattr(opt, "major_image_version", 0) or 0),
                float(getattr(opt, "minor_image_version", 0) or 0),
                float(getattr(opt, "major_linker_version", 0) or 0),
                float(getattr(opt, "minor_linker_version", 0) or 0),
                float(getattr(opt, "major_operating_system_version", 0) or 0),
                float(getattr(opt, "minor_operating_system_version", 0) or 0),
                float(getattr(opt, "major_subsystem_version", 0) or 0),
                float(getattr(opt, "minor_subsystem_version", 0) or 0),
                float(getattr(opt, "sizeof_code", 0) or 0),
                float(getattr(opt, "sizeof_headers", 0) or 0),
                float(getattr(opt, "sizeof_heap_commit", 0) or 0),
            ]

    return np.hstack(
        [
            timestamp,
            FeatureHasher(10, input_type="string").transform([[machine]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([characteristics]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([[subsystem]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([dll_chars]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([[magic]]).toarray()[0],
            np.asarray(opt_vals, dtype=np.float32),
        ]
    ).astype(np.float32)


def _section_features(pe_binary: lief.PE.Binary | None) -> np.ndarray:
    if pe_binary is None:
        return np.zeros(255, dtype=np.float32)

    entry_section = ""
    try:
        imagebase = int(getattr(pe_binary, "imagebase", 0) or 0)
        ep = int(getattr(pe_binary, "entrypoint", 0) or 0)
        sec = pe_binary.section_from_rva(max(0, ep - imagebase))
        if sec is not None:
            entry_section = sec.name
    except Exception:
        for s in getattr(pe_binary, "sections", []):
            if lief.PE.Section.CHARACTERISTICS.MEM_EXECUTE in getattr(s, "characteristics_lists", []):
                entry_section = s.name
                break

    sections = []
    for s in getattr(pe_binary, "sections", []):
        props = [str(c).split(".")[-1] for c in getattr(s, "characteristics_lists", [])]
        sections.append(
            {
                "name": getattr(s, "name", "") or "",
                "size": int(getattr(s, "size", 0) or 0),
                "entropy": float(getattr(s, "entropy", 0.0) or 0.0),
                "vsize": int(getattr(s, "virtual_size", 0) or 0),
                "props": props,
            }
        )

    general = [
        len(sections),
        sum(1 for s in sections if s["size"] == 0),
        sum(1 for s in sections if s["name"] == ""),
        sum(1 for s in sections if "MEM_READ" in s["props"] and "MEM_EXECUTE" in s["props"]),
        sum(1 for s in sections if "MEM_WRITE" in s["props"]),
    ]

    sec_sizes = [(s["name"], s["size"]) for s in sections]
    sec_entropy = [(s["name"], s["entropy"]) for s in sections]
    sec_vsize = [(s["name"], s["vsize"]) for s in sections]
    entry_chars = [p for s in sections for p in s["props"] if s["name"] == entry_section]

    return np.hstack(
        [
            np.asarray(general, dtype=np.float32),
            FeatureHasher(50, input_type="pair").transform([sec_sizes]).toarray()[0],
            FeatureHasher(50, input_type="pair").transform([sec_entropy]).toarray()[0],
            FeatureHasher(50, input_type="pair").transform([sec_vsize]).toarray()[0],
            FeatureHasher(50, input_type="string").transform([[entry_section]]).toarray()[0],
            FeatureHasher(50, input_type="string").transform([entry_chars]).toarray()[0],
        ]
    ).astype(np.float32)


def _imports_features(pe_binary: lief.PE.Binary | None) -> np.ndarray:
    if pe_binary is None:
        return np.zeros(1280, dtype=np.float32)

    imports: dict[str, list[str]] = {}
    for lib in getattr(pe_binary, "imports", []):
        lib_name = getattr(lib, "name", "") or ""
        imports.setdefault(lib_name, [])
        for entry in getattr(lib, "entries", []):
            if getattr(entry, "is_ordinal", False):
                imports[lib_name].append(f"ordinal{entry.ordinal}")
            else:
                imports[lib_name].append((getattr(entry, "name", "") or "")[:10000])

    libraries = list({lib.lower() for lib in imports})
    lib_hashed = FeatureHasher(256, input_type="string").transform([libraries]).toarray()[0]
    qualified = [f"{lib.lower()}:{fn}" for lib, flist in imports.items() for fn in flist]
    imp_hashed = FeatureHasher(1024, input_type="string").transform([qualified]).toarray()[0]
    return np.hstack([lib_hashed, imp_hashed]).astype(np.float32)


def _exports_features(pe_binary: lief.PE.Binary | None) -> np.ndarray:
    if pe_binary is None:
        return np.zeros(128, dtype=np.float32)
    exports = [str(getattr(exp, "name", exp))[:10000] for exp in getattr(pe_binary, "exported_functions", [])]
    return FeatureHasher(128, input_type="string").transform([exports]).toarray()[0].astype(np.float32)


def _data_directories_features(pe_binary: lief.PE.Binary | None) -> np.ndarray:
    features = np.zeros(2 * len(DATA_DIRECTORY_NAMES), dtype=np.float32)
    if pe_binary is None:
        return features
    dirs = list(getattr(pe_binary, "data_directories", []))
    for i in range(min(len(DATA_DIRECTORY_NAMES), len(dirs))):
        features[2 * i] = float(getattr(dirs[i], "size", 0) or 0)
        features[2 * i + 1] = float(getattr(dirs[i], "rva", 0) or 0)
    return features


def extract_ember_features_from_bytes(bytez: bytes) -> np.ndarray:
    """Extract a 2,381-dimensional EMBER-2018 v2 feature vector from raw file bytes."""
    lief.logging.disable()
    pe_binary: lief.PE.Binary | None = None
    try:
        parsed = lief.PE.parse(list(bytez))
        if isinstance(parsed, lief.PE.Binary):
            pe_binary = parsed
    except Exception:
        pe_binary = None

    vec = np.hstack(
        [
            _byte_histogram(bytez),
            _byte_entropy_histogram(bytez),
            _string_features(bytez),
            _general_features(bytez, pe_binary),
            _header_features(pe_binary),
            _section_features(pe_binary),
            _imports_features(pe_binary),
            _exports_features(pe_binary),
            _data_directories_features(pe_binary),
        ]
    ).astype(np.float32)

    assert vec.shape == (EMBER_FEATURE_DIM,), f"Expected {EMBER_FEATURE_DIM}, got {vec.shape}"
    return vec


def extract_ember_features_from_file(file_path: str | Path) -> dict[str, Any]:
    """Extract EMBER features and domain applicability metadata for a binary file."""
    path = Path(file_path)
    bytez = path.read_bytes()
    metadata = get_file_metadata(path)
    vector = extract_ember_features_from_bytes(bytez)
    file_format = metadata.get("file_format", "Unknown")
    is_pe = file_format == "PE"

    return {
        "vector": vector,
        "feature_names": get_ember_feature_names(),
        "file_format": file_format,
        "is_pe": is_pe,
        "domain_applicability": "in_domain" if is_pe else "out_of_domain_warning",
        "domain_note": (
            "Binary is Windows PE (in-domain for EMBER-2018 malware classifier)."
            if is_pe
            else (
                f"Binary format is '{file_format}', whereas the EMBER-2018 classifier is trained "
                "exclusively on Windows PE executables. PE-specific features default to zero; "
                "prioritize static indicators and Ghidra analysis for non-PE binaries."
            )
        ),
    }
