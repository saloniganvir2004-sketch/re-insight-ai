import hashlib
import os
from pathlib import Path

from analysis.hashing import calculate_hashes
from analysis.indicators import categorize_strings, extract_suspicious_indicators
from analysis.inspector import inspect_binary_full
from analysis.metadata import calculate_shannon_entropy, get_file_metadata
from analysis.static_analyzer import analyze_binary_static


def test_calculate_hashes(tmp_path):
    sample = tmp_path / "data.bin"
    payload = b"RE-Insight-AI"
    sample.write_bytes(payload)

    hashes = calculate_hashes(sample)
    assert hashes["md5"] == hashlib.md5(payload).hexdigest()
    assert hashes["sha1"] == hashlib.sha1(payload).hexdigest()
    assert hashes["sha256"] == hashlib.sha256(payload).hexdigest()


def test_shannon_entropy():
    assert calculate_shannon_entropy(b"") == 0.0
    assert calculate_shannon_entropy(b"\x00" * 1024) == 0.0
    high_entropy = calculate_shannon_entropy(bytes(range(256)) * 4)
    assert high_entropy == 8.0


def test_static_analysis_sample_macho():
    sample = Path("data/sample_programs/sample")
    result = analyze_binary_static(sample)

    meta = result["metadata"]
    assert meta["file_format"] == "Mach-O / Universal Binary"
    assert meta["architecture"] == "ARM64"
    assert meta["bits"] == 64
    assert meta["lief_parsed"] is True

    assert len(result["sections"]) >= 3
    assert len(result["segments"]) >= 2
    assert "/usr/lib/libSystem.B.dylib" in result["imports"]["libraries"]
    assert any("printf" in fn for fn in result["imports"]["functions"])
    assert any(exp["name"] == "_main" for exp in result["exports"])
    assert result["functions"]["total_count"] >= 2
    assert "Reverse Engineering" in result["strings"]["items"]


def test_static_analysis_unknown_file(tmp_path):
    unknown = tmp_path / "payload.dat"
    unknown.write_bytes(b"https://example.org/test 192.168.1.50 /bin/sh -c whoami")

    result = analyze_binary_static(unknown)
    assert result["metadata"]["file_format"] == "Unknown"
    assert result["metadata"]["lief_parsed"] is False
    assert result["sections"] == []
    assert result["suspicious_indicators"]["indicator_count"] >= 2
    assert "https://example.org/test" in result["strings"]["categorized"]["urls"]
    assert "192.168.1.50" in result["strings"]["categorized"]["ipv4_addresses"]


def test_categorize_strings_and_indicators():
    strings = [
        "http://malicious.example/payload.bin",
        "10.0.0.42",
        "/bin/sh",
        "C:\\Windows\\System32\\cmd.exe",
    ]
    cats = categorize_strings(strings)
    assert "http://malicious.example/payload.bin" in cats["urls"]
    assert "10.0.0.42" in cats["ipv4_addresses"]
    assert "/bin/sh" in cats["unix_paths"]
    assert "C:\\Windows\\System32\\cmd.exe" in cats["windows_paths"]

    indicators = extract_suspicious_indicators(
        metadata={"file_entropy": 7.65, "lief_parsed": True, "has_nx": False, "is_pie": False},
        sections=[{"name": ".upx0", "entropy": 7.8, "size": 4096, "flags": ["MEM_WRITE", "MEM_EXECUTE"]}],
        segments=[{"name": "LOAD", "flags": ["READ", "WRITE", "EXEC"]}],
        imported_functions=["VirtualAllocEx", "WriteProcessMemory", "IsDebuggerPresent", "connect"],
        strings=strings,
    )
    categories = {item["category"] for item in indicators["indicators"]}
    assert "high_entropy_binary" in categories
    assert "high_entropy_sections" in categories
    assert "writable_executable_memory" in categories
    assert "suspicious_api_process_injection_and_memory" in categories
    assert "suspicious_api_anti_debug_and_evasion" in categories
    assert "missing_binary_mitigations" in categories
    assert indicators["severity_counts"]["high"] >= 3


def test_inspect_binary_full_without_ghidra():
    res = inspect_binary_full("data/sample_programs/sample", include_ghidra=False)
    assert "static_analysis" in res
    assert res["ghidra_analysis"] is None
    assert res["static_analysis"]["metadata"]["architecture"] == "ARM64"


def test_get_file_metadata_preserves_contract(tmp_path):
    sample = tmp_path / "random_bytes.bin"
    sample.write_bytes(os.urandom(256))
    meta = get_file_metadata(sample)
    for key in ("filename", "file_size", "file_format", "architecture", "analyzed_on"):
        assert key in meta
