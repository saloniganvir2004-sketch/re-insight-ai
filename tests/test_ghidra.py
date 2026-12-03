import json
import os
from pathlib import Path

import pytest

from analysis.cfg import build_cfg_graph_data, compute_cfg_metrics, enrich_ghidra_cfg_data
from analysis.ghidra_runner import (
    export_ghidra_json,
    find_ghidra_install,
    is_supported_binary_format,
    run_ghidra_analysis,
)


def _create_fake_ghidra(root: Path, version: str = "12.2") -> Path:
    ghidra_dir = root / f"ghidra_{version}_PUBLIC"
    (ghidra_dir / "support").mkdir(parents=True)
    headless = ghidra_dir / "support" / "analyzeHeadless"
    headless.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    headless.chmod(0o755)
    (ghidra_dir / "Ghidra").mkdir(parents=True)
    (ghidra_dir / "Ghidra" / "application.properties").write_text(
        f"application.version={version}\napplication.release.name=PUBLIC\n",
        encoding="utf-8",
    )
    return ghidra_dir


def test_find_ghidra_from_env(tmp_path, monkeypatch):
    fake_dir = _create_fake_ghidra(tmp_path, "12.2")
    monkeypatch.setenv("GHIDRA_HOME", str(fake_dir))
    install = find_ghidra_install()
    assert install is not None
    assert install.home == fake_dir.resolve()
    assert install.version == "12.2"
    assert install.source == "env:GHIDRA_HOME"


def test_find_ghidra_missing_explicit(tmp_path):
    assert find_ghidra_install(tmp_path / "does_not_exist") is None


def test_supported_binary_formats():
    assert is_supported_binary_format("ELF")
    assert is_supported_binary_format("PE")
    assert is_supported_binary_format("Mach-O / Universal Binary")
    assert not is_supported_binary_format("Unknown")


def test_run_ghidra_unsupported_binary(tmp_path, monkeypatch):
    monkeypatch.setattr("analysis.ghidra_runner.find_ghidra_install", lambda _=None: None)
    sample = tmp_path / "notes.txt"
    sample.write_bytes(b"Plain text content not a binary")

    out_json = tmp_path / "out.json"
    res = run_ghidra_analysis(sample, output_json_path=out_json)

    assert res["status"] == "unsupported_binary"
    assert res["summary"]["function_count"] == 0
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["status"] == "unsupported_binary"


def test_run_ghidra_missing_installation(tmp_path, monkeypatch):
    monkeypatch.setattr("analysis.ghidra_runner.find_ghidra_install", lambda _=None: None)
    sample = tmp_path / "dummy.elf"
    sample.write_bytes(b"\x7fELF" + b"\x00" * 60)

    res = run_ghidra_analysis(sample)
    assert res["status"] == "ghidra_not_found"
    assert res["ghidra_available"] is False
    assert res["functions"] == []


def test_cfg_metrics_and_graph_builder():
    func = {
        "name": "check_auth",
        "address": "1000",
        "cfg": {
            "basic_blocks": [
                {"id": "1000", "start_address": "1000", "end_address": "1010", "size": 16, "instruction_count": 4, "successors": ["1014", "1020"]},
                {"id": "1014", "start_address": "1014", "end_address": "101f", "size": 12, "instruction_count": 3, "successors": ["1030"]},
                {"id": "1020", "start_address": "1020", "end_address": "102f", "size": 16, "instruction_count": 4, "successors": ["1030"]},
                {"id": "1030", "start_address": "1030", "end_address": "103b", "size": 12, "instruction_count": 3, "successors": []},
            ],
            "edges": [
                {"source": "1000", "target": "1014", "flow_type": "CONDITIONAL_JUMP"},
                {"source": "1000", "target": "1020", "flow_type": "FALL_THROUGH"},
                {"source": "1014", "target": "1030", "flow_type": "UNCONDITIONAL_JUMP"},
                {"source": "1020", "target": "1030", "flow_type": "FALL_THROUGH"},
            ],
        },
    }
    metrics = compute_cfg_metrics(func["cfg"])
    assert metrics["node_count"] == 4
    assert metrics["edge_count"] == 4
    assert metrics["total_instructions"] == 14
    assert metrics["branch_block_count"] == 1
    assert metrics["cyclomatic_complexity"] == 2

    graph_data = build_cfg_graph_data(func)
    assert graph_data["function_name"] == "check_auth"
    assert len(graph_data["nodes"]) == 4
    assert len(graph_data["edges"]) == 4

    enriched = enrich_ghidra_cfg_data({"summary": {}, "functions": [func]})
    assert enriched["summary"]["max_cyclomatic_complexity"] == 2
    assert enriched["functions"][0]["cfg_metrics"]["node_count"] == 4


def test_export_ghidra_json(tmp_path):
    target = tmp_path / "nested" / "ghidra.json"
    saved = export_ghidra_json({"status": "success", "functions": []}, target)
    assert saved == target
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "success"


def test_live_ghidra_sample_binary(tmp_path):
    sample_path = Path("data/sample_programs/sample")
    if not sample_path.is_file():
        pytest.skip("Sample binary not present")
    install = find_ghidra_install()
    if install is None or not os.access(install.analyze_headless, os.X_OK):
        pytest.skip("Ghidra installation not accessible in current environment")

    out_json = tmp_path / "sample_ghidra.json"
    res = run_ghidra_analysis(sample_path, output_json_path=out_json)
    assert res["status"] == "success"
    assert res["summary"]["function_count"] >= 1
    assert res["summary"]["decompiled_function_count"] >= 1
    assert res["summary"]["total_basic_blocks"] >= 1
    assert any("Reverse Engineering" in fn.get("decompiled_code", "") for fn in res["functions"])
    assert out_json.is_file()
