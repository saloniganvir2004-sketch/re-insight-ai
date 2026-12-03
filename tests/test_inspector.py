from analysis.inspector import inspect_file


def test_inspect_file(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"\x00Reverse Engineering\x00")

    result = inspect_file(str(sample))

    assert result["metadata"]["filename"] == "sample.bin"
    assert len(result["sha256"]) == 64
    assert "Reverse Engineering" in result["strings"]