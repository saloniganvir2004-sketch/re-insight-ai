from analysis.strings import extract_strings


def test_extract_strings(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"\x00Hello World\x00abc\x00Reverse Engineering")

    result = extract_strings(sample)

    assert "Hello World" in result
    assert "Reverse Engineering" in result
    assert "abc" not in result


def test_custom_min_length(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"\x00abc\x00")

    assert extract_strings(sample, min_length=3) == ["abc"]