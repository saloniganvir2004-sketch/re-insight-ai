import pytest
from analysis.file_validator import validate_file


def test_valid_file(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"test")

    assert validate_file(str(sample)) == sample


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        validate_file("missing_file.bin")


def test_empty_file(tmp_path):
    sample = tmp_path / "empty.bin"
    sample.write_bytes(b"")

    with pytest.raises(ValueError):
        validate_file(str(sample))


def test_directory_rejected(tmp_path):
    with pytest.raises(ValueError):
        validate_file(str(tmp_path))