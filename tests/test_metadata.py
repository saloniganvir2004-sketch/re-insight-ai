from analysis.metadata import get_file_metadata


def test_elf_metadata(tmp_path):
    sample = tmp_path / "sample.elf"
    sample.write_bytes(b"\x7fELF" + b"\x00" * 60)

    result = get_file_metadata(sample)

    assert result["filename"] == "sample.elf"
    assert result["file_format"] == "ELF"
    assert result["file_size"] == 64


def test_unknown_format(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"Hello World")

    result = get_file_metadata(sample)

    assert result["file_format"] == "Unknown"
def test_pe_metadata(tmp_path):
    sample = tmp_path / "sample.exe"
    sample.write_bytes(b"MZ" + b"\x00" * 62)

    result = get_file_metadata(sample)

    assert result["file_format"] == "PE"


def test_macho_metadata(tmp_path):
    sample = tmp_path / "sample.macho"
    sample.write_bytes(b"\xfe\xed\xfa\xcf" + b"\x00" * 60)

    result = get_file_metadata(sample)

    assert result["file_format"] == "Mach-O / Universal Binary"