import hashlib
from analysis.hashing import calculate_sha256


def test_sha256_hash(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello")

    expected = hashlib.sha256(b"hello").hexdigest()

    assert calculate_sha256(sample) == expected