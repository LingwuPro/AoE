import hashlib
import io

import pytest

from tools import download


@pytest.mark.parametrize("resume", [True, False])
def test_resume_or_restart(tmp_path, monkeypatch, resume):
    data = b"public-model"
    sha = hashlib.sha256(data).hexdigest()
    dest = tmp_path / "model.pt"
    temp = tmp_path / "model.pt.part"
    temp.write_bytes(data[:4])

    def respond(req, timeout):
        assert req.get_header("Range") == "bytes=4-"
        reply = io.BytesIO(data[4:] if resume else data)
        reply.status = 206 if resume else 200
        reply.headers = {"Content-Range": "bytes 4-11/12"} if resume else {}
        return reply

    monkeypatch.setattr(download, "urlopen", respond)
    download.fetch("https://example.org/a", dest, len(data), sha)
    assert dest.read_bytes() == data and not temp.exists()
    download.fetch("", dest, len(data), sha, verify_only=True)
    with pytest.raises(ValueError, match="SHA-256"):
        download.fetch("", dest, len(data), "0" * 64)
    assert dest.read_bytes() == data


def test_corruption_never_promoted(tmp_path):
    dest = tmp_path / "bad.pt"
    (tmp_path / "bad.pt.part").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        download.fetch("", dest, 3, "0" * 64)
    assert not dest.exists()
    with pytest.raises(FileNotFoundError):
        download.fetch("", dest, 3, "", verify_only=True)
