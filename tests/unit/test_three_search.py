"""Проверки клиентской очереди без облачных вызовов."""
import gzip
import json
from types import SimpleNamespace
import pytest

from search_rl_env.overnight import three


def test_remote_hash_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(three, 'ROOT', tmp_path)
    uploads = []
    def blob(path):
        def send(value, **kwargs):
            raw = gzip.decompress(value)
            assert three.hashlib.sha256(raw).hexdigest() == path.split('/')[-1]
            uploads.append(json.loads(raw))
        return SimpleNamespace(upload_from_string=send,
            download_as_bytes=lambda **kwargs: b'{"result":[3,2,1],"seconds":0.1}')
    remote = three.Remote.__new__(three.Remote)
    remote.prefix = 'three/test'
    remote.name = 'trust'
    remote.bucket = SimpleNamespace(blob=blob)
    monkeypatch.setattr(three.time,'sleep',lambda delay: None)
    for _ in range(2):
        assert remote.call('dense','запрос') == [3,2,1]
    assert len(uploads)==1
    assert set(uploads[0]) == {'query','docs','name','kind'}
    remote.name = 'browse'
    remote.call('dense','запрос')
    assert len(uploads)==2
    remote.call('rank','запрос',['a','b','c'])
    assert len(uploads)==3


def test_wrong_corpus_rejected():
    remote = three.Remote.__new__(three.Remote)
    remote.ready = SimpleNamespace(download_as_text=lambda: 'another')
    remote.digest = 'expected'
    with pytest.raises(ValueError):
        remote.verify()
