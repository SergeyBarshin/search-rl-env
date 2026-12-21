"""Проверка потоковой сборки FAISS для больших корпусов."""

import pytest


def test_collect_streamed_index(tmp_path):
    faiss = pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")
    pytest.importorskip("google.cloud.storage")
    from scripts.gcp.collect_full_index import write_flat_index

    manifest = dict(corpus=dict(chunks=3), pages=[dict(start=0, count=2), dict(start=2, count=1)])
    vectors = np.eye(3, dtype=np.float32)
    parts = [tmp_path / "start.npy", tmp_path / "tail.npy"]
    np.save(parts[0], vectors[:2])
    np.save(parts[1], vectors[2:])
    dest = tmp_path / "index.faiss"
    assert write_flat_index(dest, manifest, parts, dim=3) == 3
    index = faiss.read_index(str(dest))
    scores, ids = index.search(vectors, 1)
    assert ids.ravel().tolist() == [1, 2, 3]
    assert scores.ravel().tolist() == [1, 1, 1]
    assert np.array_equal(index.reconstruct(2), vectors[1])
    with pytest.raises(ValueError):
        write_flat_index(tmp_path / "bad", manifest, parts[::-1], dim=3)
    np.save(parts[-1], np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        write_flat_index(tmp_path / "bad2", manifest, parts, dim=3)
