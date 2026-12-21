"""Метрики прямого поиска по исходному вопросу."""
import math

import pytest

from search_rl_env.overnight.direct import labels, score_at_10


def test_binary_metrics_normalize_trust_parents(tmp_path):
    path = tmp_path / "qrel_evidence.txt"
    path.write_text("a 0 42_0 1\na 0 42_1 1\na 0 43_0 0\na 0 44_0 2\n")
    positives = labels(path, "trust")["a"]
    assert positives == {"42", "44"}
    assert labels(path, "browse")["a"] == {"42_0", "42_1", "44_0"}
    scores = score_at_10(["9", "42"], positives)
    assert scores == dict(recall_10=0.5, precision_10=0.1, hit_10=1, rr_10=0.5,
                          ndcg_10=pytest.approx(1 / (math.log2(3) + 1)))
    assert score_at_10([], positives)["hit_10"] == 0
    with pytest.raises(ValueError):
        score_at_10(["42", "42"], positives)
    with pytest.raises(ValueError):
        score_at_10(["42"], set())
