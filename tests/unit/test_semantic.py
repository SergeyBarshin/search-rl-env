"""Проверка изоляции оценщика и контрольных точек без API."""
import json
from types import SimpleNamespace
import pytest

from search_rl_env.overnight import semantic as sem
from scripts.compare_three import paired, summarize


def test_verdict():
    assert sem.verdict("reasoning: example\n**correct:** YES\nconfidence: 100") == 1
    assert sem.verdict("**correct**: no") == 0
    assert sem.verdict("incorrect: yes") is None
    assert sem.verdict("correct: no\ncorrect: yes") is None
    assert sem.verdict(None) is None


async def test_isolated_judging(tmp_path, monkeypatch):
    monkeypatch.setattr(sem, "PRIVATE", tmp_path/"private")
    monkeypatch.setattr(sem, "ROOT", tmp_path)
    sem.PRIVATE.mkdir()
    monkeypatch.setattr(sem, "labels", lambda _: {"1":dict(query="QUESTION",answer="SECRET")})
    monkeypatch.setattr(sem, "rubric", lambda _: "{question} {response} {correct_answer}")
    monkeypatch.setattr(sem.run, "load_dotenv", lambda *a: None)
    monkeypatch.setattr(sem.run, "load_api_key", lambda: "mock")
    monkeypatch.setenv("MODEL_API_URL","https://api.eliza.yandex.net/test")
    src = tmp_path / "source.jsonl"
    row = dict(task_id="1", benchmark="browse", answer="user text", status="completed", model="agent",
               budget="medium", split="evaluation", repeat=0, protocol="version", mode="A", trace="path",quality=0.)
    sem.judge.write(src,[row,dict(row,mode="B"),dict(row,mode="C",status="error"),dict(row,split="calibration")])
    original = src.read_bytes()
    rows, requests = sem.plan(src)
    assert len(rows)==3 and len(requests)==1
    count = []

    async def complete(self,messages,**kwargs):
        count.append(messages)
        assert messages==[dict(role="user",content="QUESTION user text SECRET")]
        return SimpleNamespace(message=dict(content="correct: yes"), model=sem.MODEL, finish_reason="stop",
                               usage=SimpleNamespace(cost=.001,model_dump=lambda **kw:dict(cost=.001)))

    monkeypatch.setattr(sem.run.ChatCompletionsClient,"complete",complete)
    for _ in range(2):
        await sem.execute(requests)
        sem.summarize(rows,tmp_path/"arm",src,requests)
    assert len(count)==1 and src.read_bytes()==original
    assert "SECRET" not in (tmp_path/"arm/rows.jsonl").read_text()
    assert [r["quality"] for r in rows]==[1.,1.,0.]
    assert sem.accounting()["observed_usd"]==.001
    checkpoint = next(sem.PRIVATE.glob("*.json"))
    saved = json.loads(checkpoint.read_text())
    saved["quality"]=0
    sem.run.write(checkpoint,saved)
    with pytest.raises(ValueError):
        sem.summarize(rows,tmp_path/"arm",src,requests)


def test_paired_coverage():
    left = {1:dict(a=0),2:dict(a=None),3:dict(a=0)}
    right = {1:dict(a=1),2:dict(a=0)}
    assert paired(left,right,"a")==dict(n=1,delta=1,low=1,high=1)
    summary = summarize([dict(status="completed",usage=[dict(cost=.01),{}],semantic=None,latency_s=.1)])
    assert summary["unknown_calls"]==1 and summary["observed_usd"]==.01
    assert summary["semantic"] is None
