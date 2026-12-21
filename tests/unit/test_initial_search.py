"""Полный цикл SDK со стартовой выдачей, без API."""
import json
import pytest

from search_rl_env.contracts.types import ModelResponse, Usage
from search_rl_env.overnight import audit, replay, run
from search_rl_env.search.agent_search import build_agent_snapshot


@pytest.mark.parametrize('mode', ['A','B','C'])
@pytest.mark.parametrize('read', [False,True])
async def test_initial_question_is_paid_visible_and_readable(tmp_path, monkeypatch, mode, read):
    path = tmp_path / 'mini.sqlite'
    build_agent_snapshot([dict(doc_id='d',title='Polar',text='polar bear')],path,
                         corpus_id='toy',corpus_revision='1')
    monkeypatch.setattr(run,'estimate',lambda parts:sum(map(len,parts)))
    cfg = dict(run.load(replay.CONF),initial_search=True)
    spec = run.protocol('browse',cfg,run.Backend(path),cfg['budgets']['medium'])
    row = dict(task_id='1',benchmark='browse',mode=mode,protocol=run.digest(spec))
    question = 'Where is the polar bear?'
    received = []

    class Local:
        async def complete(self,messages,*,tools,**kwargs):
            received.append(messages)
            message = dict(role='assistant',content='Arctic')
            if read and len(received)==1:
                name = 'python' if mode=='C' else 'open_document'
                args = dict(code="open_document('d', 0)") if mode=='C' else dict(document_id='d',offset=0)
                message = dict(role='assistant',content=None,tool_calls=[dict(id='c',type='function',
                    function=dict(name=name,arguments=json.dumps(args)))])
            return ModelResponse(message=message,model=cfg['model'],
                usage=Usage(prompt_tokens=21,completion_tokens=8,total_tokens=29,cost=.001),
                finish_reason='tool_calls' if 'tool_calls' in message else 'stop')

    async with run.RolloutRunner() as runner:
        result = await run.one(runner,run.Meter(Local(),cfg),run.Backend(path),spec,row,question)
    assert len(received)==1+read
    assert len(received[0])==3 and received[0][2]['role']=='user'
    initial = json.loads(received[0][2]['content'])['initial_search']
    assert initial['result'][0]['document_id']=='d'
    assert initial['remaining']['operations']==7
    assert initial['remaining']['candidates']==175
    assert initial['remaining']['output_chars']==30000-result['trace']['events'][1]['payload_chars']
    assert result['trace']['events'][0]['arguments']=={'query':question}
    assert row['operations']==1+read and row['reads']==int(read)
    assert row['python_calls']==int(mode=='C' and read)
    assert row['agent_tool_calls']==int(read) and row['tool_errors']==0
    assert row['shown_ids']==['d'] and row['answer']=='Arctic'
    assert not audit.validate(result,spec)
    result['trace']['events'][0]['arguments']['query']='changed'
    assert 'initial_operation' in audit.validate(result,spec)
