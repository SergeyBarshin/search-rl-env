from search_rl_env.agent.repetition import RepetitionGuard


def test_repeated_search_ignores_only_remaining_and_json_key_order():
    guard = RepetitionGuard()
    def action(remaining, args):
        return [("search_corpus", args, '{"result":[],"truncated":false,"remaining":%d}' % remaining)]
    assert guard.observe(action(10, '{"query":"tea","top_k":5}')) is None
    assert guard.observe(action(9, '{"top_k":5, "query":"tea"}')) == "warn"
    assert guard.observe(action(8, '{"query":"tea","top_k":5}')) == "finish"


def test_repeated_pair_and_new_evidence():
    guard = RepetitionGuard()
    a = [("open_document", '{"offset":0}', '"x"')]
    b = [("open_document", '{"offset":1}', '"x"')]
    assert [guard.observe(batch) for batch in (a, b, a, b, a, b)] == [None, None, None, "warn", None, "finish"]
    assert guard.observe([("open_document", '{"offset":0}', '"y"')]) is None
    assert guard.observe([]) is None
    assert guard.observe(a * 3) is None
    assert guard.observe(a) is None
