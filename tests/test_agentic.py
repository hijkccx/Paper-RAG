"""合成模型验证 Agentic 编排、预算、自检、补检修订与全文隐私。"""
import json
from types import SimpleNamespace

import pytest

from src import prompts
from src.agentic import CallBudget, _merge_retrieval_hits, run_agentic


def _hit(chunk_id="p:0", paper_id="p", page=1, score=.9, excerpt="证据句。"):
    return dict(number=1, paper_id=paper_id, filename="synthetic.pdf", page=page,
                chunk_id=chunk_id, excerpt=excerpt, score=score)


CFG = SimpleNamespace(top_k=3, model="mock")


def _plan(intent="paper", queries=("改写查询",), direct_answer=""):
    return {"intent": intent, "queries": list(queries), "direct_answer": direct_answer}


def _critic(**overrides):
    value = {"ok": True, "coverage_ok": True, "faithful": True,
             "missing": [], "queries": [], "issues": []}
    value.update(overrides)
    return value


def _trace_text(result):
    return json.dumps(result.get("trace", []), ensure_ascii=False)


def test_agentic_plan_retrieve_draft_critique_and_trace_are_bounded():
    model_calls, retrieve_queries, generate_calls = [], [], []
    responses = iter([
        json.dumps(_plan(), ensure_ascii=False),
        json.dumps(_critic(), ensure_ascii=False),
    ])

    def call_model(messages, *, structured=False):
        model_calls.append((messages, structured))
        return next(responses)

    def retrieve_fn(query):
        retrieve_queries.append(query)
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generate_calls.append((hits, mixed, feedback, max_calls))
        return {"mode": "原文核实 · mock", "answer": "答案 [1]", "sources": hits[:1]}

    result = run_agentic(
        "这篇论文使用了什么方法？", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model)
    assert result["model_calls"] == 3 and len(model_calls) == 2
    assert len(generate_calls) == 1 and generate_calls[0][1] is False
    assert retrieve_queries == ["改写查询", "这篇论文使用了什么方法？"]
    stages = [step["stage"] for step in result["trace"]]
    assert {"scope", "plan", "evidence", "draft", "review", "budget"} <= set(stages)
    assert "通过引用校验" not in _trace_text(result)
    assert result["mode"].startswith("智能研读 · 原文核实")
    assert "5" in result["trace"][-1]["summary"]


def test_critique_gap_triggers_supplement_and_one_revision_within_five_calls():
    model_calls, retrieve_queries, generate_calls = [], [], []
    responses = iter([
        json.dumps(_plan(), ensure_ascii=False),
        json.dumps(_critic(ok=False, coverage_ok=False, faithful=True,
                           missing=["缺少方法步骤"], issues=["SECRET_ISSUE_TEXT"],
                           queries=["补充查询"]), ensure_ascii=False),
    ])

    def call_model(messages, *, structured=False):
        model_calls.append((messages, structured))
        return next(responses)

    def retrieve_fn(query):
        retrieve_queries.append(query)
        if query == "补充查询":
            return [_hit("p:1", page=2, excerpt="补充证据。")]
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generate_calls.append((hits, feedback, max_calls))
        if len(generate_calls) == 1 and budget.remaining > 0 and max_calls >= 2:
            budget.take()
            return {"mode": "原文核实 · mock", "answer": "初稿 [1]", "sources": hits[:1]}
        return {"mode": "原文核实 · mock", "answer": "修订 [2]", "sources": [hits[-1]]}

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model)
    assert result["model_calls"] == 5 and len(model_calls) == 2 and len(generate_calls) == 2
    assert "补充查询" in retrieve_queries
    assert "缺少方法步骤" in generate_calls[1][1]
    assert "修订" in result["answer"]
    assert result["sources"][0]["number"] == 2 and result["sources"][0]["chunk_id"] == "p:1"
    assert "SECRET_ISSUE_TEXT" not in _trace_text(result)
    trace = _trace_text(result)
    assert "补充检索" in trace and "修订" in trace


def test_strict_forces_paper_even_when_planner_says_mixed_and_guards_explicit_paper_chat():
    generated = []
    model_calls = iter([json.dumps(_plan("mixed"), ensure_ascii=False),
                        json.dumps(_critic(), ensure_ascii=False)])

    def call_model(messages, *, structured=False):
        return next(model_calls)

    def retrieve_fn(query):
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generated.append(mixed)
        return {"mode": "原文核实 · mock", "answer": "答案 [1]", "sources": hits[:1]}

    result = run_agentic(
        "这篇论文有哪些局限？", [], CFG, ids=["p"], strict=True,
        retrieve_fn=retrieve_fn, generate_fn=generate_fn, call_model=call_model)
    assert generated == [False] and result["sources"]

    generated.clear()
    model_calls = iter([json.dumps(_plan("chat", queries=[], direct_answer="绕开原文"), ensure_ascii=False),
                        json.dumps(_critic(), ensure_ascii=False)])

    def call_model_guard(messages, *, structured=False):
        return next(model_calls)

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model_guard)
    assert generated == [False] and "绕开原文" not in result["answer"]
    assert result["sources"]


@pytest.mark.parametrize("flags", [
    {"ok": True, "coverage_ok": "false", "faithful": True},
    {"ok": "false", "coverage_ok": True, "faithful": True},
    {"ok": True, "coverage_ok": True, "faithful": "false"},
])
def test_critic_boolean_strings_are_not_treated_as_true(flags):
    critic = _critic(**flags)
    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(critic, ensure_ascii=False)])
    generated = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generated.append(feedback)
        return {"mode": "原文核实 · mock", "answer": "修订 [1]", "sources": hits[:1]}

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"],
        retrieve_fn=lambda query: [_hit()], generate_fn=generate_fn, call_model=call_model)
    assert len(generated) == 2 and result["model_calls"] == 4
    assert generated[1] and any(step["stage"] == "review" and step["status"] == "warn"
                                for step in result["trace"])


def test_revision_failure_or_lost_diagram_keeps_original_trusted_draft():
    for failure in ("raise", "no_diagram", "empty_sources"):
        responses = iter([
            json.dumps(_plan(), ensure_ascii=False),
            json.dumps(_critic(ok=False, coverage_ok=False, queries=["补充"]),
                       ensure_ascii=False),
        ])

        def call_model(messages, *, structured=False, _responses=responses):
            return next(_responses)

        generated = []

        def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
            budget.take()
            generated.append(feedback)
            if not feedback:
                return {"mode": "原文核实 · mock",
                        "answer": '初稿 [1]\n```mermaid\nflowchart TD\n  N1["A [1]"] --> N2["B [1]"]\n```',
                        "sources": hits[:1]}
            if failure == "raise":
                raise RuntimeError("修订失败")
            if failure == "no_diagram":
                return {"mode": "原文核实 · mock", "answer": "修订 [1]", "sources": hits[:1]}
            return {"mode": "原文核实 · mock", "answer": "修订", "sources": []}

        result = run_agentic(
            "画这个论文的流程图", [], CFG, ids=["p"],
            retrieve_fn=lambda query: [_hit()], generate_fn=generate_fn, call_model=call_model)
        assert "```mermaid" in result["answer"] and "初稿" in result["answer"]
        assert any(step["stage"] == "revise" and step["status"] == "warn"
                   for step in result["trace"])


def test_fulltext_is_never_read_without_explicit_permission_and_complete_bundle_skips_retrieval():
    fulltext_called, retrieve_called = [], []

    def fulltext_fn():
        fulltext_called.append(True)
        return {"complete": True, "sources": [_hit("p:page1", excerpt="完整页面文本。")],
                "used_chars": 7, "available_chars": 7}

    def no_fulltext():
        raise AssertionError("未允许全文时不应读取全文")

    def retrieve_fn(query):
        retrieve_called.append(query)
        return [_hit(excerpt="完整页面文本。")]

    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(_critic(), ensure_ascii=False)])

    def call_model(messages, *, structured=False):
        return next(responses)

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        assert hits[0]["excerpt"] == "完整页面文本。"
        return {"mode": "原文核实 · mock", "answer": "回答 [1]", "sources": hits[:1]}

    first = run_agentic("这篇论文的方法是什么？", [], CFG, ids=["p"], allow_fulltext=False,
                        fulltext_fn=no_fulltext, retrieve_fn=retrieve_fn,
                        generate_fn=generate_fn, call_model=call_model)
    assert retrieve_called and not fulltext_called
    assert first["sources"][0]["chunk_id"] == "p:0"

    retrieve_called.clear()
    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(_critic(), ensure_ascii=False)])
    result = run_agentic("这篇论文的方法是什么？", [], CFG, ids=["p"], allow_fulltext=True,
                         fulltext_fn=fulltext_fn, retrieve_fn=retrieve_fn,
                         generate_fn=generate_fn, call_model=call_model)
    assert fulltext_called and not retrieve_called
    assert "完整读取" in _trace_text(result)


def test_over_budget_fulltext_uses_distributed_retrieval_then_partial_pages_fallback():
    partial_pages = [_hit("p:page2", page=2, excerpt="分散页面。")]
    bundle = {"complete": False, "sources": partial_pages, "used_chars": 5, "available_chars": 50}
    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(_critic(), ensure_ascii=False)])

    def call_model(messages, *, structured=False):
        return next(responses)

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        return {"mode": "原文核实 · mock", "answer": "回答 [1]", "sources": hits[:1]}

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"], allow_fulltext=True,
        fulltext_fn=lambda: bundle, retrieve_fn=lambda query: [],
        generate_fn=generate_fn, call_model=call_model)
    assert result["sources"][0]["chunk_id"] == "p:page2"
    assert "按页分散" in _trace_text(result)


def test_rank_fusion_preserves_rerank_order_and_compare_keeps_each_paper_fair():
    group1 = [_hit("a1", "a", score=.1), _hit("b1", "b", score=.9)]
    group2 = [_hit("b2", "b", score=.2), _hit("a2", "a", score=.8)]
    merged = _merge_retrieval_hits([group1, group2], limit=1, max_chars=10000)
    assert merged[0]["chunk_id"] == "a1"  # rank order, not raw cosine order
    compared = _merge_retrieval_hits([group1, group2], limit=1, max_chars=10000, compare=True)
    assert {hit["chunk_id"] for hit in compared} == {"a1", "b2"}


def test_revision_feedback_lives_in_user_json_not_system_prompt():
    msgs = prompts.messages("问题", [], [_hit()], False, mixed=True, feedback="SENTINEL_FEEDBACK")
    assert "SENTINEL_FEEDBACK" not in msgs[0]["content"]
    payload = json.loads(msgs[1]["content"])
    assert payload["revision_feedback"] == "SENTINEL_FEEDBACK"


@pytest.mark.parametrize("failure", ["budget", "exception", "empty_sources", "lost_diagram"])
def test_faithful_false_never_falls_back_to_untrusted_draft_on_revision_failure(failure):
    responses = iter([
        json.dumps(_plan(), ensure_ascii=False),
        json.dumps(_critic(ok=False, coverage_ok=True, faithful=False, missing=["忠实性"]),
                   ensure_ascii=False),
    ])

    def call_model(messages, *, structured=False):
        return next(responses)

    generated = []

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generated.append(feedback)
        if not feedback:
            answer = '初稿 [1]\n```mermaid\nflowchart TD\n  N1["A [1]"] --> N2["B [1]"]\n```'
            return {"mode": "原文核实 · mock", "answer": answer, "sources": hits[:1]}
        if failure == "exception":
            raise RuntimeError("修订失败")
        if failure == "empty_sources":
            return {"mode": "原文核实 · mock", "answer": "修订", "sources": []}
        if failure == "lost_diagram":
            return {"mode": "原文核实 · mock", "answer": "修订 [1]", "sources": hits[:1]}
        return {"mode": "原文核实 · mock", "answer": "修订 [1]", "sources": hits[:1]}

    budget = CallBudget(3) if failure == "budget" else CallBudget(5)
    result = run_agentic(
        "画这个论文的流程图", [], CFG, ids=["p"], budget=budget,
        retrieve_fn=lambda query: [_hit()], generate_fn=generate_fn, call_model=call_model)
    assert result["mode"].endswith("自检未通过")
    assert result["sources"] == []
    assert "自检发现" in result["answer"] and "```mermaid" not in result["answer"]
    assert any(step["stage"] == "revise" and step["status"] == "warn"
               for step in result["trace"])


def test_faithful_true_coverage_gap_keeps_draft_when_revision_fails():
    responses = iter([
        json.dumps(_plan(), ensure_ascii=False),
        json.dumps(_critic(ok=False, coverage_ok=False, faithful=True, missing=["覆盖不全"]),
                   ensure_ascii=False),
    ])

    def call_model(messages, *, structured=False):
        return next(responses)

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        if not feedback:
            return {"mode": "原文核实 · mock", "answer": "可信初稿 [1]", "sources": hits[:1]}
        raise RuntimeError("修订失败")

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"],
        retrieve_fn=lambda query: [_hit()], generate_fn=generate_fn, call_model=call_model)
    assert result["answer"] == "可信初稿 [1]" and result["sources"]
    assert any(step["stage"] == "revise" and step["status"] == "warn"
               for step in result["trace"])


def test_empty_draft_with_evidence_gets_one_critic_supplement_and_revision_chance():
    responses = iter([
        json.dumps(_plan(), ensure_ascii=False),
        json.dumps(_critic(ok=False, coverage_ok=False, faithful=True,
                           missing=["初稿为空"], queries=["换词补充查询"]), ensure_ascii=False),
    ])
    retrieve_queries = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def retrieve_fn(query):
        retrieve_queries.append(query)
        if query == "换词补充查询":
            return [_hit("p:new", page=2, excerpt="换词后找到的证据。")]
        return [_hit()]

    calls = []

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        calls.append((feedback, [hit["chunk_id"] for hit in hits]))
        if not feedback:
            return {"mode": "证据不足", "answer": "本轮没有可核实的结论。", "sources": []}
        return {"mode": "原文核实 · mock", "answer": "修订后回答 [2]", "sources": [hits[-1]]}

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model)
    assert len(calls) == 2 and "换词补充查询" in retrieve_queries
    assert result["answer"] == "修订后回答 [2]" and result["sources"]
    assert result["model_calls"] <= 5
    assert any(step["stage"] == "review" for step in result["trace"])


def test_over_budget_fulltext_adds_distinct_representative_pages_after_relevant_hits_within_budget():
    pages = [
        _hit(f"fulltext:p:{page}", page=page, excerpt=f"全文页{page}" + "甲" * 30)
        for page in (1, 2, 3, 4)
    ]
    bundle = {"complete": False, "sources": pages, "used_chars": 132, "available_chars": 300}
    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(_critic(), ensure_ascii=False)])
    seen = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def retrieve_fn(query):
        return [
            _hit("p:hit1", page=1, excerpt="相关方法段" + "乙" * 90),
            _hit("p:hit3", page=3, excerpt="相关方法段" + "丙" * 90),
        ]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        seen.extend(hits)
        return {"mode": "原文核实 · mock", "answer": "回答 [1]", "sources": hits[:1]}

    result = run_agentic(
        "这篇论文的方法是什么？", [], CFG, ids=["p"], allow_fulltext=True,
        fulltext_fn=lambda: bundle, retrieve_fn=retrieve_fn, generate_fn=generate_fn,
        call_model=call_model, max_evidence_chars=300)
    chunks = {hit["chunk_id"] for hit in seen}
    assert {"p:hit1", "p:hit3", "fulltext:p:2", "fulltext:p:4"} <= chunks
    assert "fulltext:p:1" not in chunks and "fulltext:p:3" not in chunks
    assert sum(len(hit["excerpt"]) for hit in seen) <= 300
    assert "补入 2 页不同页代表" in _trace_text(result)


def test_style_critic_problems_trigger_existing_single_revision_without_extra_calls():
    critic = _critic(
        style_ok=False, on_topic_ok=False, no_repetition_ok=False,
        coherent_ok=False, transitions_ok=False,
        problem_types=["off_topic", "repetition", "fragmented", "missing_transition"],
        issues=["先回答核心问题，再按组成与用途组织，避免逐句摘录拼接。"])
    responses = iter([json.dumps(_plan(), ensure_ascii=False),
                      json.dumps(critic, ensure_ascii=False)])
    generated = []
    retrieve_queries = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def retrieve_fn(query):
        retrieve_queries.append(query)
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        generated.append(feedback)
        if not feedback:
            return {"mode": "原文核实 · mock", "answer": "初稿 [1]", "sources": hits[:1]}
        return {"mode": "原文核实 · mock",
                "answer": "整体修订稿：这些特征共同用于估计健康状态。 [1]", "sources": hits[:1]}

    result = run_agentic(
        "论文的特征是哪些？", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model)
    assert len(generated) == 2 and len(retrieve_queries) >= 2
    assert "整体修订稿" in result["answer"] and result["model_calls"] == 4
    assert generated[1] and "表达组织问题" in generated[1]
    assert "表达组织需重写" in _trace_text(result)
    assert "off_topic" not in _trace_text(result)  # trace 只显示计数，不倾倒原始模型 issues。


def test_generic_feature_question_replaces_off_topic_plan_with_composition_and_target_queries():
    responses = iter([
        json.dumps(_plan("paper", queries=("论文特点", "核心特征")), ensure_ascii=False),
        json.dumps(_critic(), ensure_ascii=False),
    ])
    seen_queries = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def retrieve_fn(query):
        seen_queries.append(query)
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        return {"mode": "原文核实 · mock", "answer": "回答 [1]", "sources": hits[:1]}

    result = run_agentic(
        "论文的特征是哪些", [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
        generate_fn=generate_fn, call_model=call_model)
    assert len(seen_queries) == 3 and result["model_calls"] == 3
    assert "输入特征和各网络的目标值、学习目标、输出及用途" in seen_queries[0]
    assert "各网络分别以什么特征作为输入，以什么作为目标值训练？" in seen_queries[1]
    assert seen_queries[2] == "论文的特征是哪些"
    assert all("核心特征" not in query and "论文特点" not in query
               for query in seen_queries)


def test_specific_feature_question_keeps_its_limits_and_planner_queries():
    responses = iter([
        json.dumps(_plan("paper", queries=("电压输入特征", "温度输入特征")), ensure_ascii=False),
        json.dumps(_critic(), ensure_ascii=False),
    ])
    seen_queries = []

    def call_model(messages, *, structured=False):
        return next(responses)

    def retrieve_fn(query):
        seen_queries.append(query)
        return [_hit()]

    def generate_fn(question, history, hits, mixed, *, feedback="", max_calls=1, budget=None):
        budget.take()
        return {"mode": "原文核实 · mock", "answer": "回答 [1]", "sources": hits[:1]}

    question = "论文的特征是哪些，重点关注电压和温度"
    run_agentic(question, [], CFG, ids=["p"], retrieve_fn=retrieve_fn,
                generate_fn=generate_fn, call_model=call_model)
    assert "电压输入特征" in seen_queries and "温度输入特征" in seen_queries
    assert question in seen_queries
    assert not any("输入特征和各网络的目标值" in query for query in seen_queries)
