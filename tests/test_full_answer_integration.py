"""走实际 ask/llm_client 接口的整篇回答集成测试（全部 mock _complete，不访问真实 API）。"""
import json
from types import SimpleNamespace

from config import Settings
from src import agentic, llm_client, prompts
from src.database import Database
from src import rag_pipeline


HIT = {
    "number": 1, "paper_id": "p", "filename": "synthetic.pdf", "page": 1,
    "chunk_id": "p:0", "score": .9,
    "excerpt": "输入由40个频率点构成，健康因子有8个。模型以这些特征估计健康状态。",
}


def _setup(tmp_path, monkeypatch):
    settings = Settings(data=tmp_path, api_key="mock",
                        base_url="https://mock.invalid", model="mock")
    db = Database(tmp_path)
    db.record_paper("p", "synthetic.pdf", 1, 1, settings.index_name)
    sid = db.new_session(["p"])
    library = SimpleNamespace(db=db)
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda *a, **k: [dict(HIT)])
    return settings, db, sid, library


def _full(answer, citations, diagram=None):
    obj = {"answer": answer, "citations": citations}
    if diagram is not None:
        obj["diagram"] = diagram
    return json.dumps(obj, ensure_ascii=False)


def _plan(intent="paper", queries=("输入特征",)):
    return json.dumps({"intent": intent, "queries": list(queries), "direct_answer": ""},
                      ensure_ascii=False)


def _critic(**overrides):
    value = {"ok": True, "coverage_ok": True, "faithful": True,
             "style_ok": True, "on_topic_ok": True, "no_repetition_ok": True,
             "coherent_ok": True, "transitions_ok": True,
             "problem_types": [], "missing": [], "queries": [], "issues": []}
    value.update(overrides)
    return json.dumps(value, ensure_ascii=False)


def _systems(calls):
    return [messages[0]["content"] for messages in calls]


def test_single_turn_online_returns_model_answer_verbatim_and_persists_it(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    answer = ("该文输入由40个频率点和8个健康因子构成。 [1]\n\n\n"
              "这些特征用于估计健康状态。 [1]\n")
    citations = [{"refs": [1], "spans": ["S1-1"]},
                 {"refs": [1], "spans": ["S1-2"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        assert prompts.FULL_ANSWER in system
        payload = json.loads(messages[-1]["content"])
        assert payload["evidence"][0]["sentences"]["S1-1"] == HIT["excerpt"].split("。")[0] + "。"
        return _full(answer, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "这篇论文的输入由什么构成？", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 1
    assert result["answer"] == answer  # 逐字符原样，包括连续空行和末尾换行
    assert result["citations"] == citations
    assert result["sources"] and result["sources"][0]["number"] == 1
    assert result["mode"].startswith("原文核实")
    stored = db.messages(sid)[-1]
    assert stored["content"] == answer
    assert stored["diagram"] == "" and stored["diagram_error"] == ""
    assert stored["sources"][0]["page"] == 1


def test_invalid_first_draft_is_rewritten_with_full_original_errors_and_evidence(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    long_draft = "该文输入由50个频率点构成，健康因子有8个。" + "这些特征用于估计健康状态。" * 700 + " [1]"
    rewritten = "该文输入由40个频率点和8个健康因子构成。 [1]"
    citations = [{"refs": [1], "spans": ["S1-1"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return _plan()
        if prompts.AGENT_CRITIC in system:
            return _critic()
        payload = json.loads(messages[-1]["content"])
        if len(calls) == 1:
            return _full(long_draft, citations)
        assert payload["previous_answer"] == long_draft  # 完整原稿，无截断/去空白
        assert payload["previous_errors"]
        assert "50" in json.dumps(payload["previous_errors"], ensure_ascii=False)
        assert payload["evidence"][0]["sentences"]
        return _full(rewritten, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "这篇论文的输入由什么构成？", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 2
    assert result["answer"] == rewritten
    assert result["citations"] == citations
    assert "50" not in result["answer"] and result["sources"]
    assert db.messages(sid)[-1]["content"] == rewritten
    assert prompts.FULL_ANSWER_REWRITE in calls[1][0]["content"]


def test_two_failed_drafts_return_independent_notice_without_draft_or_extra_calls(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    first = "该文输入由50个频率点构成，健康因子有8个。 [1]"
    second = "该文输入由60个频率点构成，健康因子有8个。 [1]"
    citations = [{"refs": [1], "spans": ["S1-1"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        if len(calls) == 1:
            return _full(first, citations)
        return _full(second, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "这篇论文的输入由什么构成？", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 2
    assert result["mode"] == "回答未完成" and result["sources"] == []
    assert first not in result["answer"] and second not in result["answer"]
    assert "未通过原文校验" in result["answer"] and "未展示" in result["answer"]
    assert "本地检索原文" not in result["answer"] and "The authors" not in result["answer"]
    assert db.messages(sid)[-1]["content"] == result["answer"]


def test_agentic_style_revision_receives_full_draft_and_keeps_call_budget(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    draft = "该文输入由40个频率点构成，健康因子有8个。" + "这些特征用于估计健康状态。" * 700 + " [1]"
    revised = "该文输入由40个频率点构成，健康因子有8个，用于估计健康状态。 [1]"
    citations = [{"refs": [1], "spans": ["S1-1", "S1-2"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return _plan()
        if prompts.AGENT_CRITIC in system:
            return _critic(ok=False, style_ok=False, coherent_ok=False,
                           problem_types=["repetition"],
                           issues=["重复且缺少整体组织，请整体重写。"])
        payload = json.loads(messages[-1]["content"])
        if payload.get("previous_answer"):
            assert payload["previous_answer"] == draft  # 自检修订也必须传完整原稿
            assert payload["previous_errors"]
            return _full(revised, citations)
        return _full(draft, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "这篇论文的输入由哪些特征构成？", ["p"], settings,
                              online=True, agentic=True)
    assert len(calls) == 4  # 规划 + 初稿 + 自检 + 一次修订；无额外请求
    assert result["model_calls"] == 4
    assert result["answer"] == revised and result["citations"] == citations
    assert any(step["stage"] == "revise" and step["status"] == "ok"
               for step in result["trace"])


def test_agentic_both_drafts_invalid_stops_after_rewrite_and_does_not_call_critic(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    calls = []
    bad = _full("该文输入由50个频率点构成。 [1]",
                [{"refs": [1], "spans": ["S1-1"]}])

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return _plan()
        if prompts.AGENT_CRITIC in system:
            raise AssertionError("整稿校验失败后不应再调用自检")
        return bad

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "这篇论文的输入由什么构成？", ["p"], settings,
                              online=True, agentic=True)
    assert len(calls) == 3  # 规划 + 初稿 + 一次整稿重写
    assert result["mode"].endswith("回答未完成") and result["sources"] == []
    assert "50" not in result["answer"] and "未通过原文校验" in result["answer"]
    assert result["model_calls"] == 3


def test_diagram_is_independent_attachment_and_invalid_diagram_does_not_change_answer(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    answer = "先采集数据，再提取特征。 [1]"
    citations = [{"refs": [1], "spans": ["S1-1"]}]
    diagram = {
        "direction": "TD",
        "nodes": [{"id": "n1", "label": "采集数据", "spans": ["S1-1"]},
                  {"id": "n2", "label": "提取特征", "spans": ["S1-2"]}],
        "edges": [{"from": "n1", "to": "n2", "label": "随后",
                   "spans": ["S1-1", "S1-2"]}],
    }
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        return _full(answer, citations, diagram)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "请把这个论文的流程画成流程图", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 1
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    assert result["diagram"].startswith("```mermaid")
    stored = db.messages(sid)[-1]
    assert stored["content"] == answer and stored["diagram"] == result["diagram"]

    # 合法正文 + 非法图：fig 独立失败，不改正文；一次专门补图后仍失败则给独立 diagram_error。
    bad_diagram = {"direction": "TD", "nodes": [6], "edges": [9]}
    calls.clear()

    class Db2(Database):
        pass

    db2 = Database(tmp_path / "second")
    db2.record_paper("p", "synthetic.pdf", 1, 1, settings.index_name)
    sid2 = db2.new_session(["p"])
    library2 = SimpleNamespace(db=db2)

    def fake_complete_2(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.FULL_ANSWER_DIAGRAM_RETRY in system:
            return json.dumps({"diagram": None, "diagram_note": "证据不足以成图。"},
                              ensure_ascii=False)
        return _full(answer, citations, bad_diagram)

    monkeypatch.setattr(llm_client, "_complete", fake_complete_2)
    failed = rag_pipeline.ask(library2, sid2, "请把这个论文的流程画成流程图", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 2
    assert failed["answer"] == answer and failed["diagram"] == ""
    assert failed["diagram_error"]
    stored2 = db2.messages(sid2)[-1]
    assert stored2["content"] == answer and stored2["diagram_error"]


def test_mixed_analysis_boundaries_are_model_written_and_answer_is_untouched(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    answer = ("【论文依据】\n该文输入由40个频率点和8个健康因子构成。 [1]\n\n"
              "【模型分析与建议】\n只用简单模型时，可以在相同输入上做消融对照，"
              "但这不是论文已经完成的实验。")
    citations = [{"refs": [1], "spans": ["S1-1"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        assert prompts.FULL_ANSWER in system and prompts.FULL_ANSWER_MIXED in system
        return _full(answer, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "作者为什么选择这个模型？只用简单模型行不行？",
                              ["p"], settings, online=True)
    assert len(calls) == 1
    assert result["answer"] == answer
    assert result["mode"].startswith("综合分析")
    assert result["citations"] == citations and result["sources"]
    assert db.messages(sid)[-1]["content"] == answer


def test_compare_missing_paper_notice_is_separate_and_answer_is_unchanged(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    db.record_paper("q", "other.pdf", 1, 1, settings.index_name)
    sid = db.new_session(["p", "q"])
    answer = "该文输入由40个频率点和8个健康因子构成。 [1]"
    citations = [{"refs": [1], "spans": ["S1-1"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        return _full(answer, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "比较这两篇论文的输入特征。", ["p", "q"], settings,
                              online=True, compare=True, strict=True)
    assert len(calls) == 1
    assert result["answer"] == answer
    assert result["notice"] == "以下论文没有可引用的结论：other.pdf"
    assert [source["paper_id"] for source in result["sources"]] == ["p"]
    stored = db.messages(sid)[-1]
    assert stored["content"] == answer and stored["notice"] == result["notice"]


def test_bullet_answer_is_not_rewritten_into_prose(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    answer = ("- 输入由40个频率点和8个健康因子构成。[1]\n"
              "- 这些特征用于估计健康状态。[1]")
    citations = [{"refs": [1], "spans": ["S1-1"]},
                 {"refs": [1], "spans": ["S1-2"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        assert "用户指定格式" in system
        return _full(answer, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "请分点说明这篇论文的输入特征。", ["p"], settings,
                              online=True, strict=True)
    assert len(calls) == 1
    assert result["answer"] == answer and result["citations"] == citations
    assert db.messages(sid)[-1]["content"] == answer


def test_mixed_no_evidence_keeps_independent_analysis_without_fake_citations(tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda *a, **k: [])
    answer = ("没有检索到可核实的原文，不能判断作者为什么选择这个模型。\n\n"
              "仅从方法上说，简单模型可以作为对照基线；这只是分析，不是论文结论。")
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        assert prompts.FULL_ANSWER_MIXED in system
        payload = json.loads(messages[-1]["content"])
        assert payload["evidence"] == []
        return _full(answer, [])

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "作者为什么选择这个模型？只用简单模型行不行？",
                              ["p"], settings, online=True)
    assert len(calls) == 1
    assert result["answer"] == answer
    assert result["citations"] == [] and result["sources"] == []
    assert "无论文依据" in result["mode"]
    assert db.messages(sid)[-1]["content"] == answer


def test_agentic_generic_feature_multiparagraph_draft_is_revised_even_when_critic_passes(
        tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    draft = "该文输入由40个频率点和8个健康因子构成。[1]\n\n这些特征用于估计健康状态。[1]"
    draft_citations = [{"refs": [1], "spans": ["S1-1"]},
                       {"refs": [1], "spans": ["S1-2"]}]
    revised = "该文输入由40个频率点和8个健康因子构成，这些特征用于估计健康状态。[1]"
    citations = [{"refs": [1], "spans": ["S1-1", "S1-2"]}]
    calls = []
    generations = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return _plan(queries=["输入特征"])
        if prompts.AGENT_CRITIC in system:
            return _critic()  # 模型自检全部通过，仍需由确定性格式检查触发修订
        payload = json.loads(messages[-1]["content"])
        generations.append((system, payload))
        if payload.get("previous_answer"):
            return _full(revised, citations)
        return _full(draft, draft_citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "论文的特征是哪些", ["p"], settings,
                              online=True, agentic=True)
    assert len(calls) == 4 and result["model_calls"] == 4  # 规划+初稿+自检+已有一次修订
    assert result["answer"] == revised and result["citations"] == citations
    assert any(step["stage"] == "revise" and step["status"] == "ok"
               for step in result["trace"])
    assert "表达组织需重写" in json.dumps(result["trace"], ensure_ascii=False)

    revision_system, revision_payload = next(
        (system, payload) for system, payload in generations if payload.get("previous_answer"))
    assert prompts.FULL_ANSWER_REWRITE in revision_system
    assert revision_payload["previous_answer"] == draft  # 原稿完整交给模型，不由程序拼接改写
    errors = json.dumps(revision_payload["previous_errors"], ensure_ascii=False)
    assert "多个正文段落" in errors and "一个连续" in errors
    assert "组成、用途和模块配合" in errors
    assert revision_payload["evidence"]


def test_agentic_generic_feature_one_paragraph_passes_without_extra_revision(
        tmp_path, monkeypatch):
    settings, db, sid, library = _setup(tmp_path, monkeypatch)
    draft = "该文输入由40个频率点和8个健康因子构成，这些特征用于估计健康状态。[1]"
    citations = [{"refs": [1], "spans": ["S1-1", "S1-2"]}]
    calls = []

    def fake_complete(cfg, messages, *, structured=False):
        calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return _plan(queries=["输入特征"])
        if prompts.AGENT_CRITIC in system:
            return _critic()
        return _full(draft, citations)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    result = rag_pipeline.ask(library, sid, "论文的特征是哪些", ["p"], settings,
                              online=True, agentic=True)
    assert len(calls) == 3 and result["model_calls"] == 3
    assert result["answer"] == draft and result["citations"] == citations
    assert not any(step["stage"] == "revise" for step in result["trace"])


def test_generic_feature_format_check_only_applies_to_bare_default_question():
    two_paragraphs = "输入由40个频率点构成。[1]\n\n健康因子有8个。[1]"
    assert agentic._generic_feature_format_issue("论文的特征是哪些", two_paragraphs)
    assert not agentic._generic_feature_format_issue(
        "论文的特征是哪些", "输入由40个频率点构成，健康因子有8个。[1]")
    assert not agentic._generic_feature_format_issue(
        "论文的特征是哪些", two_paragraphs, compare=True)
    assert not agentic._generic_feature_format_issue(
        "论文的特征是哪些", two_paragraphs, mixed=True)
    assert not agentic._generic_feature_format_issue(
        "请分点说明论文的输入特征", two_paragraphs)
    assert not agentic._generic_feature_format_issue(
        "这篇论文使用了什么方法？", two_paragraphs)
