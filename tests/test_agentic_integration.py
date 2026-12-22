"""合成数据验证数据库迁移、ask 兼容入口、Agentic 实际接线与 SDK 重试关闭。"""
import inspect
import json
import sqlite3
from types import SimpleNamespace

from config import Settings
from src import llm_client, prompts
from src.database import Database


def _hit():
    return {"number": 1, "paper_id": "p1", "filename": "synthetic.pdf", "page": 1,
            "chunk_id": "p1:0", "excerpt": "该方法使用合成模块。", "score": .91}


def test_old_database_migrates_and_persists_only_safe_trace_fields(tmp_path):
    path = tmp_path / "paper_rag.db"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
                updated TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                mode TEXT NOT NULL, scope TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO sessions(id,title) VALUES(1,'旧对话');
            INSERT INTO messages(session_id,role,content,mode,scope,created)
                VALUES(1,'user','旧问题','本地摘录','[]','2024-01-01 00:00:00');
            INSERT INTO messages(session_id,role,content,mode,scope,created)
                VALUES(1,'assistant','旧回答','本地摘录','[]','2024-01-01 00:00:01');
        """)
    database = Database(tmp_path)
    old_messages = database.messages(1)
    assert [m["trace"] for m in old_messages] == [[], []]
    assert old_messages[1]["content"] == "旧回答" and old_messages[1]["sources"] == []
    response = {
        "mode": "智能研读 · 原文核实 · mock",
        "answer": "新回答 [1]",
        "sources": [dict(_hit(), filename="synthetic.pdf", score=.91)],
        "trace": [
            {"stage": "scope", "label": "范围", "status": "ok", "summary": "1 篇论文",
             "raw_debug": "SECRET_RAW_DATA"},
            {"label": "检索", "summary": "长" * 500, "status": "ok"},
            "not-a-step",
        ],
    }
    database.save_turn(1, ["p1"], "新问题", response)
    messages = database.messages(1)
    assert len(messages) == 4
    assert messages[1]["content"] == "旧回答"
    last = messages[-1]
    assert last["trace"][0] == {"stage": "scope", "label": "范围", "status": "ok",
                                "summary": "1 篇论文"}
    assert "raw_debug" not in last["trace"][0]
    assert len(last["trace"]) == 2 and len(last["trace"][1]["summary"]) == 240
    assert last["sources"][0]["chunk_id"] == "p1:0"
    assert database.history(1, ["p1"], 3)[-1]["content"] == "新回答 [1]"


def test_ask_defaults_old_mode_and_offline_agentic_never_runs_agentic(monkeypatch):
    import src.rag_pipeline as pipeline

    parameters = inspect.signature(pipeline.ask).parameters
    assert parameters["agentic"].default is False
    assert parameters["allow_fulltext"].default is False
    events = []

    class Db:
        def history(self, sid, ids, turns):
            return []

        def save_turn(self, sid, ids, question, response):
            events.append(("save", question, response))

        def papers(self):
            return []

    library = SimpleNamespace(db=Db())
    cfg = SimpleNamespace(history_turns=3, top_k=5, min_score=.8)

    def fake_old(*args, **kwargs):
        events.append(("old", None))
        return {"mode": "原文核实 · mock", "answer": "旧模式", "sources": []}

    def fake_agentic(*args, **kwargs):
        events.append(("agentic", kwargs["allow_fulltext"]))
        return {"mode": "智能研读 · 原文核实 · mock", "answer": "智能", "sources": [],
                "trace": [{"stage": "scope", "label": "范围", "status": "ok", "summary": "0 篇"}]}

    monkeypatch.setattr(pipeline, "_respond", fake_old)
    monkeypatch.setattr(pipeline, "_agentic_turn", fake_agentic)

    # 不传新关键字时保持旧调用路径。
    pipeline.ask(library, 1, "问题", [], cfg, online=True)
    assert events[-2] == ("old", None)
    # 显式关闭智能研读也是旧路径。
    pipeline.ask(library, 1, "问题", [], cfg, online=True, agentic=False,
                 allow_fulltext=True)
    assert events[-2] == ("old", None)
    # 离线即使传入 agentic=True 也绝不进入智能研读（不调用模型）。
    pipeline.ask(library, 1, "问题", [], cfg, online=False, agentic=True,
                 allow_fulltext=True)
    assert events[-2] == ("old", None) and not any(e[0] == "agentic" for e in events)
    # 在线显式开启才进入智能研读，并透传全文许可。
    pipeline.ask(library, 1, "问题", [], cfg, online=True, agentic=True,
                 allow_fulltext=True)
    assert ("agentic", True) in events
    assert events[-1][2]["trace"][0]["stage"] == "scope"


def test_online_agentic_ask_generates_cited_answer_and_uses_three_model_calls(monkeypatch, tmp_path):
    import src.rag_pipeline as pipeline

    class Db:
        def __init__(self):
            self.saved = []

        def history(self, sid, ids, turns):
            return []

        def save_turn(self, sid, ids, question, response):
            self.saved.append(response)

        def papers(self):
            return [{"id": "p1", "name": "合成论文"}]

    library = SimpleNamespace(db=Db())
    cfg = Settings(data=tmp_path, api_key="mock", base_url="https://mock.invalid", model="mock")
    model_calls = []
    answer = "该方法使用合成模块。[1]"
    citations = [{"refs": [1], "spans": ["S1-1"]}]

    def fake_complete(cfg, messages, *, structured=False):
        model_calls.append(messages)
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return json.dumps({"intent": "paper", "queries": ["合成方法"], "direct_answer": ""},
                              ensure_ascii=False)
        if prompts.AGENT_CRITIC in system:
            return json.dumps({"ok": True, "coverage_ok": True, "faithful": True,
                               "missing": [], "queries": [], "issues": []})
        return json.dumps({"answer": answer, "citations": citations}, ensure_ascii=False)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    monkeypatch.setattr(pipeline, "retrieve",
                        lambda library_, query, ids, k, threshold, compare=False, expand=True:
                        [_hit()])
    result = pipeline.ask(library, 7, "这篇论文的方法是什么？", ["p1"], cfg,
                          online=True, agentic=True, allow_fulltext=False)
    assert result["mode"].startswith("智能研读 · 原文核实")
    assert result["answer"] == answer and result["citations"] == citations
    assert result["sources"][0]["paper_id"] == "p1"
    assert result["diagram"] == "" and result["diagram_error"] == ""
    assert len(model_calls) == 3
    assert result["model_calls"] == 3 and result["trace"][-1]["summary"] == "本轮 3/5 次"
    assert library.db.saved[-1]["trace"] == result["trace"]


def test_openai_client_is_created_without_implicit_sdk_retries(monkeypatch):
    seen = {}
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(
                create=lambda **options: response))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAI)
    cfg = SimpleNamespace(api_key="synthetic", base_url="https://mock.invalid",
                          model="mock", temperature=.1)
    assert llm_client._complete(cfg, [{"role": "user", "content": "hi"}]) == "{}"
    assert seen["max_retries"] == 0


def test_agentic_diagram_retry_is_counted_and_revision_without_budget_keeps_diagram(monkeypatch, tmp_path):
    import src.rag_pipeline as pipeline

    class Db:
        def history(self, sid, ids, turns):
            return []

        def save_turn(self, sid, ids, question, response):
            self.response = response

        def papers(self):
            return [{"id": "p1", "name": "合成论文"}]

    library = SimpleNamespace(db=Db())
    cfg = Settings(data=tmp_path, api_key="mock", base_url="https://mock.invalid", model="mock")
    hits = [
        {"number": 1, "paper_id": "p1", "filename": "synthetic.pdf", "page": 1,
         "chunk_id": "p1:0", "excerpt": "第一步使用合成模块。", "score": .9},
        {"number": 2, "paper_id": "p1", "filename": "synthetic.pdf", "page": 1,
         "chunk_id": "p1:1", "excerpt": "第二步输出结果。", "score": .8},
    ]
    systems = []
    draft_answer = "第一步使用合成模块，第二步输出结果。[1,2]"
    draft_citations = [{"refs": [1, 2], "spans": ["S1-1", "S2-1"]}]

    def fake_complete(cfg_, messages, *, structured=False):
        system = messages[0]["content"]
        systems.append(system)
        if prompts.AGENT_PLAN in system:
            return json.dumps({"intent": "paper", "queries": ["方法流程"], "direct_answer": ""},
                              ensure_ascii=False)
        if prompts.AGENT_CRITIC in system:
            return json.dumps({"ok": False, "coverage_ok": False, "faithful": True,
                               "missing": ["缺少结果解释"], "queries": ["补充步骤"],
                               "issues": ["覆盖不够"]}, ensure_ascii=False)
        if prompts.FULL_ANSWER_DIAGRAM_RETRY in system:
            return json.dumps({"diagram": {
                "direction": "TD",
                "nodes": [{"id": "n1", "label": "第一步", "spans": ["S1-1"]},
                          {"id": "n2", "label": "第二步", "spans": ["S2-1"]}],
                "edges": [{"from": "n1", "to": "n2", "label": "随后",
                           "spans": ["S1-1", "S2-1"]}]}}, ensure_ascii=False)
        user_payload = json.loads(messages[-1]["content"])
        if user_payload.get("previous_answer"):
            assert user_payload["previous_answer"] == draft_answer
            assert "覆盖不够" in user_payload["previous_errors"]
            return json.dumps({
                "answer": "修订后的第一步仍使用合成模块。[1]",
                "citations": [{"refs": [1], "spans": ["S1-1"]}],
            }, ensure_ascii=False)
        return json.dumps({"answer": draft_answer, "citations": draft_citations},
                          ensure_ascii=False)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    monkeypatch.setattr(pipeline, "retrieve",
                        lambda *args, **kwargs: [dict(hit, number=i + 1) for i, hit in enumerate(hits)])
    result = pipeline.ask(library, 9, "画这个论文的研究流程图", ["p1"], cfg,
                          online=True, agentic=True, allow_fulltext=False)
    assert result["model_calls"] == 5 and len(systems) == 5
    assert result["answer"] == draft_answer and result["citations"] == draft_citations
    assert "```mermaid" not in result["answer"]
    assert result["diagram"].startswith("```mermaid\n") and "第一步" in result["diagram"]
    assert result["diagram_error"] == ""
    assert result["trace"][-1]["summary"] == "本轮 5/5 次"
    assert any(step["stage"] == "revise" and step["status"] == "warn"
               and "未保留流程图" in step["summary"]
               for step in result["trace"])
    assert any(prompts.FULL_ANSWER_DIAGRAM_RETRY in system for system in systems)


def test_mixed_validation_failure_rewrites_full_answer_and_stays_within_five(monkeypatch, tmp_path):
    import src.rag_pipeline as pipeline

    class Db:
        def history(self, sid, ids, turns):
            return []

        def save_turn(self, sid, ids, question, response):
            self.response = response

        def papers(self):
            return [{"id": "p1", "name": "合成论文"}]

    library = SimpleNamespace(db=Db())
    cfg = Settings(data=tmp_path, api_key="mock", base_url="https://mock.invalid", model="mock")
    hit = _hit()
    count = {"complete": 0, "analysis": 0, "rewrite": 0, "revision": 0}
    payloads = []
    invalid_answer = ("【论文依据】\n该方法使用合成模块。[1]\n\n"
                      "【模型分析与建议】\n建议增加对照实验。")
    valid_answer = ("【论文依据】\n该方法使用合成模块。[1]\n\n"
                    "【模型分析与建议】\n可围绕该模块增加对照实验，以评估方法改进效果。")
    revised_answer = ("【论文依据】\n该方法使用合成模块。[1]\n\n"
                      "【模型分析与建议】\n建议先明确改进目标，再用对照实验验证模块调整是否有效。")
    citations = [{"refs": [1], "spans": ["S1-1"]}]

    def fake_complete(cfg_, messages, *, structured=False):
        count["complete"] += 1
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return json.dumps({"intent": "mixed", "queries": ["合成方法优缺点"],
                               "direct_answer": ""}, ensure_ascii=False)
        if prompts.AGENT_CRITIC in system:
            return json.dumps({"ok": False, "coverage_ok": False, "faithful": True,
                               "missing": ["缺少原文依据"], "queries": ["补充方法"],
                               "issues": ["原稿无事实"]}, ensure_ascii=False)
        if prompts.INDEPENDENT in system:
            count["analysis"] += 1
            return "这是仅基于通用知识的独立分析。"
        user_payload = json.loads(messages[-1]["content"])
        payloads.append(user_payload)
        if user_payload.get("previous_answer") == invalid_answer:
            count["rewrite"] += 1
            return json.dumps({"answer": valid_answer, "citations": citations},
                              ensure_ascii=False)
        if user_payload.get("previous_answer"):
            count["revision"] += 1
            return json.dumps({"answer": revised_answer, "citations": citations},
                              ensure_ascii=False)
        return json.dumps({
            "answer": invalid_answer,
            "citations": [{"refs": [1], "spans": ["S1-99"]}],
        }, ensure_ascii=False)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: [dict(hit, number=1)])
    result = pipeline.ask(library, 10, "这些论文的方法有什么优缺点，如何改进？", ["p1"], cfg,
                          online=True, agentic=True, allow_fulltext=False)
    assert count == {"complete": 5, "analysis": 0, "rewrite": 1, "revision": 1}
    assert result["model_calls"] == 5 and len(payloads) == 3
    assert "previous_answer" not in payloads[0]
    assert payloads[1]["previous_answer"] == invalid_answer
    assert "spans" in json.dumps(payloads[1]["previous_errors"], ensure_ascii=False)
    assert payloads[1]["evidence"][0]["sentences"]["S1-1"] == "该方法使用合成模块。"
    assert payloads[2]["previous_answer"] == valid_answer
    assert "原稿无事实" in payloads[2]["previous_errors"]
    assert result["answer"] == revised_answer and result["citations"] == citations
    assert result["sources"] and "合成模块" in result["answer"]
    assert result["trace"][-1]["summary"] == "本轮 5/5 次"


def test_agentic_fulltext_complete_sends_ordered_pages_without_retrieval(monkeypatch, tmp_path):
    import src.rag_pipeline as pipeline
    from src.library import Library

    class Encoder:
        def query(self, text):
            return [1.0, 0.0, 0.0]

        def passages(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    cfg = Settings(data=tmp_path, api_key="mock", base_url="https://mock.invalid", model="mock")
    library = Library(cfg, Database(tmp_path), Encoder())
    chunks = [
        (1, "本文研究电池健康状态估计。第一步采集数据并清洗。"),
        (1, "第一步采集数据并清洗。第二步提取特征并训练模型。"),
        (2, "最后输出估计结果，并在测试集上评估。"),
    ]
    library.store.write("p1", "synthetic.pdf", 0, chunks, [[1.0, 0.0, 0.0]] * 3)
    library.db.record_paper("p1", "synthetic.pdf", 2, 3, cfg.index_name)
    sid = library.db.new_session(["p1"])
    payloads = []
    answer = "该方法先采集并清洗数据，再提取特征训练模型，最后输出估计结果并在测试集上评估。[1,2]"
    citations = [{"refs": [1, 2], "spans": ["S1-2", "S1-3", "S2-1"]}]

    def fake_complete(cfg_, messages, *, structured=False):
        system = messages[0]["content"]
        if prompts.AGENT_PLAN in system:
            return json.dumps({"intent": "paper", "queries": ["电池健康状态估计方法"],
                               "direct_answer": ""}, ensure_ascii=False)
        if prompts.AGENT_CRITIC in system:
            return json.dumps({"ok": True, "coverage_ok": True, "faithful": True,
                               "missing": [], "queries": [], "issues": []})
        payloads.append(json.loads(messages[-1]["content"]))
        return json.dumps({"answer": answer, "citations": citations}, ensure_ascii=False)

    def fail_retrieve(*args, **kwargs):
        raise AssertionError("完整全文已发送时不应再调用检索")

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    monkeypatch.setattr(pipeline, "retrieve", fail_retrieve)
    result = pipeline.ask(library, sid, "这篇论文的方法是什么？", ["p1"], cfg,
                          online=True, agentic=True, allow_fulltext=True)
    assert payloads and len(payloads[0]["evidence"]) == 2
    evidence = payloads[0]["evidence"]
    assert [item["page"] for item in evidence] == [1, 2]
    page1_text = "".join(evidence[0]["sentences"].values())
    assert page1_text == "本文研究电池健康状态估计。第一步采集数据并清洗。第二步提取特征并训练模型。"
    assert "最后输出估计结果" in "".join(evidence[1]["sentences"].values())
    assert evidence[0]["sentences"]["S1-2"] == "第一步采集数据并清洗。"
    assert evidence[1]["sentences"]["S2-1"] == "最后输出估计结果，并在测试集上评估。"
    assert result["answer"] == answer and result["citations"] == citations
    assert result["sources"][0]["chunk_id"] == "fulltext:p1:1"
    assert result["diagram"] == "" and result["diagram_error"] == ""
    assert "完整读取 2 页" in json.dumps(result["trace"], ensure_ascii=False)


def test_agentic_narrative_style_critic_triggers_existing_revision_and_keeps_citations(
        monkeypatch, tmp_path):
    import src.rag_pipeline as pipeline

    class Db:
        def history(self, sid, ids, turns):
            return []

        def save_turn(self, sid, ids, question, response):
            self.response = response

        def papers(self):
            return [{"id": "p", "name": "合成论文"}]

    library = SimpleNamespace(db=Db())
    cfg = Settings(data=tmp_path, api_key="mock", base_url="https://mock.invalid", model="mock")
    hit = {"number": 1, "paper_id": "p", "filename": "synthetic.pdf", "page": 1,
           "chunk_id": "p:0",
           "excerpt": "该文使用电压、电流和温度作为输入特征。电压和电流用于刻画充放电行为。",
           "score": .9}
    model_calls = []
    revision_payloads = []
    draft = "该文使用电压、电流和温度作为输入特征。[1] 电压和电流用于刻画充放电行为。[1]"
    revised = "该文以电压、电流和温度为输入特征，其中电压和电流用于刻画充放电行为。[1]"
    draft_citations = [{"refs": [1], "spans": ["S1-1"]},
                       {"refs": [1], "spans": ["S1-2"]}]
    revised_citations = [{"refs": [1], "spans": ["S1-1", "S1-2"]}]

    def fake_complete(cfg_, messages, *, structured=False):
        system = messages[0]["content"]
        model_calls.append(system)
        if prompts.AGENT_PLAN in system:
            return json.dumps({"intent": "paper", "queries": ["论文输入特征"],
                               "direct_answer": ""}, ensure_ascii=False)
        if prompts.AGENT_CRITIC in system:
            return json.dumps({"ok": True, "coverage_ok": True, "faithful": True,
                               "style_ok": False, "on_topic_ok": True,
                               "no_repetition_ok": False, "coherent_ok": False,
                               "transitions_ok": False,
                               "problem_types": ["repetition", "fragmented",
                                                 "missing_transition"],
                               "missing": [], "queries": [],
                               "issues": ["重复且缺少衔接，应按特征用途组织为整体叙述。"]},
                              ensure_ascii=False)
        payload = json.loads(messages[-1]["content"])
        if payload.get("previous_answer"):
            revision_payloads.append(payload)
            return json.dumps({"answer": revised, "citations": revised_citations},
                              ensure_ascii=False)
        return json.dumps({"answer": draft, "citations": draft_citations}, ensure_ascii=False)

    monkeypatch.setattr(llm_client, "_complete", fake_complete)
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: [dict(hit, number=1)])
    result = pipeline.ask(library, 14, "论文的特征是哪些？", ["p"], cfg,
                          online=True, agentic=True, allow_fulltext=False)
    trace_text = json.dumps(result["trace"], ensure_ascii=False)
    assert result["model_calls"] == 4 and len(model_calls) == 4
    assert len(revision_payloads) == 1
    assert revision_payloads[0]["previous_answer"] == draft
    assert "重复且缺少衔接" in revision_payloads[0]["previous_errors"]
    assert prompts.FULL_ANSWER_REWRITE in model_calls[-1]
    assert result["answer"] == revised and result["citations"] == revised_citations
    assert revised not in trace_text
    assert result["answer"].count("[1]") == 1 and result["sources"]
    assert "表达组织需重写" in trace_text and "重复且缺少衔接" not in trace_text
    assert any(step["stage"] == "revise" and step["status"] == "ok"
               for step in result["trace"])
