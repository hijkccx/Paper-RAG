"""智能研读 UI 测试。全部使用合成配置与 fake ask：不读 .env、不调用真实模型或网络。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config import Settings
from src.database import Database

ROOT = Path(__file__).resolve().parents[1]
TRACE = [
    {"stage": "scope", "label": "范围", "status": "ok", "summary": "1 篇论文 · Top-K 5"},
    {"stage": "retrieve", "label": "检索", "status": "ok", "summary": "命中 5 个片段"},
]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """合成 Settings.load 与 ask，数据库指向临时目录。"""
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    settings = Settings(data=tmp_path, api_key="mock",
                        base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    db = Database(tmp_path)
    db.record_paper("p", "示例.pdf", 1, 1, settings.index_name)
    calls = []

    def fake_ask(library, sid, question, ids, cfg, **kwargs):
        calls.append({"sid": sid, "question": question, "ids": list(ids),
                      "settings": cfg, **kwargs})
        result = {"mode": "智能研读" if kwargs.get("agentic") else "本地摘录",
                  "answer": "合成回答：依据检索片段归纳。", "sources": [],
                  "trace": list(TRACE) if kwargs.get("agentic") else []}
        library.db.save_turn(sid, ids, question, result)
        return result

    monkeypatch.setattr("src.rag_pipeline.ask", fake_ask)
    return {"db": db, "calls": calls, "settings": settings}


def make_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def go_online(app):
    toggle = next(t for t in app.sidebar.toggle if t.label == "启用大模型生成")
    return toggle.set_value(True).run()


def toggle(app, label):
    return next(t for t in app.sidebar.toggle if t.label == label)


def ask_question(app, text="这篇论文使用了什么方法？"):
    return app.chat_input[0].set_value(text).run()


def test_offline_keeps_agentic_off(env):
    app = make_app()
    assert not app.exception
    labels = [t.label for t in app.sidebar.toggle]
    assert "智能研读流程" not in labels
    assert "允许发送短论文全文" not in labels
    ask_question(app)
    assert not app.exception
    assert len(env["calls"]) == 1
    call = env["calls"][0]
    assert call["online"] is False
    assert call["agentic"] is False
    assert call["allow_fulltext"] is False
    # 既有检索行为保持不变。
    assert call["compare"] is False and call["expand"] is True and call["strict"] is False
    assert call["ids"] == ["p"]


def test_online_agentic_defaults_on(env):
    app = go_online(make_app())
    assert not app.exception
    agentic = toggle(app, "智能研读流程")
    fulltext = toggle(app, "允许发送短论文全文")
    assert agentic.value is True
    assert fulltext.value is False and not fulltext.disabled
    ask_question(app)
    assert not app.exception
    call = env["calls"][-1]
    assert call["online"] is True
    assert call["agentic"] is True
    assert call["allow_fulltext"] is False


def test_agentic_off_falls_back_and_blocks_fulltext(env):
    app = go_online(make_app())
    toggle(app, "允许发送短论文全文").set_value(True).run()
    toggle(app, "智能研读流程").set_value(False).run()
    assert not app.exception
    assert toggle(app, "允许发送短论文全文").disabled
    ask_question(app)
    assert not app.exception
    call = env["calls"][-1]
    assert call["online"] is True
    assert call["agentic"] is False
    assert call["allow_fulltext"] is False


def test_fulltext_only_when_opted_in(env):
    app = go_online(make_app())
    assert toggle(app, "允许发送短论文全文").value is False
    ask_question(app)
    assert env["calls"][-1]["allow_fulltext"] is False
    toggle(app, "允许发送短论文全文").set_value(True).run()
    ask_question(app, "第二个问题")
    assert not app.exception
    call = env["calls"][-1]
    assert call["agentic"] is True and call["allow_fulltext"] is True


def test_trace_saved_and_shown_in_expander(env, monkeypatch):
    # trace 的数据库持久化由后端任务负责；这里在读取层附加 trace 模拟其结果。
    original = Database.messages

    def with_trace(self, sid):
        rows = original(self, sid)
        for m in rows:
            if m["role"] == "assistant":
                m["trace"] = list(TRACE)
        return rows

    monkeypatch.setattr(Database, "messages", with_trace)
    app = go_online(make_app())
    ask_question(app)
    assert not app.exception
    call = env["calls"][-1]
    assert call["agentic"] is True
    rows = env["db"].messages(call["sid"])
    assert len(rows) == 2  # fake ask 已把本轮写入合成数据库
    expanders = [e for e in app.expander if e.label == "研读过程"]
    assert len(expanders) == 1
    assert expanders[0].proto.expanded is False
    texts = [t.value for t in expanders[0].text]
    assert any("范围" in t and "1 篇论文" in t for t in texts)
    assert any("检索" in t and "命中 5 个片段" in t for t in texts)


def test_legacy_messages_without_trace(env):
    db = env["db"]
    sid = db.new_session(["p"])
    db.save_turn(sid, ["p"], "旧问题", {"mode": "本地摘录", "answer": "旧回答", "sources": []})
    app = make_app()
    assert not app.exception
    assert app.session_state["sid"] == sid
    assert all(e.label != "研读过程" for e in app.expander)


def test_trace_filters_and_truncates():
    def script():
        from src import ui
        ui.trace([
            {"stage": "scope", "label": "范围", "status": "ok", "summary": "x" * 500},
            "无效项", None, 42, {},
            {"label": "检索", "status": "warn", "summary": {"raw": "debug"}},
            {"summary": "只有摘要"},
        ])
        ui.trace(None)
        ui.trace([])
        ui.trace([{}, None, "字符串"])

    app = AppTest.from_function(script, default_timeout=15).run()
    assert not app.exception
    expanders = [e for e in app.expander if e.label == "研读过程"]
    assert len(expanders) == 1  # 空或全无效的 trace 不渲染面板
    texts = [t.value for t in expanders[0].text]
    assert len(texts) == 3
    assert "x" * 160 in texts[0] and "x" * 161 not in texts[0]
    assert "debug" not in " ".join(texts)  # 非字符串摘要被丢弃
    assert any("只有摘要" in t for t in texts)
    assert all(len(t) <= 220 for t in texts)


def test_history_switch_and_new_chat_keep_modes_but_never_carry_fulltext_grant(env):
    db = env["db"]
    older = db.new_session(["p"])
    db.save_turn(older, ["p"], "较旧问题", {"mode": "本地摘录", "answer": "旧回答", "sources": []})
    current = db.new_session(["p"])
    db.save_turn(current, ["p"], "当前问题", {"mode": "本地摘录", "answer": "现回答", "sources": []})
    app = go_online(make_app())
    assert app.session_state["sid"] == current
    toggle(app, "仅依据论文回答").set_value(True).run()
    toggle(app, "允许发送短论文全文").set_value(True).run()
    assert not app.exception and toggle(app, "允许发送短论文全文").value is True

    next(button for button in app.sidebar.button if button.label == "较旧问题").click().run()
    assert not app.exception and app.session_state["sid"] == older
    assert toggle(app, "启用大模型生成").value is True
    assert toggle(app, "仅依据论文回答").value is True
    assert toggle(app, "智能研读流程").value is True
    assert toggle(app, "允许发送短论文全文").value is False
    assert not any("当前为本地模式" in c.value for c in app.sidebar.caption)
    ask_question(app, "旧会话问题")
    call = env["calls"][-1]
    assert call["sid"] == older and call["online"] is True and call["strict"] is True
    assert call["agentic"] is True and call["allow_fulltext"] is False

    toggle(app, "允许发送短论文全文").set_value(True).run()
    next(button for button in app.sidebar.button if button.label == "当前问题").click().run()
    assert app.session_state["sid"] == current
    assert toggle(app, "启用大模型生成").value is True
    assert toggle(app, "仅依据论文回答").value is True
    assert toggle(app, "智能研读流程").value is True
    assert toggle(app, "允许发送短论文全文").value is False

    # 切回旧会话也不能恢复之前勾选过的全文授权。
    next(button for button in app.sidebar.button if button.label == "较旧问题").click().run()
    assert toggle(app, "允许发送短论文全文").value is False
    toggle(app, "允许发送短论文全文").set_value(True).run()
    next(button for button in app.sidebar.button if button.label == "新对话").click().run()
    assert not app.exception
    assert app.session_state["sid"] not in {older, current}
    assert toggle(app, "启用大模型生成").value is True
    assert toggle(app, "仅依据论文回答").value is True
    assert toggle(app, "智能研读流程").value is True
    assert toggle(app, "允许发送短论文全文").value is False


def test_reselecting_papers_resets_fulltext_grant(env):
    db = env["db"]
    db.record_paper("p2", "第二篇.pdf", 1, 1, env["settings"].index_name)
    app = go_online(make_app())
    multiselect = next(m for m in app.multiselect if m.label == "本次检索范围")
    multiselect.set_value(["p", "p2"]).run()
    toggle(app, "允许发送短论文全文").set_value(True).run()
    assert toggle(app, "允许发送短论文全文").value is True
    next(m for m in app.multiselect if m.label == "本次检索范围").set_value(["p"]).run()
    assert not app.exception
    assert toggle(app, "允许发送短论文全文").value is False


def test_fulltext_page_shows_fulltext_label_instead_of_fake_cosine_score(env):
    db = env["db"]
    sid = db.new_session(["p"])
    db.save_turn(sid, ["p"], "全文问题", {
        "mode": "智能研读 · 原文核实 · mock",
        "answer": "合成回答 [1]",
        "sources": [{"number": 1, "paper_id": "p", "filename": "示例.pdf", "page": 1,
                     "chunk_id": "fulltext:p:1", "excerpt": "这是完整的一页合成文本。",
                     "score": 1.0}],
        "trace": list(TRACE),
    })
    app = make_app()
    assert not app.exception
    captions = [c.value for c in app.caption]
    assert any("全文页" in value for value in captions)
    assert not any("余弦相似度 1.000" in value for value in captions)
