"""在临时库操作历史列表，确保删除对象与当前阅读的对话互不混淆。"""
from streamlit.testing.v1 import AppTest

from config import ROOT, Settings
from src.database import Database


def test_delete_from_history(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    db = Database(tmp_path)
    db.record_paper("p", "示例.pdf", 1, 1, Settings.load().index_name)
    old = db.new_session(["p"])
    current = db.new_session(["p"])
    for sid, title in [(old, "历史问题"), (current, "当前问题")]:
        db.save_turn(sid, ["p"], title, {"mode": "本地摘录", "answer": title, "sources": []})

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert app.session_state["sid"] == current
    assert all(b.label != "删除对话" for b in app.main.button)

    def confirm_delete(sid):
        button = f"delete_chat_{sid}"
        app.sidebar.button(key=button).click().run()
        assert db.messages(sid)
        # AppTest 每次重跑整页，需保留打开弹窗的触发条件。浏览器只会重跑弹窗。
        app.sidebar.button(key=button).click()
        app.button(key=f"confirm_chat_{sid}").click().run()
        assert not app.exception

    assert len(db.sessions()) == 2
    confirm_delete(old)
    assert app.session_state["sid"] == current
    assert not db.messages(old) and db.messages(current)
    confirm_delete(current)
    assert len(db.sessions()) == 1
    assert app.session_state["sid"] not in (current, old)
    assert db.papers()[0]["name"] == "示例.pdf"
