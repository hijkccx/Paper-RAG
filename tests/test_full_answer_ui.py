"""完整 answer 原样展示、历史不改写、独立流程图附件与持久化提示的 UI 回归。

全部使用合成临时数据：monkeypatch config.Settings.load，不读 .env、不调用真实
模型或网络。数据库指向 tmp_path，AppTest 运行 app.py 验证历史展示。
"""
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT, Settings
from src import diagram_renderer, ui
from src.database import Database

ROOT = Path(__file__).resolve().parents[1]

# 含连续空行、多段、正文内引用编号与特殊空白（制表符/全角空格/不间断空格）的合成回答。
# 注：st.text 自身会 dedent+strip 首尾空白（Streamlit 行为），故用段间连续空行验证“不丢空行”。
VERBATIM_ANSWER = (
    "第一段结论：门控网络使用阻抗数据。 [1] [3]\n"
    "\n"
    "\n"
    "第二段说明，含特殊空白：\t制表符、\u3000全角空格与\u00a0不间断空格。\n"
    "\n"
    "\n"
    "\n"
    "第三段收尾——标点保持原样；「引号」与（括号）不改。 [2]"
)
MERMAID_DIAGRAM = '```mermaid\nflowchart TD\n  A["开始"] --> B["结束"]\n```'


@pytest.fixture
def env(tmp_path, monkeypatch):
    """合成 Settings.load，数据库指向临时目录；不读 .env、不加载真实模型。"""
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    settings = Settings(data=tmp_path, api_key="mock",
                        base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    db = Database(tmp_path)
    return SimpleNamespace(db=db, settings=settings, tmp_path=tmp_path)


def make_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def assistant_row(db, sid):
    return next(m for m in db.messages(sid) if m["role"] == "assistant")


def text_values(app):
    return [t.value for t in app.text]


# --- 1. 完整 answer 原样展示：不丢空行、不改标点 -------------------------------

def test_full_answer_displayed_verbatim(env):
    db = env.db
    sid = db.new_session()
    db.save_turn(sid, [], "论文的特征是哪些？",
                 {"mode": "智能研读 · 原文核实", "answer": VERBATIM_ANSWER, "sources": []})
    # 数据库 content 与模型原文完全一致。
    assert assistant_row(db, sid)["content"] == VERBATIM_ANSWER
    app = make_app()
    assert not app.exception
    # st.text 的 value 保留换行与特殊空白；历史展示与数据库 content 完全一致。
    assert VERBATIM_ANSWER in text_values(app)
    # 段间连续空行与特殊空白都没有丢失，标点未改。
    shown = next(t for t in text_values(app) if t == VERBATIM_ANSWER)
    assert shown == VERBATIM_ANSWER
    assert "\n\n\n" in shown and "\t" in shown and "\u3000" in shown and "\u00a0" in shown


# --- 2. app 历史展示不调用 paper_prose --------------------------------------

def test_app_never_calls_paper_prose(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    # 该场景若调用 paper_prose 会把引用句间的空行合并；原样展示则保留空行。
    answer = "门控网络使用阻抗数据。 [1] [3]\n\n专家网络则使用健康因子。 [2]"
    db.save_turn(sid, [], "论文的特征是哪些",
                 {"mode": "智能研读 · 原文核实", "answer": answer, "sources": []})

    def boom(*args, **kwargs):
        raise AssertionError("app 历史展示不应调用 paper_prose")

    monkeypatch.setattr(ui, "paper_prose", boom)
    app = make_app()
    assert not app.exception
    # 正文未被合并改写，空行保留。
    assert answer in text_values(app)


def test_paper_prose_still_callable_for_legacy_interface():
    # 旧单元测试接口仍可用：函数本身保留，仅 app 不再调用它。
    old = "门控网络使用阻抗数据。 [1] [3]\n\n专家网络则使用健康因子。 [2]"
    q = "论文的特征是哪些"
    mode = "智能研读 · 原文核实"
    assert ui.paper_prose(old, q, mode) == old.replace("\n\n", " ")
    assert ui.paper_prose(old, "分条说明", mode) == old
    assert ui.paper_prose(old, q, "本地摘录") == old


# --- 3. 独立流程图附件：持久化、单独渲染、不拼进正文 ---------------------------

def test_diagram_attachment_persisted_and_rendered_separately(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    answer = "这是正文结论，不含任何代码块。 [1]"
    db.save_turn(sid, [], "画一个流程图",
                 {"mode": "普通对话 · 模拟", "answer": answer, "sources": [],
                  "diagram": MERMAID_DIAGRAM})
    row = assistant_row(db, sid)
    assert row["diagram"] == MERMAID_DIAGRAM
    assert row["content"] == answer  # 正文未拼接 diagram
    user = next(m for m in db.messages(sid) if m["role"] == "user")
    assert user["diagram"] == ""

    calls = []
    monkeypatch.setattr(diagram_renderer, "render",
                        lambda source, **kwargs: calls.append((source, kwargs)))
    app = make_app()
    assert not app.exception
    # 附件单独渲染一次，源码为 mermaid 内部（不含 fence），key 为附件 key。
    assert len(calls) == 1
    source, kwargs = calls[0]
    assert source.startswith("flowchart TD") and "```" not in source
    assert kwargs["key"].endswith("_diagram") and not kwargs["key"].endswith("-diagram-1")
    # 正文原样展示，不含 diagram 代码块（说明未拼接，ui.answer 不渲染附件的图）。
    assert answer in text_values(app)
    assert not any("flowchart TD" in t for t in text_values(app))
    assert not any("```" in t for t in text_values(app))
    assert not any("flowchart TD" in c.value for c in app.code)
    assert any("流程图附件" in c.value for c in app.caption)


def test_empty_diagram_renders_nothing(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    db.save_turn(sid, [], "问题",
                 {"mode": "本地摘录", "answer": "普通回答", "sources": [], "diagram": None})
    assert assistant_row(db, sid)["diagram"] == ""
    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **k: calls.append((a, k)))
    app = make_app()
    assert not app.exception and not calls
    assert not any("流程图附件" in c.value for c in app.caption)


def test_malformed_diagram_attachment_shows_error_without_render(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    db.save_turn(sid, [], "问题",
                 {"mode": "本地摘录", "answer": "正文", "sources": [],
                  "diagram": "```python\nprint(1)\n```"})
    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **k: calls.append((a, k)))
    app = make_app()
    assert not app.exception and not calls
    assert any("流程图附件无效" in w.value for w in app.warning)


def test_unsafe_diagram_attachment_sanitized_not_rendered(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    unsafe = '```mermaid\nflowchart TD\n  click A callback "x"\n  A["a"] --> B["b"]\n```'
    db.save_turn(sid, [], "问题",
                 {"mode": "本地摘录", "answer": "正文", "sources": [], "diagram": unsafe})
    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **k: calls.append((a, k)))
    app = make_app()
    assert not app.exception and not calls
    assert any("未渲染" in w.value for w in app.warning)
    assert any("click A callback" in c.value for c in app.code)


# --- 4. 旧 SQLite 数据库自动增量迁移 ----------------------------------------

def _build_legacy_db(path):
    """手工构造旧 schema：messages 无 trace/diagram/diagram_error/notice 列。"""
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE papers(id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER NOT NULL,
            chunks INTEGER NOT NULL, index_name TEXT NOT NULL, added TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
            updated TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE session_papers(session_id INTEGER REFERENCES sessions ON DELETE CASCADE,
            paper_id TEXT REFERENCES papers ON DELETE CASCADE, PRIMARY KEY(session_id, paper_id));
        CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE,
            role TEXT NOT NULL, content TEXT NOT NULL, mode TEXT NOT NULL,
            scope TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE citations(message_id INTEGER REFERENCES messages ON DELETE CASCADE,
            number INTEGER, paper_id TEXT, filename TEXT, page INTEGER,
            chunk_id TEXT, excerpt TEXT, score REAL, PRIMARY KEY(message_id,number));
    """)
    conn.execute("INSERT INTO sessions(title) VALUES('旧对话')")
    sid = conn.execute("SELECT id FROM sessions").fetchone()[0]
    conn.execute("INSERT INTO messages(session_id,role,content,mode,scope) VALUES(?,?,?,?,?)",
                 (sid, "user", "旧问题", "本地摘录", "[]"))
    conn.execute("INSERT INTO messages(session_id,role,content,mode,scope) VALUES(?,?,?,?,?)",
                 (sid, "assistant", "旧回答正文。 [1]", "本地摘录", "[]"))
    mid = conn.execute("SELECT id FROM messages WHERE role='assistant'").fetchone()[0]
    conn.execute("INSERT INTO citations VALUES(?,?,?,?,?,?,?,?)",
                 (mid, 1, "p", "旧论文.pdf", 2, "p:0", "旧摘录原文。", 0.91))
    conn.commit()
    conn.close()
    return sid


def test_legacy_db_auto_migrates_and_keeps_data(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    sid = _build_legacy_db(tmp_path / "paper_rag.db")
    settings = Settings(data=tmp_path, api_key="mock",
                        base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))

    db = Database(tmp_path)  # 触发增量迁移
    with db.connect() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
    assert {"trace", "diagram", "diagram_error", "notice"} <= cols

    rows = db.messages(sid)
    assert len(rows) == 2  # 旧消息未删除、未清空
    row = assistant_row(db, sid)
    assert row["content"] == "旧回答正文。 [1]"
    assert row["diagram"] == "" and row["diagram_error"] == "" and row["notice"] == ""
    assert row["trace"] == []
    assert len(row["sources"]) == 1  # 旧引用保留
    assert row["sources"][0]["excerpt"] == "旧摘录原文。"

    app = make_app()
    assert not app.exception
    assert "旧回答正文。 [1]" in text_values(app)
    assert "旧问题" in text_values(app)
    assert "旧摘录原文。" in text_values(app)
    # 旧消息默认空，不显示附件/提示。
    assert not any("流程图附件" in c.value for c in app.caption)
    assert not any(w.value.startswith("流程图未展示") for w in app.warning)


# --- 5. 旧历史正文里的 Mermaid fence 仍由 ui.answer 兼容渲染 ------------------

def test_legacy_mermaid_fence_in_body_still_rendered(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    answer = ('正文说明。\n```mermaid\nflowchart LR\n  A["输入"] --> B["输出"]\n```\n后续文字。')
    db.save_turn(sid, [], "画一个流程图",
                 {"mode": "普通对话 · 模拟", "answer": answer, "sources": []})
    calls = []
    monkeypatch.setattr(diagram_renderer, "render",
                        lambda source, **kwargs: calls.append((source, kwargs)))
    app = make_app()
    assert not app.exception
    assert len(calls) == 1
    source, kwargs = calls[0]
    assert source.startswith("flowchart LR") and "```" not in source
    # 正文内联图使用 ui.answer 的 -diagram-N key，而非附件 key。
    assert kwargs["key"].endswith("-diagram-1")
    assert "正文说明。" in " ".join(text_values(app))
    assert "后续文字。" in " ".join(text_values(app))


# --- 6. 独立持久化提示 diagram_error / notice --------------------------------

def test_diagram_error_and_notice_persisted_and_shown_independently(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    answer = "正文结论，不含提示文字。 [1]"
    error = "流程图源码未通过安全校验，未展示。"
    notice = "本轮回答仅供参考，请核对原文。"
    db.save_turn(sid, [], "问题",
                 {"mode": "智能研读", "answer": answer, "sources": [],
                  "diagram": "", "diagram_error": error, "notice": notice})
    row = assistant_row(db, sid)
    assert row["diagram_error"] == error and row["notice"] == notice
    assert row["content"] == answer  # 提示绝未拼进正文
    user = next(m for m in db.messages(sid) if m["role"] == "user")
    assert user["diagram_error"] == "" and user["notice"] == ""

    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **k: calls.append((a, k)))
    app = make_app()
    assert not app.exception and not calls  # diagram 为空，不渲染
    # 正文原样，提示作为独立元素出现，未改写/拼接正文。
    assert answer in text_values(app)
    assert not any(error in t or notice in t for t in text_values(app))
    assert any(w.value == "流程图未展示：" + error for w in app.warning)
    assert any(c.value == notice for c in app.caption)


def test_old_messages_without_error_or_notice_show_nothing(env):
    db = env.db
    sid = db.new_session()
    db.save_turn(sid, [], "旧问题", {"mode": "本地摘录", "answer": "旧回答", "sources": []})
    row = assistant_row(db, sid)
    assert row["diagram_error"] == "" and row["notice"] == ""
    app = make_app()
    assert not app.exception
    assert not any(w.value.startswith("流程图未展示") for w in app.warning)
    assert "旧回答" in text_values(app)


def test_live_new_turn_persists_diagram_and_notice(env, monkeypatch):
    db = env.db
    sid = db.new_session()
    answer = "本轮正文结论。 [1]"
    notice = "本轮仅展示本地摘录，需重新核对原文。"
    result = {"mode": "智能研读", "answer": answer, "sources": [], "trace": [],
              "diagram": MERMAID_DIAGRAM, "diagram_error": "", "notice": notice}

    def fake_ask(library, sid_, question, ids, cfg, **kwargs):
        library.db.save_turn(sid_, ids, question, result)
        return result

    monkeypatch.setattr("src.rag_pipeline.ask", fake_ask)
    calls = []
    monkeypatch.setattr(diagram_renderer, "render",
                        lambda source, **kwargs: calls.append((source, kwargs)))
    app = make_app()
    assert not app.exception
    app.chat_input[0].set_value("新问题").run()
    assert not app.exception
    row = assistant_row(db, sid)
    assert row["diagram"] == MERMAID_DIAGRAM and row["notice"] == notice
    assert row["content"] == answer
    assert answer in text_values(app)
    assert any(c.value == notice for c in app.caption)
    assert len(calls) == 1 and calls[0][1]["key"].endswith("_diagram")
