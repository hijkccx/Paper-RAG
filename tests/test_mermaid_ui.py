"""AppTest 页面回归：历史消息中的 Mermaid 仅交给隔离渲染器，普通文本/代码保持原样。"""
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT
from src import diagram_renderer
from src.database import Database


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    db = Database(tmp_path)
    sid = db.new_session()

    def add(answer, question="画一个流程图"):
        db.save_turn(sid, [], question, {"mode": "普通对话 · 模拟", "answer": answer, "sources": []})

    return SimpleNamespace(db=db, sid=sid, add=add)


def test_history_mermaid_reaches_isolated_renderer_and_plain_code_stays_code(history, monkeypatch):
    answer = (
        "这里是一般流程说明。\n```mermaid\nflowchart LR\n"
        '  A["开始"] --> B["中文分支"]\n```\n'
        "后续说明。\n```python\nprint('plain-code')\n```\n结束文字。"
    )
    history.add(answer)
    calls = []
    monkeypatch.setattr(diagram_renderer, "render",
                        lambda source, **kwargs: calls.append((source, kwargs)))

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert len(calls) == 1
    source, kwargs = calls[0]
    assert source.startswith("flowchart LR") and "中文分支" in source
    assert "```" not in source and kwargs["key"].endswith("-diagram-1")
    assert any("print('plain-code')" in code.value for code in app.code)
    assert not any("flowchart LR" in code.value for code in app.code)
    shown = "\n".join(item.value for item in app.text)
    assert "这里是一般流程说明。" in shown and "后续说明。" in shown and "结束文字。" in shown


def test_untrusted_mermaid_is_not_passed_to_renderer_and_raw_source_is_copyable(history, monkeypatch):
    raw = 'flowchart TD\n  click A callback "tip"\n  A["安全节点"] --> B["结束"]'
    history.add(f"不可信图：\n```mermaid\n{raw}\n```\n这是图后的普通文字。")
    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **kw: calls.append((a, kw)))

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not calls
    assert any("未渲染" in w.value and "回调" in w.value for w in app.warning)
    assert any("click A callback" in code.value for code in app.code)
    assert any("图后的普通文字" in text.value for text in app.text)


def test_explicit_mermaid_fence_with_invalid_header_shows_friendly_error_and_source(
        history, monkeypatch):
    raw = "sequenceDiagram\n  A->>B: hello"
    history.add(f"不支持的图：\n```mermaid\n{raw}\n```\n后面文字仍然显示。")
    calls = []
    monkeypatch.setattr(diagram_renderer, "render", lambda *a, **kw: calls.append((a, kw)))

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not calls
    assert any("未渲染" in item.value and "只支持" in item.value for item in app.warning)
    assert any("sequenceDiagram" in code.value for code in app.code)
    assert any("后面文字仍然显示" in text.value for text in app.text)


def test_renderer_exception_does_not_break_other_messages(history, monkeypatch):
    history.add("第一张图：\n```mermaid\nflowchart LR\n  A[\"输入\"] --> B[\"输出\"]\n```")
    history.add("这是第二条普通回答，不应被单图异常影响。", question="继续")

    def broken(*args, **kwargs):
        raise RuntimeError("synthetic renderer failure")

    monkeypatch.setattr(diagram_renderer, "render", broken)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert any("渲染组件暂不可用" in item.value for item in app.warning)
    assert any("flowchart LR" in code.value for code in app.code)
    assert any("第二条普通回答" in text.value for text in app.text)


def test_analysis_section_mermaid_is_labeled_as_non_evidence(history, monkeypatch):
    answer = (
        "【论文依据】\n本轮文字依据。\n\n"
        "【模型分析与建议】\n下面是一般示意，不代表论文事实：\n"
        '```mermaid\nflowchart LR\n  X["一般输入"] --> Y["一般输出"]\n```'
    )
    history.add(answer, question="画一般流程图并分析")
    calls = []
    monkeypatch.setattr(diagram_renderer, "render",
                        lambda source, **kwargs: calls.append((source, kwargs)))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and len(calls) == 1
    assert any("不是论文原文依据" in item.value for item in app.caption)
