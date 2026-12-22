"""只用合成材料验证布局、引用以及跨轮次接口请求上限。"""
from concurrent.futures import ThreadPoolExecutor
import json

import pymupdf
import pytest

from evaluation.agent_run import Budget
from src.citation import continuation_hints, InvalidAnswer, validate
from src.llm_client import ModelUnavailable
from src.pdf_parser import extract_pages
from src.prompts import messages, one_paragraph


def test_across_page_hints_keep_both_page_numbers():
    a = dict(number=2, paper_id="a", filename="a.pdf", page=3, chunk_id="a:15",
             excerpt="考察温度变化。用 15% 的", contribution_list=True)
    b = dict(number=1, paper_id="a", filename="a.pdf", page=4, chunk_id="a:18",
             excerpt="样本测试稳定性。", contribution_list=True)
    payload = json.loads(messages("怎么测试的？", [], [b, a], False)[-1]["content"])
    assert payload["possible_continuations"] == [["S2-2", "S1-1"]]
    assert not continuation_hints([a, dict(b, paper_id="b")])
    assert not continuation_hints([a, dict(b, excerpt="（3）结果。")])
    item = {"text": "测试样本占 15%。", "spans": ["S1-1"]}
    with pytest.raises(InvalidAnswer):
        validate(json.dumps({"items": [item]}), [a, b])
    item["spans"].append("S2-2")
    _, refs = validate(json.dumps({"items": [item]}), [a, b])
    assert {r["page"] for r in refs} == {3, 4}


def test_paragraph_request_preserves_citations():
    sources = [dict(number=1, excerpt="一。二。")]
    raw = json.dumps({"items": [{"text": "一。", "spans": ["S1-1"]},
                               {"text": "二。", "spans": ["S1-2"]}]})
    assert one_paragraph("请用一段话概括")
    assert one_paragraph("Summarize in one paragraph.")
    assert not one_paragraph("分条说明。")
    assert validate(raw, sources, single_paragraph=True)[0] == "一。 [1] 二。 [1]"
    assert "\n\n" in validate(raw, sources)[0]


def test_paper_prose_default_and_history():
    from src.ui import paper_prose
    q = "论文的特征是哪些"
    assert one_paragraph(q) and one_paragraph("论文有哪些创新点？")
    assert not one_paragraph("请分点说明") and not one_paragraph("Use bullet points.")
    assert "一段连贯" in messages(q, [], [], False, feedback="复核")[0]["content"]
    old = "门控网络使用阻抗数据。 [1] [3]\n\n专家网络则使用健康因子。 [2]"
    mode = "智能研读 · 原文核实"
    expected = old.replace("\n\n", " ")
    assert paper_prose(old, q, mode) == expected
    assert paper_prose(old, "分条说明", mode) == old
    assert paper_prose(old, q, "本地摘录") == old
    for tail in ("\n\n【专业背景】\n" + old, "\n\n```mermaid\n" + old + "\n```"):
        assert paper_prose(old + tail, q, "综合分析") == expected + tail


def test_table_percentages_require_cited_header_rows_dimension_and_sign():
    a = dict(number=1, paper_id="a", page=8, chunk_id="a:4",
             excerpt="表 2 试验数据 X/% A B\n20 3 8\n40 4 9")
    b = dict(number=2, paper_id="a", page=8, chunk_id="a:5",
             excerpt="40 4 9\n−60 5 7\n另有记录\n77 0 8")

    def check(text, second=b, spans=("S1-1", "S2-1")):
        raw = json.dumps({"items": [{"text": text, "spans": spans}]})
        return validate(raw, [a, second])

    assert len(check("X 有 20%、40% 和 −60%。")[1]) == 2
    for text in ("X 为 60%", "X 为 5%", "Y 为 −60%", "X 为 77%"):
        with pytest.raises(InvalidAnswer):
            check(text)
    for other in (dict(b, page=9), dict(b, paper_id="b"), dict(b, chunk_id="a:7"),
                  dict(b, excerpt="40 4 1\n−60 5 7")):
        with pytest.raises(InvalidAnswer):
            check("X 为 −60%", other)
    with pytest.raises(InvalidAnswer):
        check("X 为 −60%", spans=("S2-1",))


def test_gutter_overhang_is_not_a_full_width_line():
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for i in range(5):
            # 置入略微越过 300pt 中线的左栏长行。
            line = f"Left {i} " + ("x" * (47 if i == 2 else 34))
            page.insert_text((42, 160 + i * 16), line, fontsize=10)
            page.insert_text((316, 160 + i * 16), f"Right {i} " + "y" * 33, fontsize=10)
        assert 300 < page.search_for("Left 2 " + "x" * 47)[0].x1 < 309
        text = extract_pages(doc.tobytes())[0]
        assert text.index("Left 4") < text.index("Right 0")


def test_budget_persists_across_threads_and_rounds(tmp_path):
    path = tmp_path / "budget.db"
    limit = Budget(path, 5)

    def reserve(i):
        try:
            limit.reserve("first", str(i))
            return 1
        except ModelUnavailable:
            return 0

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(reserve, range(12))) == 5
    new = Budget(path, 5)
    assert new.count() == 5
    with pytest.raises(ModelUnavailable):
        new.reserve("second", "more")


def test_temporary_key_overrides_configuration_only_for_session(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from config import ROOT, Settings
    from src import llm_client

    # 用合成配置替换 Settings.load，保留“临时密钥覆盖本地配置”的断言但不读取 .env。
    settings = Settings(data=tmp_path, api_key="file-test-only",
                        base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    keys, agentic_keys = [], []

    def capture(cfg, *args):
        keys.append(cfg.api_key)
        return "你好"

    def capture_complete(cfg, messages, *, structured=False):
        agentic_keys.append(cfg.api_key)
        return json.dumps({"intent": "chat", "queries": [],
                           "direct_answer": "模型直答"}, ensure_ascii=False)

    monkeypatch.setattr(llm_client, "chat", capture)
    monkeypatch.setattr(llm_client, "_complete", capture_complete)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert app.text_input[0].value == ""
    app.toggle[0].set_value(True).run()
    # 明确关闭智能模式，验证原有 chat 路径的临时密钥覆盖行为。
    next(t for t in app.toggle if t.label == "智能研读流程").set_value(False).run()
    for value in ("temporary-test-only", ""):
        app.text_input[0].set_value(value).run()
        app.chat_input[0].set_value("hi").run()
        assert not app.exception
    assert keys == ["temporary-test-only", "file-test-only"]

    # 开启智能模式后，非问候问题由结构化规划器经 _complete 接收临时密钥。
    next(t for t in app.toggle if t.label == "智能研读流程").set_value(True).run()
    app.text_input[0].set_value("temporary-test-only").run()
    app.chat_input[0].set_value("什么是高斯过程回归？").run()
    assert not app.exception
    assert agentic_keys == ["temporary-test-only"]


def test_auth_error_has_recovery_hint_without_sensitive_details(monkeypatch):
    from config import Settings
    from src import llm_client

    def reject(**kwargs):
        exc = llm_client.OpenAIError("private-diagnostic")
        exc.status_code = 401
        raise exc

    monkeypatch.setattr(llm_client, "OpenAI", reject)
    with pytest.raises(ModelUnavailable, match="401.*配置在线模型") as caught:
        llm_client.chat(Settings(api_key="mock"), "hi", [])
    assert "private-diagnostic" not in str(caught.value)



@pytest.mark.parametrize(("evidence", "bad", "good"), [
    ("容量加速退化出现（约 100 次循环）早于热异常。",
     "容量加速退化在约100次循环时出现。",
     "容量加速退化比热异常早约 100 次循环。"),
    ("Capacity fade accelerated about 100 cycles before the thermal anomaly.",
     "Capacity fade accelerated at about cycle 100.",
     "Capacity fade accelerated about 100 cycles before the thermal anomaly."),
])
def test_reference_delta_is_not_an_absolute_cycle_number(evidence, bad, good):
    source = dict(number=1, excerpt=evidence)
    def response(text):
        return json.dumps({"items": [{"text": text, "spans": ["S1-1"]}]})
    with pytest.raises(InvalidAnswer, match="相对循环"):
        validate(response(bad), [source])
    assert validate(response(good), [source])[0] == good + " [1]"


def test_simultaneous_cycle_offset_and_absolute_index_can_both_be_cited():
    evidence = "在第 300 次循环时出现容量退化拐点，比热异常早约 300 次循环。"
    raw = json.dumps({"items": [{"text": "容量退化拐点在第 300 次循环时出现。", "spans": ["S1-1"]}]})
    assert validate(raw, [dict(number=1, excerpt=evidence)])[0].endswith("[1]")


@pytest.mark.parametrize(("text", "evidence", "accepted"), [
    ("前70%的循环用于训练。", "The first 70 percent of cycles were used for training.", True),
    ("前70%的循环用于训练。", "The first 70 per cent of cycles were used for training.", True),
    ("前70%的循环用于训练。", "The first 70% of cycles were used for training.", True),
    ("前70%的循环用于训练。", "The first 70 percentage points of cycles were used for training.", False),
    ("前70%的循环用于训练。", "The first 71 percent of cycles were used for training.", False),
    ("前71%的循环用于训练。", "The first 70 percent of cycles were used for training.", False),
])
def test_english_percent_and_per_cent_are_exact_equivalents_of_percent_sign(text, evidence,
                                                                              accepted):
    source = dict(number=1, excerpt=evidence)
    raw = json.dumps({"items": [{"text": text, "spans": ["S1-1"]}]})
    if accepted:
        assert validate(raw, [source])[0].endswith("[1]")
    else:
        with pytest.raises(InvalidAnswer, match="数值"):
            validate(raw, [source])
