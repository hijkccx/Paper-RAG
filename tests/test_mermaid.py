"""Mermaid 流程图的隔离回归：全部使用合成论文片段和模拟模型，不读取真实会话。"""
import json
import re
from types import SimpleNamespace

import pytest

from config import Settings
from src import llm_client, prompts, rag_pipeline
from src.citation import (
    InvalidAnswer, REFUSAL, recover_partial_diagram, validate_with_diagram, without_refs)
from src.database import Database
from src.intent import Intent, classify
from src.library import Library
from src.llm_client import ModelUnavailable
from src.mermaid import (
    build_evidence_mermaid, diagram_requested, is_flowchart, mermaid_fence, sanitize_source)
from src.rag_pipeline import ask

EXCERPT = "首先采集电压与电流序列。随后提取阻抗特征。最后训练高斯过程回归模型。"
PARTIAL_EXCERPT = "第一步采集数据。第二步清洗数据。第三步提取特征。第四步训练分类器。第五步输出预测结果。"


def evidence_diagram():
    return {
        "direction": "TD",
        "nodes": [
            {"id": "n1", "label": "采集电压与电流序列", "spans": ["S1-1"]},
            {"id": "n2", "label": "提取阻抗特征", "spans": ["S1-2"]},
            {"id": "n3", "label": "训练高斯过程回归模型", "spans": ["S1-3"]},
        ],
        "edges": [
            {"from": "n1", "to": "n2", "label": "随后", "spans": ["S1-1", "S1-2"]},
            {"from": "n2", "to": "n3", "label": "最后", "spans": ["S1-2", "S1-3"]},
        ],
    }


def hit(page=3):
    return dict(number=1, paper_id="p", filename="synthetic.pdf", page=page, score=.93,
                chunk_id="p:0", excerpt=EXCERPT)


def partial_hit(page=3):
    return dict(number=1, paper_id="p", filename="synthetic.pdf", page=page, score=.93,
                chunk_id="p:0", excerpt=PARTIAL_EXCERPT)


def partial_candidate(*, disconnect=False):
    nodes = [
        {"id": "n1", "label": "采集数据", "spans": ["S1-1"]},
        {"id": "n2", "label": "清洗数据", "spans": ["S1-2"]},
        {"id": "n3", "label": "提取特征", "spans": ["S1-3"]},
        {"id": "n4", "label": "训练分类器", "spans": ["S1-4"]},
        {"id": "n5", "label": "输出预测结果", "spans": ["S1-5"]},
    ]
    edges = [
        {"from": "n1", "to": "n2", "label": "随后", "spans": ["S1-1", "S1-2"]},
        {"from": "n2", "to": "n3", "label": "随后", "spans": ["S1-2", "S1-3"]},
        {"from": "n3", "to": "n4", "label": "随后", "spans": ["S1-3", "S1-4"]},
    ]
    if disconnect:
        edges += [
            {"from": "n1", "to": "n4", "label": "汇总", "spans": ["S1-1", "S1-4"]},
            {"from": "n4", "to": "n5", "label": "直接跳过", "spans": ["S1-5"]},
        ]
    else:
        edges += [
            {"from": "n4", "to": "n5", "label": "最后", "spans": ["S1-4", "S1-5"]},
            {"from": "n1", "to": "n5", "label": "直接跳过", "spans": ["S1-5"]},
        ]
    return {"direction": "TD", "nodes": nodes, "edges": edges}


FLOW_TEXT = "研究先采集电压与电流序列，随后提取阻抗特征，最后训练高斯过程回归模型。 [1]"
FLOW_SPANS = ("S1-1", "S1-2", "S1-3")


def full(answer, *citations, diagram=None):
    """新契约响应：完整 answer、与正文引用组一一对应的 citations，以及可选的独立 diagram。

    每个 citation 可写成单个 span、多个 span 的列表/元组（对应一个引用组），或完整的映射对象。
    """
    items = []
    for citation in citations:
        if isinstance(citation, dict):
            items.append(citation)
        else:
            spans = [citation] if isinstance(citation, str) else list(citation)
            items.append({"refs": [1], "spans": spans})
    obj = {"answer": answer, "citations": items}
    if diagram is not None:
        obj["diagram"] = diagram
    return obj


def mixed(basis, analysis, background=None):
    """综合分析正文由模型自己分栏；流程图是独立附件，不出现在正文中。"""
    parts = [f"【论文依据】\n{basis}"]
    if background is not None:
        parts.append(f"【专业背景】\n{background}")
    parts.append(f"【模型分析与建议】\n{analysis}")
    return "\n\n".join(parts)


@pytest.fixture
def case(tmp_path, monkeypatch):
    cfg = Settings(data=tmp_path, api_key="mock-only", base_url="https://mock.invalid")
    db = Database(tmp_path)
    db.record_paper("p", "synthetic.pdf", 5, 1, cfg.index_name)
    library = Library(cfg, db)
    sid = db.new_session(["p"])
    hits = [hit()]
    calls, searches, replies = [], [], []

    def complete(cfg, messages, *, structured=False):
        calls.append((messages, structured))
        assert replies, "意外调用模型"
        result = replies.pop(0)
        return json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else result

    def retrieve(library, query, ids, *args):
        searches.append((query, ids))
        return list(hits)

    monkeypatch.setattr(llm_client, "_complete", complete)
    monkeypatch.setattr(rag_pipeline, "retrieve", retrieve)

    def send(question, *, ids=("p",), online=True, **kwargs):
        return ask(library, sid, question, list(ids), cfg, online=online, **kwargs)

    return SimpleNamespace(db=db, sid=sid, library=library, cfg=cfg, hits=hits, calls=calls,
                           searches=searches, replies=replies, send=send)


@pytest.mark.parametrize("source", [
    'flowchart TD\n  A["开始"] --> B{"条件判断?"}\n  B -->|是| C["长标签：包含中文、标点和分支的步骤"]\n  B -->|否| D["结束"]',
    '%% 顶部说明\nflowchart LR\n  A["第一步"] --> B["第二步"]',
    'graph TD\n  A["click next"] --> B["done"]',
])
def test_sanitizer_accepts_safe_flowcharts(source):
    safe, error = sanitize_source(source)
    assert safe == source.strip() and error is None


@pytest.mark.parametrize("source", [
    "flowchart TD\n  %%{init: {'securityLevel':'loose'}}%%\n  A-->B",
    'flowchart TD\n  A["<img src=x onerror=alert(1)>"]',
    'flowchart TD\n  A["<script>alert(1)</script>"]',
    'flowchart TD\n  click A callback "tip"',
    'flowchart TD\n  A["[链接](https://example.invalid)"]',
    'flowchart TD\n  A["javascript:alert(1)"]',
    'flowchart TD\n  A["https://example.invalid/a.png"]',
    'flowchart TD\n  A["&#x6a;avascript:alert(1)"]',
    "flowchart TD\n  style A fill:url(https://example.invalid/a.png)",
    "flowchart TD\n  A[data:image/svg+xml,<svg/>]",
    'flowchart TD\n  A@{ img: "/some-relative-image.png", label: "图片", pos: "t", w: 60, h: 60 }',
    'flowchart TD\n  A@{ icon: "fa:user", label: "图标" }',
    'flowchart TD\n  A@{ shape: image, img: "//example.invalid/beacon.png", label: "x" }',
    'flowchart TD\n  A@{ "img": "relative.png", label: "x" }',
    'flowchart TD\n  A@{ shape: "image", label: "x" }',
    'flowchart TD\n  A-->B; click B "//127.0.0.1:9/beacon"',
    "sequenceDiagram\n  A->>B: hello",
    "flowchart TD\n  A[" + "x" * 13000 + "]",
])
def test_sanitizer_rejects_untrusted_or_unsupported_content(source):
    safe, error = sanitize_source(source)
    assert safe is None and error


def test_mermaid_fence_and_request_detection():
    code = 'flowchart LR\nA["开始"] --> B["结束"]'
    assert is_flowchart(code) and mermaid_fence("mermaid", code) and mermaid_fence("", code)
    assert not mermaid_fence("python", code)
    # 明确标了 mermaid 的代码块交给渲染入口，由清洗器给出友好错误并保留源码。
    assert mermaid_fence("mermaid", "sequenceDiagram\nA->>B: hi")
    for question in ["画一个流程图", "把这篇论文的研究流程画成流程图",
                     "把它画成流程图", "Please draw a workflow diagram."]:
        assert diagram_requested(question)
    for question in ["解释这篇论文的方法", "写一个计算 RMSE 的函数", "这一页在哪里",
                     "解释这张流程图", "论文里的流程图有什么问题？"]:
        assert not diagram_requested(question)


def test_img_text_in_ordinary_label_is_not_an_external_shape():
    source = 'flowchart TD\n  A["img: 图像预处理"] --> B["icon: 特征说明"]'
    assert sanitize_source(source) == (source, None)


def test_evidence_diagram_builder_escapes_untrusted_labels():
    code = build_evidence_mermaid(
        "LR",
        [("N1", '输入 "A" | <b> & # [1]'), ("N2", "换行后的标签")],
        [("N1", "N2", "通过 | 条件\n[2]")],
    )
    assert "flowchart LR" in code and "#34;" in code and "#124;" in code
    safe, error = sanitize_source(code)
    assert safe == code and error is None


def test_validate_strict_diagram_keeps_spans_sources_and_page():
    raw = json.dumps({
        "items": [{"text": "先采集电压与电流序列。", "spans": ["S1-1"]}],
        "diagram": evidence_diagram(),
    }, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit(page=7)])
    assert error is None and code and "```mermaid" in answer
    assert 'N1["采集电压与电流序列 [1]"]' in code
    assert 'N1 -->|"随后 [1]"| N2' in code and 'N2 -->|"最后 [1]"| N3' in code
    assert sources[0]["page"] == 7 and "随后提取阻抗特征。" in sources[0]["excerpt"]
    assert sanitize_source(code)[1] is None


def test_diagram_node_and_edge_claims_are_independently_validated():
    bad_edge = evidence_diagram()
    bad_edge["edges"][0].pop("spans")
    raw = json.dumps({"items": [], "diagram": bad_edge}, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and error and "```mermaid" not in answer and not sources

    bad_number = evidence_diagram()
    bad_number["nodes"][0]["label"] = "虚构的采集电压与电流序列 0.999"
    raw = json.dumps({"items": [{"text": "先采集电压与电流序列。", "spans": ["S1-1"]}],
                      "diagram": bad_number}, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "数值" in error and "```mermaid" not in answer
    assert answer.startswith("先采集电压与电流序列。 [1]") and sources[0]["page"] == 3

    bad_node_span = evidence_diagram()
    bad_node_span["nodes"][0]["spans"] = ["S9-1"]
    raw = json.dumps({"items": [], "diagram": bad_node_span}, ensure_ascii=False)
    _, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "不在本轮原文" in error and not sources

    tiny = {"direction": "TD", "nodes": [dict(evidence_diagram()["nodes"][0])], "edges": []}
    raw = json.dumps({"items": [], "diagram": tiny}, ensure_ascii=False)
    _, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "至少需要两个" in error and not sources


def test_diagram_labels_normalize_newlines_and_reattach_refs():
    diagram = evidence_diagram()
    diagram["nodes"][0]["label"] = "采集电压\n与电流序列 [1]"
    diagram["edges"][0]["label"] = "随后 [2]"
    raw = json.dumps({"items": [], "diagram": diagram}, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit()])
    assert error is None and "```mermaid" in answer
    assert 'N1["采集电压 与电流序列 [1]"]' in code
    assert 'N1 -->|"随后 [1]"| N2' in code
    assert sources[0]["page"] == 3


def test_unlabeled_edge_still_shows_its_own_reference_number():
    diagram = evidence_diagram()
    diagram["edges"] = [{"from": "n1", "to": "n2", "spans": ["S1-1", "S1-2"]}]
    raw = json.dumps({"items": [], "diagram": diagram}, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit()])
    assert error is None and sources[0]["page"] == 3
    assert 'N1 -->|"[1]"| N2' in code and 'N1["采集电压与电流序列 [1]"]' in code
    assert "```mermaid" in answer


def test_diagram_nodes_and_edges_require_spans_and_edges_cover_both_endpoints():
    missing_spans = evidence_diagram()
    missing_spans["nodes"][0].pop("spans")
    missing_spans["nodes"][0].update(refs=[1], quotes=["首先采集电压与电流序列。"])
    raw = json.dumps({"items": [], "diagram": missing_spans}, ensure_ascii=False)
    _, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "spans" in error and not sources

    one_endpoint = evidence_diagram()
    one_endpoint["edges"][0]["spans"] = ["S1-2"]
    raw = json.dumps({"items": [], "diagram": one_endpoint}, ensure_ascii=False)
    _, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "两端节点" in error and not sources

    reverse = evidence_diagram()
    reverse["edges"] = [{"from": "n3", "to": "n1", "spans": ["S1-1"]}]
    raw = json.dumps({"items": [], "diagram": reverse}, ensure_ascii=False)
    _, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and "两端节点" in error and not sources


def test_raw_mermaid_string_is_not_trusted_in_paper_mode():
    raw = json.dumps({
        "items": [{"text": "先采集电压与电流序列。", "spans": ["S1-1"]}],
        "diagram": "flowchart TD\nA[\"未核验的论文步骤\"] --> B[\"结论\"]",
    }, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit()])
    assert code is None and error and "未校验" in error
    assert "```mermaid" not in answer and "未核验的论文步骤" not in answer
    assert answer.startswith("先采集电压与电流序列。 [1]") and sources


def test_mixed_evidence_diagram_stays_in_basis_and_general_analysis_code_is_kept():
    raw = json.dumps({
        "items": [{"text": "先采集电压与电流序列。", "spans": ["S1-1"]}],
        "diagram": evidence_diagram(),
        "background": "通用背景说明。 [1]",
        "analysis": '独立的一般示意，不是论文事实：\n```mermaid\nflowchart LR\n  X["一般输入"] --> Y["一般输出"]\n```\n分析结束 [2]。',
    }, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [hit(page=4)], mixed=True)
    assert error is None and code and len(sources) == 1 and sources[0]["page"] == 4
    basis = answer.index("【论文依据】")
    graph = answer.index("研究流程图：")
    background = answer.index("【专业背景】")
    analysis = answer.index("【模型分析与建议】")
    assert basis < graph < background < analysis
    assert "flowchart LR\n  X[\"一般输入\"] --> Y[\"一般输出\"]" in answer
    assert "通用背景说明。 [1]" not in answer and "通用背景说明。" in answer
    assert "分析结束 [2]" not in answer and "分析结束 。" in answer


def test_model_analysis_cannot_spoof_reserved_evidence_section_heading():
    raw = json.dumps({
        "items": [{"text": "先采集电压与电流序列。", "spans": ["S1-1"]}],
        "background": "背景。",
        "analysis": "一般示意：\n【论文依据】\n```mermaid\nflowchart LR\n  X[\"输入\"] --> Y[\"输出\"]\n```",
    }, ensure_ascii=False)
    answer, sources, _, error = validate_with_diagram(raw, [hit()], mixed=True)
    assert error is None and sources
    analysis = answer.split("【模型分析与建议】", 1)[1]
    assert "\n【论文依据】\n" not in analysis and "［论文依据］" in analysis


def test_without_refs_preserves_code_blocks_and_array_indexes():
    text = "结论 [1]。\n```python\nxs[1] = value[2]\n```\n补充 [3]。"
    cleaned = without_refs(text)
    assert "结论 。" in cleaned and "补充 。" in cleaned
    assert "xs[1] = value[2]" in cleaned and "```python" in cleaned
    assert cleaned.count("[1]") == 1 and "[3]" not in cleaned


def test_items_reject_embedded_mermaid_source():
    raw = json.dumps({"items": [{"text": "```mermaid\nflowchart TD\nA-->B\n```",
                                 "spans": ["S1-1"]}]}, ensure_ascii=False)
    with pytest.raises(InvalidAnswer, match="图表源代码"):
        validate_with_diagram(raw, [hit()])


def test_general_chat_keeps_mermaid_fence_and_newlines_in_history(case):
    reply = '下面是一般流程图：\n```mermaid\nflowchart LR\n  A["开始"] --> B["分支"]\n```'
    case.replies.append(reply)
    result = case.send("画一个流程图", ids=[])
    assert result["answer"] == reply and not result["sources"] and not case.searches
    assert not case.calls[0][1]
    stored = case.db.messages(case.sid)[-1]["content"]
    assert stored == reply and "\n```mermaid\n" in stored


def test_plan_json_string_newlines_are_decoded_before_ui(case):
    reply = ('{"intent":"chat","answer":"说明\\n```mermaid\\nflowchart TD\\n'
             '  A[\\"开始\\"] --> B[\\"结束\\"]\\n```"}')
    case.replies.append(reply)
    intent, answer = llm_client.plan_or_answer(case.cfg, "解释一下", [])
    assert intent == Intent.CHAT
    assert answer.count("\n") == 4 and "```mermaid\nflowchart TD" in answer


def test_intent_routes_general_and_paper_diagram_requests(case):
    assert classify("画一个流程图", [], selected=True) == Intent.CHAT
    assert classify("把这篇论文的研究流程画成流程图", [], selected=True, strict=True) == Intent.FACT
    assert classify("把这篇论文的研究流程画成流程图", [], selected=True) == Intent.MIXED
    for question in ("将论文方法画成流程图", "把这项工作的流程画成图"):
        assert classify(question, [], selected=True, strict=True) == Intent.FACT
        assert classify(question, [], selected=True) == Intent.MIXED


def test_strict_pipeline_draws_verified_paper_flow(case):
    case.replies.append(full(FLOW_TEXT, FLOW_SPANS, diagram=evidence_diagram()))
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert result["mode"].startswith("原文核实") and len(case.calls) == 1
    assert result["answer"] == FLOW_TEXT and "```mermaid" not in result["answer"]
    assert result["diagram"].startswith("```mermaid\nflowchart TD\n") and result["diagram"].endswith("\n```")
    assert 'N2 -->|"最后 [1]"| N3' in result["diagram"] and result["diagram_error"] == ""
    assert result["citations"] == [{"refs": [1], "spans": list(FLOW_SPANS)}]
    assert result["sources"][0]["page"] == 3
    assert case.calls[0][1] is True
    assert case.searches[0][0] == "把这篇论文的研究流程画成流程图"
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == FLOW_TEXT and stored["diagram"] == result["diagram"]
    assert stored["diagram_error"] == ""


@pytest.mark.parametrize("question", ["将论文方法画成流程图", "把这项工作的流程画成图"])
@pytest.mark.parametrize("strict", [True, False])
def test_paper_diagram_wording_never_bypasses_evidence(case, question, strict):
    answer = FLOW_TEXT if strict else mixed(FLOW_TEXT, "可以考虑消融实验来验证各步骤的作用。")
    case.replies.append(full(answer, FLOW_SPANS, diagram=evidence_diagram()))
    result = case.send(question, strict=strict)
    assert len(case.calls) == 1 and case.searches and result["sources"]
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["sources"][0]["page"] == 3
    assert result["mode"].startswith("原文核实" if strict else "综合分析")


def test_mixed_pipeline_draws_verified_flow_and_keeps_independent_analysis(case):
    answer = mixed(FLOW_TEXT, "独立分析：可以考虑消融实验，而不是冒充论文结论。", "通用降维背景。")
    case.replies.append(full(answer, FLOW_SPANS, diagram=evidence_diagram()))
    question = "把这篇论文的研究流程画成流程图，并分析这样设计的理由。"
    result = case.send(question)
    assert result["mode"].startswith("综合分析") and result["answer"] == answer
    assert "独立分析" in answer and result["sources"][0]["page"] == 3
    # 流程图是独立附件：不插入正文；分栏顺序由模型原样决定。
    assert "```mermaid" not in answer and "研究流程图：" not in answer
    assert answer.index("【论文依据】") < answer.index("【专业背景】") < answer.index("【模型分析与建议】")
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    payload = json.loads(case.calls[0][0][-1]["content"])
    assert payload["question"] == question and payload["evidence"][0]["page"] == 3
    assert payload["diagram_required"] is True
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == answer and stored["diagram"] == result["diagram"]


@pytest.mark.parametrize("strict", [True, False])
def test_follow_up_paper_diagram_uses_retrieval_history_and_strict_or_mixed(case, strict):
    first = "先采集电压与电流序列。 [1]"
    case.replies.append(full(first, "S1-1"))
    case.send("这篇论文的研究流程是什么？", strict=strict)
    assert case.db.messages(case.sid)[-1]["content"] == first
    answer = FLOW_TEXT if strict else mixed(FLOW_TEXT, "可以考虑消融实验来验证各步骤的作用。")
    case.replies.append(full(answer, FLOW_SPANS, diagram=evidence_diagram()))
    result = case.send("把它画成流程图", strict=strict)
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    assert result["sources"][0]["page"] == 3 and "```mermaid" not in result["answer"]
    assert "这篇论文的研究流程是什么" in case.searches[-1][0]
    payload = json.loads(case.calls[-1][0][-1]["content"])
    assert any("先采集电压与电流序列" in row["content"] for row in payload["history"])
    assert result["mode"].startswith("原文核实" if strict else "综合分析")


def test_no_evidence_never_fabricates_a_paper_flow(case):
    case.hits.clear()
    strict = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert "不能为论文绘制流程图" in strict["answer"] and "```mermaid" not in strict["answer"]
    assert not strict["sources"] and not case.calls

    answer = mixed("没有可核实的原文证据，不能为论文绘制流程图。", "独立分析可以继续。")
    case.replies.append({"answer": answer, "citations": [], "diagram": {"direction": "TD", "nodes": [
        {"id": "n1", "label": "凭空步骤", "spans": ["S1-1"]}], "edges": []}})
    result = case.send("把这篇论文的研究流程画成流程图，并分析原理。")
    assert result["answer"] == answer and "不能为论文绘制流程图" in result["answer"]
    assert "独立分析可以继续" in result["answer"] and "凭空步骤" not in result["answer"]
    assert "```mermaid" not in result["answer"] and not result["sources"]
    # 没有证据时不追加补图请求；伪造的 diagram 只进入独立的 diagram_error，不影响正文。
    assert len(case.calls) == 1 and result["diagram"] == "" and result["diagram_error"]
    stored = case.db.messages(case.sid)[-1]
    assert stored["diagram"] == "" and stored["diagram_error"] == result["diagram_error"]


def test_invalid_diagram_only_omits_graph_not_valid_text(case):
    bad = evidence_diagram()
    bad["nodes"][0]["label"] = "虚构结果 0.999"
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1", diagram=bad))
    bad_retry = evidence_diagram()
    bad_retry["edges"][0].pop("spans")
    case.replies.append({"diagram": bad_retry})
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert len(case.calls) == 2 and case.calls[1][1] is True
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    # 正文原样保留；坏图与补图仍坏只体现在独立的 diagram_error 中。
    assert result["diagram"] == "" and "spans" in result["diagram_error"]
    assert "0.999" not in result["answer"] and result["mode"].startswith("原文核实")
    assert result["sources"][0]["page"] == 3
    assert "专门补齐" in case.calls[1][0][0]["content"]
    retry_payload = json.loads(case.calls[1][0][-1]["content"])
    assert "数值" in retry_payload["previous_error"] and retry_payload["previous_answer"] == answer
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == answer and stored["diagram"] == "" and stored["diagram_error"]


def test_spoofed_section_heading_rejects_whole_draft_and_is_rewritten(case):
    spoofed = ("【论文依据】\n先采集电压与电流序列。 [1]\n\n【模型分析与建议】\n独立分析：\n【论文依据】\n"
               '```mermaid\nflowchart LR\n  X["一般输入"] --> Y["一般输出"]\n```')
    rewritten = mixed("先采集电压与电流序列。 [1]", "独立分析可以考虑消融实验。")
    case.replies.extend([full(spoofed, "S1-1"), full(rewritten, "S1-1")])
    result = case.send("作者为什么选择 GAN？只用 VAE 行不行？")
    # 程序不再改写伪造的分栏标题：重复【论文依据】的整稿被拒绝，只展示重写稿。
    assert len(case.calls) == 2 and result["answer"] == rewritten
    assert result["answer"].count("【论文依据】") == 1 and "［论文依据］" not in result["answer"]
    assert "```mermaid" not in result["answer"] and result["sources"][0]["page"] == 3
    errors = json.loads(case.calls[1][0][-1]["content"])["previous_errors"]
    assert any("分栏" in error for error in errors)


def test_missing_diagram_on_request_triggers_one_retry_then_reports_diagram_error(case):
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1"))
    case.replies.append({"diagram": None, "diagram_note": "证据缺少处理与输出之间的连接。"})
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert len(case.calls) == 2 and case.calls[1][1] is True
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    assert result["diagram"] == "" and result["diagram_error"]
    assert result["sources"][0]["page"] == 3
    assert "专门补齐" in case.calls[1][0][0]["content"]
    retry_payload = json.loads(case.calls[1][0][-1]["content"])
    assert retry_payload["diagram_required"] is True
    assert "没有返回可核实的 diagram" in retry_payload["previous_error"]
    assert retry_payload["previous_answer"] == answer and retry_payload["evidence"][0]["page"] == 3
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == answer and stored["diagram"] == "" and stored["diagram_error"]


def test_raw_diagram_string_pipeline_keeps_text_but_omits_graph(case):
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1", diagram='flowchart TD\nA["未核验的论文步骤"] --> B["结论"]'))
    case.replies.append({"diagram": 'flowchart TD\nA["仍未核验"] --> B["结论"]'})
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert len(case.calls) == 2
    assert result["answer"] == answer and result["diagram"] == ""
    assert "未校验" in result["diagram_error"] and "```mermaid" not in result["answer"]
    assert "未核验的论文步骤" not in result["answer"] and result["sources"][0]["page"] == 3


def test_diagram_attachment_is_sanitized_mermaid_with_citations(case):
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1", diagram=evidence_diagram()))
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    match = re.search(r"```mermaid\n(.*?)\n```", result["diagram"], re.S)
    assert match and sanitize_source(match[1])[1] is None
    assert match[1].startswith("flowchart TD") and 'N1["采集电压与电流序列 [1]"]' in match[1]
    assert result["mode"].startswith("原文核实") and result["sources"][0]["page"] == 3
    assert result["answer"] == answer and "```mermaid" not in result["answer"]


def test_reported_missing_diagram_is_retried_once_and_keeps_valid_text(case):
    """复现真实遗漏：首答只有完整 answer 无 diagram，补图后应给出独立 Mermaid 附件与页码。"""
    answer = "先采集电压与电流序列。 [1]\n\n随后提取阻抗特征。 [1]"
    case.replies.append(full(answer, "S1-1", "S1-2"))
    case.replies.append({"diagram": evidence_diagram()})
    result = case.send("画这个论文的流程图", strict=True)
    assert len(case.calls) == 2
    assert case.calls[1][1] is True
    assert result["mode"].startswith("原文核实")
    assert result["answer"] == answer
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    assert 'N1["采集电压与电流序列 [1]"]' in result["diagram"]
    assert result["sources"][0]["page"] == 3
    assert "待补" not in answer and "```mermaid" not in answer

    retry_system = case.calls[1][0][0]["content"]
    retry_payload = json.loads(case.calls[1][0][-1]["content"])
    assert "专门补齐" in retry_system and "只生成 diagram" in retry_system
    assert retry_payload["diagram_required"] is True
    assert "没有返回可核实的 diagram" in retry_payload["previous_error"]
    assert retry_payload["previous_answer"] == answer
    assert retry_payload["evidence"][0]["page"] == 3


def test_invalid_diagram_is_repaired_by_one_structured_retry(case):
    bad = evidence_diagram()
    bad["nodes"][0]["spans"] = ["S9-1"]
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1", diagram=bad))
    case.replies.append({"diagram": evidence_diagram()})
    result = case.send("把这篇论文的研究流程画成流程图", strict=True)
    assert len(case.calls) == 2 and "```mermaid" in result["diagram"] and result["diagram_error"] == ""
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    retry_payload = json.loads(case.calls[1][0][-1]["content"])
    assert "不在本轮原文" in retry_payload["previous_error"]
    assert result["sources"][0]["page"] == 3


def test_retry_service_failure_keeps_first_valid_text_without_looping(case, monkeypatch):
    answer = "先采集电压与电流序列。 [1]"
    case.replies.append(full(answer, "S1-1"))

    def unavailable(*args, **kwargs):
        raise ModelUnavailable("模拟补给构图服务不可用")

    monkeypatch.setattr(llm_client, "generate_full_answer_diagram", unavailable)
    result = case.send("画这个论文的流程图", strict=True)
    assert len(case.calls) == 1
    assert result["answer"] == answer and result["diagram"] == ""
    assert "补充构图请求失败" in result["diagram_error"] and "```mermaid" not in result["answer"]
    assert result["mode"].startswith("原文核实")
    assert result["sources"][0]["page"] == 3


def test_diagram_prompt_makes_diagram_primary_with_complete_example():
    msgs = prompts.messages("画这个论文的流程图", [], [hit()], False)
    system = msgs[0]["content"]
    payload = json.loads(msgs[1]["content"])
    assert "论文流程图是主要交付物" in system
    assert '"diagram": {' in system and '"nodes": [' in system and '"edges": [' in system
    assert system.index('"diagram": {') < system.index('"items": [')
    assert "至少 2 个节点和 1 条关系边" in system
    assert "diagram_note" in system and "缺少输入、处理、输出或连接" in system
    assert "nodes:[6]" not in system and "edges:[9]" not in system
    assert "单节点" not in system
    assert '"id":"n2"' in system and '"id": "n2"' in system
    assert payload["diagram_required"] is True

    ordinary = prompts.messages("作者为什么选择这个方法？", [], [hit()], False, mixed=True)
    assert "论文流程图是主要交付物" not in ordinary[0]["content"]
    assert "diagram_required" not in json.loads(ordinary[1]["content"])


def test_retry_prompt_contains_specific_error_and_validated_facts(case):
    msgs = prompts.diagram_retry_messages(
        "画这个论文的流程图", [], [hit()], False, mixed=False,
        previous_error="论文流程图连线 spans 必须同时覆盖两端节点的证据。",
        previous_text="先采集电压与电流序列。 [1]")
    system = msgs[0]["content"]
    payload = json.loads(msgs[1]["content"])
    assert "专门补齐论文流程图" in system and "previous_error" in system
    assert payload["previous_error"].startswith("论文流程图连线 spans")
    assert payload["validated_text"] == "先采集电压与电流序列。 [1]"
    assert payload["diagram_required"] is True and payload["evidence"][0]["page"] == 3


def test_partial_recovery_keeps_supported_subgraph_and_merges_only_valid_citations():
    raw = json.dumps({
        "items": [{"text": "第一步采集数据。", "spans": ["S1-1"]}],
        "diagram": partial_candidate(),
    }, ensure_ascii=False)
    answer, sources, code, error = validate_with_diagram(raw, [partial_hit(page=5)])
    assert code is None and "两端节点" in error and "```mermaid" not in answer
    recovered = recover_partial_diagram(raw, [partial_hit(page=5)])
    assert recovered
    partial_code, partial_sources, info = recovered
    assert info == {"invalid_edges": 1, "removed_edges": 1, "removed_nodes": 0,
                    "kept_nodes": 5, "kept_edges": 4}
    assert "直接跳过" not in partial_code
    assert 'N1 -->|"随后 [1]"| N2' in partial_code
    assert 'N4 -->|"最后 [1]"| N5' in partial_code
    assert partial_code.count(" -->") == 4
    assert partial_sources[0]["page"] == 5 and len(partial_sources) == 1


def test_partial_diagram_is_not_auto_recovered_into_answer_and_model_retry_must_supply_graph(case):
    case.hits[:] = [partial_hit(page=6)]
    answer = "第一步采集数据。 [1]"
    case.replies.append(full(answer, "S1-1", diagram=partial_candidate(disconnect=True)))
    reduced = partial_candidate()
    reduced["nodes"], reduced["edges"] = reduced["nodes"][:4], reduced["edges"][:3]
    case.replies.append({"diagram": reduced})
    result = case.send("画这个论文的流程图", strict=True)
    assert len(case.calls) == 2
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    # 程序不再自动恢复局部子图拼进正文；图只能来自模型补图请求并通过严格校验。
    assert "局部流程图" not in result["answer"] and "已省略" not in result["answer"]
    assert "spans" not in result["answer"].lower() and "未自动补充" not in result["answer"]
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    match = re.search(r"```mermaid\n(.*?)\n```", result["diagram"], re.S)
    assert match and match[1].count(" -->") == 3
    assert "输出预测结果" not in match[1] and "N5" not in match[1]
    assert "直接跳过" not in match[1]
    assert result["sources"][0]["page"] == 6
    assert "第五步输出预测结果。" not in result["sources"][0]["excerpt"]


def test_partial_recovery_rejects_invalid_node_bad_edge_ratio_or_disconnected_pieces():
    bad_node = partial_candidate()
    bad_node["nodes"][0]["label"] = "虚构结果 0.999"
    raw = json.dumps({"items": [], "diagram": bad_node}, ensure_ascii=False)
    assert recover_partial_diagram(raw, [partial_hit()]) is None

    bad_span = partial_candidate()
    bad_span["nodes"][1]["spans"] = ["S9-1"]
    raw = json.dumps({"items": [], "diagram": bad_span}, ensure_ascii=False)
    assert recover_partial_diagram(raw, [partial_hit()]) is None

    too_many_bad = partial_candidate(disconnect=True)
    too_many_bad["edges"][1]["spans"] = ["S1-3"]
    raw = json.dumps({"items": [], "diagram": too_many_bad}, ensure_ascii=False)
    assert recover_partial_diagram(raw, [partial_hit()]) is None

    disconnected = {
        "direction": "TD",
        "nodes": partial_candidate()["nodes"][:4],
        "edges": [
            {"from": "n1", "to": "n2", "spans": ["S1-1", "S1-2"]},
            {"from": "n3", "to": "n4", "spans": ["S1-3", "S1-4"]},
            {"from": "n4", "to": "n1", "spans": ["S1-1"]},
        ],
    }
    raw = json.dumps({"items": [], "diagram": disconnected}, ensure_ascii=False)
    assert recover_partial_diagram(raw, [partial_hit()]) is None


def test_partial_recovery_keeps_original_implicit_node_ids_when_first_node_is_removed():
    nodes = [
        {"label": "采集数据", "spans": ["S1-1"]},
        {"label": "清洗数据", "spans": ["S1-2"]},
        {"label": "提取特征", "spans": ["S1-3"]},
        {"label": "训练分类器", "spans": ["S1-4"]},
    ]
    edges = [
        {"from": "2", "to": "3", "spans": ["S1-2", "S1-3"]},
        {"from": "3", "to": "4", "spans": ["S1-3", "S1-4"]},
        {"from": "2", "to": "4", "label": "汇总", "spans": ["S1-2", "S1-4"]},
        {"from": "1", "to": "2", "label": "直接跳过", "spans": ["S1-2"]},
    ]
    raw = json.dumps({
        "items": [], "diagram": {"direction": "TD", "nodes": nodes, "edges": edges},
    }, ensure_ascii=False)
    recovered = recover_partial_diagram(raw, [partial_hit()])
    assert recovered
    code, _, info = recovered
    assert info == {"invalid_edges": 1, "removed_edges": 1, "removed_nodes": 1,
                    "kept_nodes": 3, "kept_edges": 3}
    assert "采集数据" not in code and "直接跳过" not in code
    assert 'N1["清洗数据 [1]"]' in code and 'N3["训练分类器 [1]"]' in code


@pytest.mark.parametrize(("question", "strict"), [
    ("画这个论文的流程图", True),
    ("画这个论文的流程图，并分析原理", False),
])
def test_invalid_draft_is_rewritten_even_if_its_diagram_was_valid(case, question, strict):
    # 旧 items/数值数组不是合法 answer：即使同一稿里的 diagram 合法，整稿也被拒绝并重写。
    case.replies.append({"items": [6], "nodes": [6], "edges": [9], "diagram": evidence_diagram()})
    answer = FLOW_TEXT if strict else mixed(FLOW_TEXT, "可以考虑消融实验来验证各步骤的作用。")
    case.replies.append(full(answer, FLOW_SPANS, diagram=evidence_diagram()))
    result = case.send(question, strict=strict)
    assert len(case.calls) == 2 and case.calls[1][1] is True
    assert result["sources"] and result["sources"][0]["page"] == 3
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    assert result["answer"] == answer and "```mermaid" not in result["answer"]
    payload = json.loads(case.calls[1][0][-1]["content"])
    assert payload["diagram_required"] is True and payload["previous_errors"]
    assert result["mode"].startswith("原文核实" if strict else "综合分析")


def test_non_json_first_draft_is_rewritten_with_errors_and_never_returns_local_excerpt(case):
    case.replies.extend(["not valid json", full(FLOW_TEXT, FLOW_SPANS, diagram=evidence_diagram())])
    result = case.send("画这个论文的流程图", strict=True)
    assert len(case.calls) == 2
    assert result["diagram"].startswith("```mermaid\nflowchart TD") and result["diagram_error"] == ""
    assert result["sources"][0]["page"] == 3 and result["answer"] == FLOW_TEXT
    assert "本地检索原文" not in result["answer"] and "```mermaid" not in result["answer"]
    # 非 JSON 首稿触发的是带错误清单的整稿重写，而不是单独补图。
    system, user = case.calls[1][0]
    assert "整稿重写" in system["content"]
    payload = json.loads(user["content"])
    assert "格式无法核验" in "".join(payload["previous_errors"]) and payload["diagram_required"] is True


def test_diagram_only_rewrite_is_not_a_valid_answer_and_no_diagram_retry_follows(case):
    case.replies.extend([
        {"items": [6], "nodes": [6], "edges": [9]},
        {"diagram": evidence_diagram()},
    ])
    result = case.send("画这个论文的流程图", strict=True)
    assert len(case.calls) == 2
    assert result["mode"] == "回答未完成" and not result["sources"]
    assert result["answer"].startswith("模型回答未通过原文校验，未展示未通过稿。") and "未展示流程图。" in result["answer"]
    assert result.get("diagram", "") == "" and "```mermaid" not in result["answer"]
    assert "本地检索原文" not in result["answer"] and "本地摘录" not in result["answer"]
    payload = json.loads(case.calls[1][0][-1]["content"])
    assert "answer" in "".join(payload["previous_errors"]) and "diagram" not in "".join(payload["previous_errors"])


@pytest.mark.parametrize("strict", [True, False])
def test_two_invalid_drafts_give_independent_notice_without_local_excerpt_or_extra_api(case, strict):
    bad = {"items": [6], "nodes": [6], "edges": [9],
           "diagram": {"direction": "TD", "nodes": [6], "edges": [9]}}
    case.replies.extend([bad, bad])
    result = case.send("画这个论文的流程图，并分析原理", strict=strict)
    assert len(case.calls) == 2
    assert result["mode"] == "回答未完成" and not result["sources"]
    assert result["answer"].startswith("模型回答未通过原文校验，未展示未通过稿。")
    assert "未展示流程图。" in result["answer"] and "```mermaid" not in result["answer"]
    assert "本地检索原文" not in result["answer"] and "本地摘录" not in result["answer"]
    assert "独立分析" not in result["answer"] and result.get("diagram", "") == ""
    stored = case.db.messages(case.sid)[-1]
    assert stored["mode"] == "回答未完成" and stored["diagram"] == "" and stored["diagram_error"] == ""
