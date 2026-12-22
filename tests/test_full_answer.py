"""完整 answer + citations 校验器的全合成测试。"""
import json

import pytest

from src.citation import InvalidAnswer
from src.full_answer import validate_full_answer


_MISSING = object()


def _source(number, excerpt, filename=None):
    return {
        "number": number,
        "paper_id": f"paper-{number}",
        "filename": filename or f"synthetic-{number}.pdf",
        "page": number,
        "chunk_id": f"paper-{number}:0",
        "excerpt": excerpt,
        "metadata": {"synthetic": True},
    }


def _sources():
    return [
        _source(1, "模型使用 3×4 矩阵。准确率为 80%。特征提前 2 次循环。"),
        _source(2, "The accuracy is 90.5 percent. The method uses a 2×3 matrix.",
                "english.pdf"),
        _source(3, "其他结果达到 99%。"),
    ]


def _raw(answer, citations, **extra):
    payload = {"answer": answer, "citations": citations}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _citation(spans, refs=_MISSING):
    item = {"spans": spans}
    if refs is not _MISSING:
        item["refs"] = refs
    return item


def test_chinese_answer_is_character_exact_and_sources_keep_metadata():
    answer = " \t中文：矩阵为 3×4，准确率为 80%！英文：90.5 percent。[1，2] \n\n "
    original = _sources()
    result = validate_full_answer(
        _raw(answer, [_citation(["S1-1", "S1-2", "S2-1"], [2, 1])]),
        original,
    )
    assert result["answer"] == answer
    assert result["citations"] == [{
        "refs": [1, 2],
        "spans": ["S1-1", "S1-2", "S2-1"],
    }]
    assert [source["number"] for source in result["sources"]] == [1, 2]
    assert result["sources"][0]["excerpt"] == "模型使用 3×4 矩阵。\n…\n准确率为 80%。"
    assert result["sources"][0]["metadata"] == {"synthetic": True}
    assert result["sources"][0]["filename"] == "synthetic-1.pdf"
    assert original[0]["excerpt"].startswith("模型使用")
    assert result["diagram"] is None and result["diagram_error"] is None


def test_english_answer_preserves_blank_lines_and_custom_whitespace():
    answer = "Accuracy: 90.5 percent.[2]\n\n\tShape: 2×3.  [2]\n\n"
    result = validate_full_answer(
        _raw(answer, [_citation(["S2-1"]), _citation(["S2-2"])]), _sources()
    )
    assert result["answer"] == answer
    assert result["citations"][0]["refs"] == [2]


def test_multiple_groups_keep_body_order_refs_order_and_source_snapshot_order():
    answer = "英文为 90.5%。[2]\n中文为 80%，矩阵为 3×4。[2、1]"
    result = validate_full_answer(_raw(answer, [
        _citation(["S2-1"]),
        _citation(["S2-1", "S1-2", "S1-1"], [1, 2]),
    ]), _sources())
    assert [item["refs"] for item in result["citations"]] == [[2], [2, 1]]
    assert result["citations"][1]["spans"] == ["S2-1", "S1-2", "S1-1"]
    assert [source["number"] for source in result["sources"]] == [1, 2]
    assert result["sources"][0]["excerpt"] == "准确率为 80%。\n…\n模型使用 3×4 矩阵。"


@pytest.mark.parametrize("separator", [",", "，", "、"])
def test_supported_citation_separators_and_optional_refs(separator):
    answer = f"准确率分别为 80% 和 90.5%。[1{separator} 2]"
    result = validate_full_answer(_raw(answer, [
        _citation(["S1-2", "S2-1"], [2, 1])
    ]), _sources())
    assert result["answer"] == answer
    assert result["citations"][0]["refs"] == [1, 2]


def test_inline_and_fenced_code_citation_like_text_is_not_a_body_group():
    no_evidence = "数组 `[1]` 与\n```python\nx = [1-2]\n```\n均只是代码。"
    result = validate_full_answer(_raw(no_evidence, []), [])
    assert result["answer"] == no_evidence

    answer = "`[9]` 准确率为 80%。[1]"
    result = validate_full_answer(
        _raw(answer, [_citation(["S1-2"])]), _sources()
    )
    assert result["citations"] == [{"refs": [1], "spans": ["S1-2"]}]
    assert result["answer"] == answer


@pytest.mark.parametrize(("answer", "citations", "message"), [
    ("准确率为 80%。[1]", [], "引用组数量不一致"),
    ("准确率为 80%。", [_citation(["S1-2"])], "引用组数量不一致"),
    ("准确率为 80%。[1] 未覆盖尾部", [_citation(["S1-2"])], "未被引用覆盖"),
    ("[1]", [_citation(["S1-2"])], "segment 不能为空"),
    ("准确率为 80%。[1][1]",
     [_citation(["S1-2"]), _citation(["S1-2"])], "segment 不能为空"),
    ("准确率为 80%。", [], "至少需要一个引用组"),
])
def test_group_count_coverage_and_empty_segment_errors(answer, citations, message):
    with pytest.raises(InvalidAnswer, match=message):
        validate_full_answer(_raw(answer, citations), _sources())


@pytest.mark.parametrize("marker", ["[1-2]", "[1,]", "[0]", "[-1]", "[1 2]", "[1.2]", "[1,\n]"])
def test_malformed_numeric_citation_markers_are_rejected(marker):
    with pytest.raises(InvalidAnswer, match="格式错误"):
        validate_full_answer(_raw(f"准确率为 80%。{marker}", []), _sources())


def test_nonexistent_body_ref_is_rejected():
    with pytest.raises(InvalidAnswer, match="不存在的引用编号"):
        validate_full_answer(
            _raw("准确率为 80%。[9]", [_citation(["S1-2"])]), _sources()
        )


def test_fake_span_from_another_source_is_rejected():
    with pytest.raises(InvalidAnswer, match="张冠李戴"):
        validate_full_answer(
            _raw("准确率为 80%。[1]", [_citation(["S2-1"])]), _sources()
        )


def test_every_ref_in_group_must_have_its_own_span():
    with pytest.raises(InvalidAnswer, match="每个编号"):
        validate_full_answer(_raw(
            "准确率分别为 80% 和 90.5%。[1,2]", [_citation(["S1-2"])]
        ), _sources())


def test_unknown_span_is_rejected():
    with pytest.raises(InvalidAnswer, match="不存在的 S"):
        validate_full_answer(
            _raw("准确率为 80%。[1]", [_citation(["S1-99"])]), _sources()
        )


@pytest.mark.parametrize("refs", [[2], [9], "1", [True], None])
def test_explicit_refs_must_be_valid_and_match_group_set(refs):
    with pytest.raises(InvalidAnswer):
        validate_full_answer(
            _raw("准确率为 80%。[1]", [_citation(["S1-2"], refs)]), _sources()
        )


@pytest.mark.parametrize("item", [None, {}, {"spans": []}, {"spans": "S1-2"}])
def test_citation_item_and_spans_schema(item):
    with pytest.raises(InvalidAnswer):
        validate_full_answer(_raw("准确率为 80%。[1]", [item]), _sources())


def test_percentage_not_in_current_group_evidence_is_rejected():
    with pytest.raises(InvalidAnswer, match="百分比"):
        validate_full_answer(
            _raw("准确率为 81%。[1]", [_citation(["S1-2"])]), _sources()
        )


def test_shape_not_in_current_group_evidence_is_rejected():
    with pytest.raises(InvalidAnswer, match="矩阵维度"):
        validate_full_answer(
            _raw("矩阵为 3×5。[1]", [_citation(["S1-1"])]), _sources()
        )


def test_independent_integer_quantity_must_match_and_post_group_period_is_kept():
    source = [_source(1, "输入由40个频率点构成，健康因子有8个。")]
    answer = "输入由40个频率点构成[1]。"
    result = validate_full_answer(_raw(answer, [_citation(["S1-1"])]), source)
    assert result["answer"] == answer
    with pytest.raises(InvalidAnswer, match="整数或数量"):
        validate_full_answer(
            _raw("输入由50个频率点构成。[1]", [_citation(["S1-1"])]), source
        )
    with pytest.raises(InvalidAnswer, match="整数或数量"):
        validate_full_answer(
            _raw("健康因子有9个。[1]", [_citation(["S1-1"])]), source
        )
    with pytest.raises(InvalidAnswer, match="整数或数量"):
        validate_full_answer(
            _raw("50个频率点。[1]", [_citation(["S1-1"])]), source
        )


def test_quantity_parser_does_not_reject_variables_models_shapes_or_list_numbers():
    source = [_source(1, "模型使用 X1、S2 和 2D。矩阵为 40×3。数据采集于 2024-05-06。")]
    answer = "1. 使用 X1、S2 和 2D。[1]\n\n（1）矩阵为 40×3。[1]\n\n数据采集于 2024-05-06。[1]"
    result = validate_full_answer(_raw(answer, [
        _citation(["S1-1"]), _citation(["S1-2"]), _citation(["S1-3"])
    ]), source)
    assert result["answer"] == answer


def test_non_mixed_uncited_fact_paragraph_cannot_be_absorbed_by_next_group():
    source = [_source(1, "输入由40个频率点构成，健康因子有8个。")]
    answer = "输入由40个频率点构成。\n\n健康因子有8个。[1]"
    with pytest.raises(InvalidAnswer, match="每个非空正文段落"):
        validate_full_answer(_raw(answer, [_citation(["S1-1"])]), source)


def test_only_punctuation_between_groups_does_not_count_as_a_new_segment():
    with pytest.raises(InvalidAnswer, match="segment 不能为空"):
        validate_full_answer(_raw("准确率为 80%。[1]。 [1]", [
            _citation(["S1-2"]), _citation(["S1-2"])
        ]), _sources())


def test_numbers_cannot_be_borrowed_from_another_groups_evidence():
    answer = "英文为 90.5%。[1]\n中文为 80%。[2]"
    with pytest.raises(InvalidAnswer, match="第 1 个引用组"):
        validate_full_answer(_raw(answer, [
            _citation(["S1-2"]), _citation(["S2-1"])
        ]), _sources())


def test_relative_cycle_is_allowed_but_cannot_be_rewritten_as_absolute():
    source = [_source(1, "特征提前 2 次循环。")]
    answer = "特征提前 2 次循环。[1]"
    result = validate_full_answer(_raw(answer, [_citation(["S1-1"])]), source)
    assert result["answer"] == answer
    with pytest.raises(InvalidAnswer, match="相对循环"):
        validate_full_answer(
            _raw("在第 2 次循环使用特征。[1]", [_citation(["S1-1"])]), source
        )


def test_absolute_cycle_is_allowed_when_directly_supported():
    source = [_source(1, "在第 2 次循环使用特征。")]
    answer = "在第 2 次循环使用特征。[1]"
    result = validate_full_answer(_raw(answer, [_citation(["S1-1"])]), source)
    assert result["answer"] == answer


def test_table_percentage_uses_existing_table_rule():
    source = [_source(1, "method / % train test\n0.7 1 2")]
    answer = "method 的训练占比为 0.7%。[1]"
    result = validate_full_answer(_raw(answer, [_citation(["S1-1"])]), source)
    assert result["answer"] == answer
    with pytest.raises(InvalidAnswer, match="百分比"):
        validate_full_answer(
            _raw("method 的训练占比为 0.8%。[1]", [_citation(["S1-1"])]), source
        )


def _mixed_raw(answer, citations=None):
    if citations is None:
        citations = [_citation(["S1-2"])]
    return _raw(answer, citations)


def test_mixed_answer_with_background_and_analysis_is_character_exact():
    answer = (
        "\n【论文依据】\n准确率为 80%。[1]。\n\n"
        "【专业背景】\n合成背景，不含引用。\n\n"
        "【模型分析与建议】\n建议继续观察。\n"
    )
    result = validate_full_answer(_mixed_raw(answer), _sources(), mixed=True)
    assert result["answer"] == answer
    assert result["citations"][0]["spans"] == ["S1-2"]


def test_mixed_background_may_be_at_end_and_each_basis_paragraph_is_checked():
    answer = (
        "【论文依据】\n准确率为 80%。[1]\n\n矩阵为 3×4。[1]\n"
        "【模型分析与建议】\n合成建议。\n"
        "【专业背景】\n文末背景。"
    )
    result = validate_full_answer(_raw(answer, [
        _citation(["S1-2"]), _citation(["S1-1"])
    ]), _sources(), mixed=True)
    assert result["answer"] == answer
    assert len(result["citations"]) == 2


def test_mixed_paragraph_without_its_own_citation_is_rejected():
    answer = (
        "【论文依据】\n没有引用的矩阵段落。\n\n准确率为 80%。[1]\n"
        "【模型分析与建议】\n合成建议。"
    )
    with pytest.raises(InvalidAnswer, match="每个非空正文段落"):
        validate_full_answer(_mixed_raw(answer), _sources(), mixed=True)


@pytest.mark.parametrize("answer", [
    "准确率为 80%。[1]",
    "【专业背景】\n背景。\n【论文依据】\n准确率为 80%。[1]\n【模型分析与建议】\n建议。",
    "未标记文字\n【论文依据】\n准确率为 80%。[1]\n【模型分析与建议】\n建议。",
    "【论文依据】\n准确率为 80%。[1]",
])
def test_mixed_missing_or_invalid_boundaries_are_rejected(answer):
    with pytest.raises(InvalidAnswer):
        validate_full_answer(_mixed_raw(answer), _sources(), mixed=True)


@pytest.mark.parametrize("section", ["专业背景", "模型分析与建议"])
def test_mixed_non_basis_sections_cannot_contain_citations(section):
    answer = (
        f"【论文依据】\n准确率为 80%。[1]\n【{section}】\n不应引用[1]。\n"
        "【模型分析与建议】\n建议。"
    )
    # 当 section 本身是分析栏时，上面的重复标记也会被视为非法；另测单一分析栏。
    if section == "模型分析与建议":
        answer = "【论文依据】\n准确率为 80%。[1]\n【模型分析与建议】\n不应引用[1]。"
    with pytest.raises(InvalidAnswer):
        validate_full_answer(_mixed_raw(answer), _sources(), mixed=True)


def test_mixed_analysis_cannot_be_empty():
    answer = "【论文依据】\n准确率为 80%。[1]\n【模型分析与建议】\n \n"
    with pytest.raises(InvalidAnswer, match="非空内容"):
        validate_full_answer(_mixed_raw(answer), _sources(), mixed=True)


def test_non_mixed_answer_cannot_contain_section_markers():
    answer = "【论文依据】\n准确率为 80%。[1]"
    with pytest.raises(InvalidAnswer, match="非 mixed"):
        validate_full_answer(_mixed_raw(answer), _sources())


def test_no_evidence_plain_analysis_passes_without_citations():
    answer = "这是独立分析。\n\n  保留原始空白与标点！"
    result = validate_full_answer(_raw(answer, []), [])
    assert result["answer"] == answer
    assert result["citations"] == [] and result["sources"] == []


def test_no_evidence_mixed_can_be_plain_or_keep_valid_sections():
    plain = "无需分栏的独立模型分析。"
    result = validate_full_answer(_raw(plain, []), [], mixed=True)
    assert result["answer"] == plain

    sectioned = "【论文依据】\n本轮没有可引用论文。\n【模型分析与建议】\n仅提供独立建议。"
    result = validate_full_answer(_raw(sectioned, []), [], mixed=True)
    assert result["answer"] == sectioned


@pytest.mark.parametrize(("answer", "citations"), [
    ("不应出现引用[1]。", []),
    ("没有正文引用。", [_citation(["S1-1"])]),
])
def test_no_evidence_rejects_body_groups_or_nonempty_citations(answer, citations):
    with pytest.raises(InvalidAnswer):
        validate_full_answer(_raw(answer, citations), [])


def _diagram():
    return {
        "direction": "TD",
        "nodes": [
            {"id": "a", "label": "采集数据", "spans": ["S1-1"]},
            {"id": "b", "label": "提取特征", "spans": ["S1-2"]},
        ],
        "edges": [
            {"from": "a", "to": "b", "label": "随后", "spans": ["S1-1", "S1-2"]}
        ],
    }


def test_valid_diagram_is_independent_attachment_and_answer_is_unchanged():
    source = [_source(1, "第一步采集数据。第二步提取特征。")]
    answer = "第一步采集数据。[1]"
    result = validate_full_answer(
        _raw(answer, [_citation(["S1-1"])], diagram=_diagram()), source
    )
    assert result["answer"] == answer
    assert result["diagram"].startswith("flowchart TD")
    assert result["diagram_error"] is None
    assert "```mermaid" not in result["answer"]
    assert result["sources"][0]["excerpt"] == "第一步采集数据。\n…\n第二步提取特征。"


def test_invalid_diagram_sets_error_without_affecting_valid_text():
    source = [_source(1, "第一步采集数据。第二步提取特征。")]
    answer = "第一步采集数据。[1]"
    result = validate_full_answer(_raw(
        answer, [_citation(["S1-1"])], diagram={"nodes": []}
    ), source)
    assert result["answer"] == answer
    assert result["diagram"] is None
    assert "节点" in result["diagram_error"]
    assert result["citations"] == [{"refs": [1], "spans": ["S1-1"]}]
    assert result["sources"][0]["excerpt"] == "第一步采集数据。"


def test_invalid_diagram_does_not_reject_no_evidence_analysis():
    answer = "无证据时的独立分析。"
    result = validate_full_answer(_raw(answer, [], diagram={"nodes": []}), [])
    assert result["answer"] == answer
    assert result["diagram"] is None and result["diagram_error"]


@pytest.mark.parametrize("legacy", [
    {"items": [{"text": "旧答案"}], "citations": []},
    {"narrative": [{"text": "旧答案", "spans": []}], "citations": []},
])
def test_legacy_items_or_narrative_cannot_replace_answer(legacy):
    with pytest.raises(InvalidAnswer, match="answer"):
        validate_full_answer(json.dumps(legacy, ensure_ascii=False), [])


@pytest.mark.parametrize("raw", [
    "not json",
    "[]",
    json.dumps({"answer": "", "citations": []}),
    json.dumps({"answer": "   \n", "citations": []}),
    json.dumps({"answer": "文本"}),
    json.dumps({"answer": "文本", "citations": {}}),
])
def test_schema_failures_are_clear(raw):
    with pytest.raises(InvalidAnswer):
        validate_full_answer(raw, [])


def test_markdown_table_and_emphasis_after_citations_are_preserved_verbatim():
    source = [_source(1, "输入为40个频率点。健康因子有8个。")]
    table = ("| 项目 | 数值 |\n| --- | --- |\n"
             "| 输入 | 40个频率点 [1] |\n| 健康因子 | 8个 [1] |")
    result = validate_full_answer(
        _raw(table, [_citation(["S1-1"]), _citation(["S1-2"])]), source
    )
    assert result["answer"] == table

    bold = "**准确率为80%。[1]**"
    source2 = [_source(1, "准确率为80%。")]
    result2 = validate_full_answer(_raw(bold, [_citation(["S1-1"])]), source2)
    assert result2["answer"] == bold

    with pytest.raises(InvalidAnswer, match="引用组之后"):
        validate_full_answer(
            _raw("**准确率为80%。[1]****未引用的补充**", [_citation(["S1-1"])]), source2
        )


def test_grouped_integer_is_normalized_without_losing_quantity_check():
    source = [_source(1, "共有1,000个样本。")]
    result = validate_full_answer(
        _raw("共有1000个样本。[1]", [_citation(["S1-1"])]), source
    )
    assert result["answer"] == "共有1000个样本。[1]"
    with pytest.raises(InvalidAnswer, match="整数或数量"):
        validate_full_answer(
            _raw("共有2,000个样本。[1]", [_citation(["S1-1"])]), source
        )
