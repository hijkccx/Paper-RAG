"""整体叙述生成：有序证据映射、受控关系、局部失败与兼容性合成测试。"""
import json

import pytest

from src import prompts
from src.citation import InvalidAnswer, _trim_repeated_summary, validate, validate_with_diagram


def _sources():
    return [
        {"number": 1, "paper_id": "p", "filename": "synthetic.pdf", "page": 1,
         "chunk_id": "p:0",
         "excerpt": "该文使用电压、电流和温度作为输入特征。电压和电流用于刻画充放电行为。"
                    "温度用于校正老化影响。"},
        {"number": 2, "paper_id": "p", "filename": "synthetic.pdf", "page": 2,
         "chunk_id": "p:1", "excerpt": "这些输入特征共同用于估计电池健康状态。"},
        {"number": 3, "paper_id": "p", "filename": "synthetic.pdf", "page": 2,
         "chunk_id": "p:2",
         "excerpt": "因为电压和电流直接反映充放电过程，这些特征用于估计电池健康状态。"},
        {"number": 4, "paper_id": "q", "filename": "english.pdf", "page": 1,
         "chunk_id": "q:0",
         "excerpt": "The first cycle uses voltage and current. The method uses a quadratic structure. "
                    "Because voltage and current reflect charge-discharge behavior, the features are used "
                    "for health estimation."},
    ]


def _raw(*segments, **extra):
    payload = {"narrative": list(segments)}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def test_coherent_narrative_keeps_flow_proximate_citations_and_no_fragmented_paragraphs():
    answer, refs = validate(_raw(
        {"text": "该文的输入特征包括电压、电流和温度。", "spans": ["S1-1"]},
        {"text": "其中，电压和电流用于刻画充放电行为，温度用于校正老化影响。",
         "spans": ["S1-2", "S1-3"]},
        {"text": "这些输入特征共同用于估计电池健康状态。", "spans": ["S2-1"]},
    ), _sources(), single_paragraph=True)
    assert answer == (
        "该文的输入特征包括电压、电流和温度。 [1] "
        "其中，电压和电流用于刻画充放电行为，温度用于校正老化影响。 [1] "
        "这些输入特征共同用于估计电池健康状态。 [2]")
    assert "\n" not in answer and "此外" not in answer and "具体来说" not in answer
    assert [ref["number"] for ref in refs] == [1, 2]


def test_narrative_still_enforces_numbers_and_percent_equivalence():
    source = [{"number": 1, "paper_id": "p", "filename": "synthetic.pdf", "page": 1,
               "chunk_id": "p:0",
               "excerpt": "The first 70 percent of cycles were used for training."}]
    accepted = validate(_raw({"text": "前70%的循环用于训练。", "spans": ["S1-1"]}),
                        source, single_paragraph=True)
    assert "70%" in accepted[0] and accepted[0].endswith("[1]")
    with pytest.raises(InvalidAnswer, match="数值"):
        validate(_raw({"text": "前71%的循环用于训练。", "spans": ["S1-1"]}),
                 source, single_paragraph=True)


@pytest.mark.parametrize(("text", "spans"), [
    ("第一步使用电压、电流和温度作为输入特征。", ["S1-1"]),
    ("先使用电压和电流作为输入特征。", ["S1-1"]),
    ("然而，电压和电流用于刻画充放电行为。", ["S1-2"]),
    ("The first cycle uses voltage and current.", ["S4-1"]),
    ("The method uses a second-order model.", ["S4-2"]),
    ("However, the method uses a quadratic structure.", ["S4-2"]),
])
def test_natural_sequence_and_contrast_paraphrases_are_not_hard_rejected(text, spans):
    answer, refs = validate(_raw({"text": text, "spans": spans}), _sources(),
                            single_paragraph=True)
    assert answer.startswith(text + " [")
    assert refs


def test_logical_summary_words_are_allowed_and_do_not_require_causal_cues():
    # 因此/所以/因而/从而/therefore/thus/hence/since 等是逻辑总结，不是硬性因果声明。
    for text in (
        "因此，这些输入特征共同用于估计电池健康状态。",
        "所以这些输入特征共同用于估计电池健康状态。",
        "因而这些输入特征共同用于估计电池健康状态。",
        "从而这些输入特征共同用于估计电池健康状态。",
        "These features are used for health estimation; therefore they are useful.",
        "These features are used for health estimation; thus they are useful.",
        "These features are used for health estimation; hence they are useful.",
        "These features are used for health estimation; since they reflect charge-discharge behavior.",
    ):
        spans = ["S4-3"] if text.startswith(("These", "these")) else ["S2-1"]
        answer, refs = validate(_raw({"text": text, "spans": spans}), _sources(),
                                single_paragraph=True)
        assert answer.startswith(text + " [")
        assert refs


@pytest.mark.parametrize("fact,summary", [
    ("模型以A为输入，以B为训练目标，输出B标签", "B属于训练目标或输出标签，不是输入特征"),
    ("网络使用X2作为输入，以Y作为目标值进行训练", "Y是网络的训练目标，而X2是其输入特征"),
])
def test_repeated_roles_with_pronoun_or_conjunction(fact, summary):
    assert _trim_repeated_summary(f"{fact}；因此{summary}。") == fact + "。"
    assert _trim_repeated_summary(f"{fact}；因此{summary}，还需输入温度。") == f"{fact}；因此{summary}，还需输入温度。"


def test_explicit_causal_verbs_still_require_evidence():
    with pytest.raises(InvalidAnswer, match="关系衔接"):
        validate(_raw({"text": "电压特征导致健康状态提升。", "spans": ["S1-2"]}),
                 _sources(), single_paragraph=True)
    with pytest.raises(InvalidAnswer, match="关系衔接"):
        validate(_raw({"text": "Voltage features cause the health gain.", "spans": ["S4-2"]}),
                 _sources(), single_paragraph=True)
    causal_source = [{"number": 1, "paper_id": "p", "filename": "synthetic.pdf",
                      "page": 1, "chunk_id": "p:0",
                      "excerpt": "电压和电流直接反映充放电过程，从而导致健康估计改善。"}]
    supported, refs = validate(_raw({
        "text": "电压和电流直接反映充放电过程，从而导致健康估计改善。",
        "spans": ["S1-1"]}), causal_source, single_paragraph=True)
    assert "导致" in supported and refs[0]["number"] == 1
    english_cause = [{"number": 1, "paper_id": "p", "filename": "synthetic.pdf",
                      "page": 1, "chunk_id": "p:0",
                      "excerpt": "Voltage features cause the health gain."}]
    supported_en, _ = validate(_raw({
        "text": "Voltage features cause the health gain.", "spans": ["S1-1"]}),
        english_cause, single_paragraph=True)
    assert "cause" in supported_en


def test_mechanical_therefore_restatement_after_semicolon_is_trimmed_not_discarded():
    sources = [{"number": 1, "paper_id": "p", "filename": "synthetic.pdf", "page": 1,
                "chunk_id": "p:0",
                "excerpt": "网络以A作为输入，以B作为目标值训练。"}]
    first = "网络以A作为输入，以B作为目标值训练；因此B是训练目标，不是输入特征。"
    second = "网络以A作为输入，以B作为目标值训练；因此B不是输入特征。"
    answer, refs = validate(_raw(
        {"text": first, "spans": ["S1-1"]},
        {"text": second, "spans": ["S1-1"]},
    ), sources, single_paragraph=True)
    assert answer.count("网络以A作为输入，以B作为目标值训练。 [1]") == 2
    for removed in ("因此", "不是输入特征", "训练目标"):
        assert removed not in answer
    assert refs[0]["number"] == 1

    # 不是机械重复定义的“因此”总结不能被粗暴截断，交给语义自检判断。
    raw = _raw({"text": "网络以A作为输入，以B作为目标值训练；因此模型可用于健康估计。",
                "spans": ["S1-1"]})
    kept, _ = validate(raw, sources, single_paragraph=True)
    assert "因此模型可用于健康估计" in kept and kept.endswith("[1]")

    # 前半句完整事实仍保留；总结里没有定义重复时也不删除正常句。
    raw = _raw({"text": "网络以A作为输入；因此模型可用于健康估计。", "spans": ["S1-1"]})
    kept, _ = validate(raw, sources, single_paragraph=True)
    assert kept == "网络以A作为输入；因此模型可用于健康估计。 [1]"


@pytest.mark.parametrize(("text", "evidence"), [
    ("模型以电压为输入，以容量为训练目标；因此部署时的输入是过去30天的电压，训练目标是未来7天的容量。",
     "模型以电压为输入，以容量为训练目标；因此部署时的输入是过去30天的电压，训练目标是未来7天的容量。"),
    ("模型以A为输入，以B为目标；因此C也是输入特征，而D才是第二个目标值。",
     "模型以A为输入，以B为目标；因此C也是输入特征，而D才是第二个目标值。"),
    ("网络以A作为输入，以B作为目标值训练；因此B是训练目标，不是输入特征。模型还使用C作为输入。",
     "网络以A作为输入，以B作为目标值训练；因此B是训练目标，不是输入特征。模型还使用C作为输入。"),
    ("模型以电压为输入，以容量为目标；因此电容也是输入特征。",
     "模型以电压为输入，以容量为目标；因此电容也是输入特征。"),
])
def test_trim_only_simple_restatement_and_preserves_new_variables_numbers_conditions_or_multiple_sentences(
        text, evidence):
    assert _trim_repeated_summary(text) == text
    answer, refs = validate(_raw({"text": text, "spans": ["S1-1"]}),
                            [{"number": 1, "paper_id": "p", "filename": "synthetic.pdf",
                              "page": 1, "chunk_id": "p:0", "excerpt": evidence}],
                            single_paragraph=True)
    assert text in answer and refs[0]["number"] == 1


def test_link_field_does_not_auto_insert_boilerplate_connectives():
    answer, _ = validate(_raw(
        {"text": "该文的输入特征包括电压、电流和温度。", "spans": ["S1-1"], "link": "add"},
        {"text": "电压和电流用于刻画充放电行为。", "spans": ["S1-2"], "link": "specific"},
        {"text": "温度用于校正老化影响。", "spans": ["S1-3"], "link": "cause"},
    ), _sources(), single_paragraph=True)
    assert answer.startswith("该文的输入特征包括电压、电流和温度。 [1] 电压和电流用于刻画充放电行为。 [1]")
    for word in ("此外", "具体来说", "因此", "Also", "Therefore"):
        assert word not in answer


def test_local_failure_removes_dependent_continuation_without_dangling_connector():
    answer, refs = validate(_raw(
        {"text": "该文的输入特征包括电压、电流和温度。", "spans": ["S1-1"]},
        {"text": "电压和电流用于刻画充放电行为。", "spans": ["S9-9"]},
        {"text": "这些输入特征共同用于估计电池健康状态。", "spans": ["S2-1"]},
    ), _sources(), single_paragraph=True)
    assert "该文的输入特征包括电压、电流和温度。" in answer
    assert "电压和电流用于刻画充放电行为。" not in answer
    assert "这些输入特征" not in answer and "S9" not in answer
    assert "已省略" in answer and [ref["number"] for ref in refs] == [1]


def test_independent_sequence_sentence_survives_after_failed_previous_segment():
    answer, refs = validate(_raw(
        {"text": "不会通过校验的片段。", "spans": ["S9-9"]},
        {"text": "第一步使用电压、电流和温度作为输入特征。", "spans": ["S1-1"]},
    ), _sources(), single_paragraph=True)
    assert "第一步使用电压、电流和温度作为输入特征。" in answer
    assert "不会通过校验的片段" not in answer and "已省略" in answer
    assert [ref["number"] for ref in refs] == [1]


def test_invalid_narrative_falls_back_to_validated_legacy_items():
    raw = json.dumps({
        "narrative": [{"text": "不会通过校验。", "spans": ["S9-9"]}],
        "items": [{"text": "电压和电流用于刻画充放电行为。", "spans": ["S1-2"]}],
    }, ensure_ascii=False)
    answer, refs = validate(raw, _sources(), single_paragraph=True)
    assert answer == "电压和电流用于刻画充放电行为。 [1]"
    assert refs[0]["number"] == 1


def test_explicit_bullets_still_use_items_when_both_narrative_and_items_exist():
    raw = json.dumps({
        "narrative": [{"text": "该文的输入特征包括电压、电流和温度。", "spans": ["S1-1"]}],
        "items": [
            {"text": "电压和电流用于刻画充放电行为。", "spans": ["S1-2"]},
            {"text": "温度用于校正老化影响。", "spans": ["S1-3"]},
        ],
    }, ensure_ascii=False)
    answer, _ = validate(raw, _sources(), single_paragraph=False)
    assert "\n\n" in answer and "该文的输入特征包括" not in answer
    assert answer.index("电压和电流用于") < answer.index("温度用于")


def test_narrative_works_with_diagram_and_mixed_sections():
    sources = [{"number": 1, "paper_id": "p", "filename": "flow.pdf", "page": 1,
                "chunk_id": "p:0", "excerpt": "第一步采集数据。第二步提取特征。"}]
    diagram = {
        "direction": "TD",
        "nodes": [{"id": "n1", "label": "采集数据", "spans": ["S1-1"]},
                  {"id": "n2", "label": "提取特征", "spans": ["S1-2"]}],
        "edges": [{"from": "n1", "to": "n2", "label": "随后",
                   "spans": ["S1-1", "S1-2"]}],
    }
    raw = json.dumps({
        "narrative": [{"text": "第一步采集数据。", "spans": ["S1-1"]},
                      {"text": "第二步提取特征。", "spans": ["S1-2"]}],
        "diagram": diagram,
    }, ensure_ascii=False)
    answer, refs, code, error = validate_with_diagram(raw, sources, single_paragraph=True)
    assert code and error is None and "```mermaid" in answer
    assert "第一步采集数据。 [1]" in answer and refs[0]["number"] == 1

    raw_mixed = json.dumps({
        "narrative": [{"text": "该文的输入特征包括电压、电流和温度。", "spans": ["S1-1"]}],
        "background": "合成专业背景。",
        "analysis": "合成分析建议 [1]。",
    }, ensure_ascii=False)
    mixed_answer, mixed_refs = validate(raw_mixed, _sources(), mixed=True,
                                        single_paragraph=True)
    assert "【论文依据】" in mixed_answer and "【专业背景】" in mixed_answer
    assert "【模型分析与建议】" in mixed_answer
    assert "该文的输入特征包括电压、电流和温度。 [1]" in mixed_answer
    assert "合成专业背景。" in mixed_answer
    analysis_part = mixed_answer.split("【模型分析与建议】", 1)[1]
    assert "合成分析建议" in analysis_part and "[1]" not in analysis_part
    assert mixed_refs and mixed_refs[0]["number"] == 1


def test_prompt_asks_for_narrative_and_critic_checks_topic_repetition_cohesion_transitions():
    system = prompts.messages("论文的特征是哪些", [], _sources(), False)[0]["content"]
    assert "narrative" in system and "整体叙述" in system and "不要用多个 items" in system
    assert "link" not in system
    assert "将每个特征的组成和对应任务放在一起讲清楚" in system
    assert "不要用“因此/所以/therefore”等重述前句" in system
    bullet_system = prompts.messages("请分点说明", [], _sources(), False)[0]["content"]
    assert "整体叙述优先" not in bullet_system
    critic = prompts.AGENT_CRITIC
    for word in ("跑题", "重复", "拼接", "衔接", "problem_types", "on_topic_ok",
                 "no_repetition_ok", "coherent_ok", "transitions_ok",
                 "先列完整特征清单再逐项重复定义", "机械重述前句"):
        assert word in critic
