"""模型输入/特征泛问的识别、通用查询保底和提示词回归。"""
from threading import RLock
from types import SimpleNamespace

from src import prompts
from src.retriever import (feature_fallback_queries, feature_question,
                           generic_feature_question, retrieve)


def test_generic_feature_question_detection_does_not_hijack_other_meanings():
    for question in ("论文的特征是哪些", "论文的特征有哪些？", "这篇论文的输入特征是什么？",
                     "这篇论文使用了哪些输入特征？", "论文有哪些特征", "论文的主要特征有什么"):
        assert generic_feature_question(question), question
        assert feature_question(question), question
    for question in ("论文的特点是什么？", "论文的创新点有哪些？", "GPR 的特征定义是什么？",
                     "特征的统计含义是什么？", "论文的特征是哪些，重点关注温度",
                     "论文的特征分布是什么？"):
        assert not generic_feature_question(question), question
    assert not feature_question("GPR 的特征定义是什么？")
    assert feature_question("论文的特征是哪些，重点关注温度")


def _collection():
    records = [{"id": "p", "index_name": "demo", "chunks": 1}]

    class Encoder:
        def __init__(self):
            self.queries = []

        def query(self, text):
            self.queries.append(text)
            return [1.0, 0.0]

    encoder = Encoder()

    def scan(vectors, scope):
        yield {"paper_id": "p", "chunk_id": "p:0", "page": 1,
               "excerpt": "模型输入包括电压和电流；门控网络以电压作为输入，以健康状态作为目标值。",
               "score": .92}

    library = SimpleNamespace(
        lock=RLock(), cfg=SimpleNamespace(index_name="demo"),
        db=SimpleNamespace(papers=lambda: records),
        store=SimpleNamespace(scan=scan), encoder=encoder)
    return library, encoder


def test_retriever_adds_generic_feature_and_learning_target_queries_for_bare_feature_question():
    library, encoder = _collection()
    hits = retrieve(library, "论文的特征是哪些", ["p"], 3, -1)
    assert hits and "模型输入" in hits[0]["excerpt"]
    joined = "\n".join(encoder.queries)
    assert "输入特征和各网络的目标值、学习目标、输出及用途" in joined
    assert "各网络分别以什么特征作为输入，以什么作为目标值训练？" in joined
    assert "论文的特征是哪些" in joined


def test_retriever_does_not_force_generic_queries_for_paper_characteristics_or_specific_limits():
    for question in ("论文的特点是什么？", "GPR 的特征定义是什么？",
                     "论文的特征是哪些，重点关注温度"):
        library, encoder = _collection()
        retrieve(library, question, ["p"], 3, -1)
        joined = "\n".join(encoder.queries)
        assert "输入特征和各网络的目标值" not in joined, question
        assert question in encoder.queries


def test_prompts_require_model_input_composition_usage_learning_targets_and_no_topic_drift():
    plan = prompts.AGENT_PLAN
    assert "模型输入特征问题" in plan and "输入组成" in plan and "学习目标" in plan
    assert "不要把“特征”改写成“论文特点、研究方法、数据与主要结果”" in plan
    assert "论文特点/创新/贡献" in plan and "某特征的定义" in plan
    guide = prompts.NARRATIVE_GUIDE
    assert "若问题是模型输入/特征" in guide and "由谁使用" in guide and "学习目标" in guide
    assert "不扩展题外的研究背景" in guide
    critic = prompts.AGENT_CRITIC
    assert "若用户问的是模型输入/特征" in critic and "由谁使用" in critic
    assert "没有扩展题外背景" in critic
    assert len(feature_fallback_queries()) == 2
