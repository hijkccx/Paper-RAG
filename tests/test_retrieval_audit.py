"""只用合成片段和固定相似度，检查检索逻辑，不依赖本地论文或模型。"""
from threading import RLock
from types import SimpleNamespace

import pytest

from src.retriever import contextualize, retrieve
from src.sections import overview_kind


def collection(**papers):
    records = [dict(id=pid, index_name="demo", chunks=len(parts)) for pid, parts in papers.items()]

    def scan(vectors, scope):
        for pid in scope:
            for i, (text, score) in enumerate(papers[pid]):
                yield dict(paper_id=pid, chunk_id=f"{pid}:{i}", page=3, excerpt=text, score=score)

    return SimpleNamespace(lock=RLock(), cfg=SimpleNamespace(index_name="demo"),
                           db=SimpleNamespace(papers=lambda: records), store=SimpleNamespace(scan=scan),
                           encoder=SimpleNamespace(query=lambda text: text))


@pytest.mark.parametrize("question", ["研究目标是什么？", "讲一下这项工作的整体思路",
                                      "What is the main idea of this study?"])
def test_overview_includes_authors_method(question):
    assert overview_kind(question) == "overview"
    lib = collection(a=[("其他学者已经讨论了这一问题。", .94),
                        ("我们提出了一种由潮汐估算水深的方法。", .83),
                        ("摘要：既有观测成本高昂。", .82)])
    hits = retrieve(lib, question, ["a"], 2, .8)
    assert [h["excerpt"][:2] for h in hits] == ["摘要", "我们"]


def test_choice_followup_uses_latest_topic_and_decision_rule():
    history = [{"role": "user", "content": "风速如何测量？"},
               {"role": "user", "content": "如何分组训练不同的专家分支？"},
               {"role": "assistant", "content": "上次模型未经验证的说法"}]
    query = contextualize("那部署的时候选哪一个？", history)
    assert "专家" in query and "风速" not in query and "未经验证" not in query
    assert contextualize("新的海拔数据从哪里来？", history) == "新的海拔数据从哪里来？"
    lib = collection(a=[("我们讨论了专家分组的选择。", .9),
                        ("按置信度选择得分较高的专家，并合并结果。", .86)])
    assert "得分" in retrieve(lib, query, ["a"], 1, .8)[0]["excerpt"]


def test_partition_table_keeps_separate_sources_and_threshold():
    lib = collection(a=[("按风向划分传感器。", .95), ("传感器按安装位置分组。", .94),
                        ("划分的实际意义与成本。", .93), ("划分的前期准备。", .92),
                        ("表8 的正号与负号表示相反方向。", .87),
                        ("表8 4组传感器的温度\n10 2.1\n20 1.5", .86),
                        ("20 1.5\n−20 3.0\n−10 1.0", .81)],
                     b=[("无关文档的分组方法。", .99)])
    question = "这4组怎么划分？"
    hits = retrieve(lib, question, ["a"], 5, .8)
    assert [h["chunk_id"] for h in hits] == ["a:0", "a:1", "a:4", "a:5", "a:6"]
    assert [h["number"] for h in hits] == [1, 2, 3, 4, 5]
    assert len(retrieve(lib, question, ["a"], 2, .8)) == 2
    assert all(h["score"] >= .84 for h in retrieve(lib, question, ["a"], 5, .84))


def test_comparison_preserves_definition_as_well_as_metric():
    lib = collection(a=[("RMSE 用于比较不同算法。", .89),
                        ("均方根误差相比原方案降低了 12%。", .86),
                        ("比较基准为气象站的原始预报。", .87)])
    hits = retrieve(lib, "How was the reduction in RMSE measured against the baseline?", ["a"], 2, .8)
    assert {h["chunk_id"] for h in hits} == {"a:1", "a:2"}


def test_case_keeps_eligible_setup_in_same_paper():
    lib = collection(a=[("实验对象和条件。" * 15, .81), ("页眉", .8),
                        ("不应召回。" * 30, .68), ("如图所示，异常早于预期。", .89),
                        ("总体讨论。", .92), ("另一个场景。", .91)],
                     b=[("无关实验条件。" * 20, .88)])
    hits = retrieve(lib, "请结合案例说明。", ["a", "b"], 3, .8)
    assert [h["chunk_id"] for h in hits] == ["a:3", "a:0", "a:4"]
    assert len(retrieve(lib, "请结合案例说明。", ["a"], 1, .8)) == 1


def test_correlation_question_prefers_metric_definition_and_scope():
    lib = collection(a=[("变量之间的关系。", .90), ("相关性结果见上图。", .89),
                        ("相关系数仅能衡量线性相关。", .83)])
    hits = retrieve(lib, "相关性分析有什么局限？", ["a"], 2, .8)
    assert hits[0]["chunk_id"] == "a:2"
