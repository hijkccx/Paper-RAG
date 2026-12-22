"""仅检查本地摘录的排序、原文完整性及出处。"""
import re

from src.rag_pipeline import excerpt_answer


def excerpts(question, *passages, compare=False):
    hits = [dict(number=i, page=i+1, paper_id=str(i), filename=f"doc{i}.pdf", excerpt=text)
            for i, text in enumerate(passages, 1)]
    answer = excerpt_answer(hits, compare, question)
    for item in answer.split("\n\n"):
        text, citation = item.rsplit("  [", 1)
        index = int(citation.split("]")[0]) - 1
        assert f"第 {hits[index]['page']} 页" in citation
        # 省略号只能跳过原文；不得颠倒、拼写或重写可见的文字。
        assert re.search(".*?".join(map(re.escape, text.split("…"))), passages[index], re.S)
    return answer


def test_overview_preserves_method_steps_and_goal():
    answer = excerpts("这篇研究的主要思路是什么？",
                      "Vol. 4 No. 7\nWANG Jia, ZHANG Wei, LI Qing\n"
                      "Abstract: Water loss in dry regions is a longstanding problem.",
                      "为解决夜间观测不连续的问题，使用热成像设备采集地温。"
                      "本文提出了自动监测方法，先采用雷达定位；随后提取温差以预测灌溉需求。")
    assert "夜间观测" in answer and "采用雷达定位；随后提取温差" in answer
    assert "WANG" not in answer and "Vol." not in answer


def test_english_overview_prefers_authors_method():
    answer = excerpts("What is the main idea of this study?",
                      "Journal of Robotics. Much has been written on this topic.",
                      "To address sensor drift, we introduce a calibration technique. "
                      "Our approach uses landmarks to estimate position.")
    assert "sensor drift" in answer and "estimate position" in answer
    assert "Journal" not in answer


def test_choice_rule_beats_background_and_keeps_late_clause():
    prefix = "各候选方案初始条件均相同，经过15轮调优后，" * 10
    rule = "选择得分最低的路径作为备用方案。"
    answer = excerpts("那接下来选哪一个？", "路径选择依赖许多条件。通常可以进行人工选择。",
                      "∑ n\n选择后还要通过实验估算故障概率，计算公式如下：\np = f(x)", prefix + rule)
    assert answer.startswith("…" + rule) and "15轮" not in answer
    assert "故障概率" not in answer
    english = excerpts("Which one do they choose?", "We choose a design according to the rules.",
                       "We select the candidate with the highest confidence.")
    assert english.startswith("We select")


def test_examples_skip_broken_equations_and_retain_prose():
    answer = excerpts("机理特征和统计特征能否各举一个例子？",
                      "机理特征和统计特征通常需要归一化。"
                      "p = fðXÞ\x02\n∑ k = 1\n"
                      "辨识得到的阻尼、刚度用作机理特征。"
                      "从轨迹序列导出了方差、极差等统计特征。")
    assert "阻尼、刚度" in answer and "方差、极差" in answer
    assert "∑" not in answer and "\x02" not in answer


def test_comparison_retains_both_papers_with_identical_statements():
    answer = excerpts("各自采用哪些数据？", "数据来自实地测量。", "数据来自实地测量。", compare=True)
    assert "doc1.pdf" in answer and "doc2.pdf" in answer
