"""使用隔离的 SQLite 和模拟模型验证科研助手。测试不读取真实用户会话。

在线路径遵循“完整 answer + citations 映射、程序只校验、失败独立提示、流程图独立附件”契约；
旧 items/narrative 结构只保留给直接调用 ``validate`` 的兼容性测试，``ask`` 不再接受或回退。
"""
import json
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT, Settings
from src import llm_client, prompts, rag_pipeline
from src.citation import InvalidAnswer, NO_PAPER, REFUSAL, validate
from src.database import Database
from src.full_answer import validate_full_answer
from src.intent import Intent, classify
from src.library import Library
from src.rag_pipeline import ask


def full(answer, *spans):
    """构造新契约响应：模型亲自写出的完整 answer 与按正文顺序一一对应的 citations。"""
    return {"answer": answer, "citations": [{"refs": [1], "spans": [span]} for span in spans]}


def mixed(basis, analysis, background=None):
    """综合分析正文由模型自己分栏；分栏标题属于 answer 原文的一部分。"""
    parts = [f"【论文依据】\n{basis}"]
    if background is not None:
        parts.append(f"【专业背景】\n{background}")
    parts.append(f"【模型分析与建议】\n{analysis}")
    return "\n\n".join(parts)


@pytest.fixture
def case(tmp_path, monkeypatch):
    cfg = Settings(data=tmp_path, api_key="mock-only", base_url="https://mock.invalid")
    db = Database(tmp_path)
    db.record_paper("p", "sample.pdf", 1, 1, cfg.index_name)
    library = Library(cfg, db)
    sid = db.new_session(["p"])
    hits = [dict(number=1, paper_id="p", filename="sample.pdf", page=1, score=.91,
                 chunk_id="p:0", excerpt="The authors used a GAN. The test RMSE was 0.024.")]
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

    def send(q, *, ids=("p",), online=True, **kw):
        return ask(library, sid, q, list(ids), cfg, online=online, **kw)

    return SimpleNamespace(db=db, sid=sid, library=library, hits=hits, calls=calls,
                           searches=searches, replies=replies, send=send)


@pytest.mark.parametrize("question", [
    "你好", "hi", "谢谢！", "什么是高斯过程回归？", "如何用 Python 读取 PDF？",
    "请帮我写一个 MATLAB 函数计算 RMSE", "GPR 和神经网络有什么区别？", "What is GPR?",
])
def test_direct_chat_uses_model_without_evidence(case, question):
    case.replies.append("模型可以自由回答")
    answer = case.send(question)
    assert answer["answer"] == "模型可以自由回答"
    assert not case.searches and not answer["sources"]
    assert not case.calls[0][1]
    assert case.calls[0][0][-1]["content"] == question


def test_free_conversation_without_library_and_history(case):
    case.replies.extend(["高斯过程回归可描述预测不确定性。", "下面是示例代码。"])
    case.send("什么是 GPR？", ids=[])
    case.send("能帮我写一段代码吗？", ids=[])
    assert len(case.calls) == 2 and not case.searches
    assert case.calls[-1][0][2]["role"] == "assistant"
    assert "预测不确定性" in case.calls[-1][0][2]["content"]
    assert "encoder" not in vars(case.library) and "store" not in vars(case.library)


def test_offline_and_empty_ui(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_RAG_DATA", str(tmp_path))
    monkeypatch.setenv("API_KEY", "")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.chat_input[0].disabled
    app.chat_input[0].set_value("hi").run()
    assert not app.exception and not (tmp_path / "chroma_db").exists()
    assert "你好" in app.text[-1].value
    app.chat_input[0].set_value("什么是高斯过程回归？").run()
    assert "启用大模型生成" in app.text[-1].value


def test_paper_claims_require_real_support(case):
    answer = "测试集 RMSE 为 0.024。 [1]"
    case.replies.append(full(answer, "S1-2"))
    result = case.send("这篇论文的 RMSE 是多少？")
    assert result["answer"] == answer and result["citations"] == [{"refs": [1], "spans": ["S1-2"]}]
    assert result["sources"][0]["page"] == 1
    assert case.calls[0][1] and len(case.searches) == 1
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == answer and stored["sources"][0]["filename"] == "sample.pdf"
    assert stored["diagram"] == "" and stored["diagram_error"] == ""
    case.hits.clear()
    assert case.send("这篇论文的 RMSE 是多少？")["answer"] == REFUSAL
    assert case.send("作者用了多少电芯？", ids=[])["answer"] == NO_PAPER
    assert len(case.calls) == 1


@pytest.mark.parametrize(("quote", "text"), [
    ("unrelated invented quote", "采用了 GPR"),
    ("The test RMSE was 0.024.", "RMSE 为 0.133"),
    ("The test RMSE was 0.024.", "RMSE 为 −0.024"),
    ("The test RMSE was 0.024.", "RMSE 为 0.024e-5"),
    ("The test RMSE was 0.024.", "结果是 95%"),
])
def test_fake_quotes_and_numbers(case, quote, text):
    # 旧 validate 接口仍拒绝伪造引文与数值；它只是兼容接口，不再是 ask 的在线路径。
    with pytest.raises(InvalidAnswer):
        validate(json.dumps({"items": [{"text": text, "refs": [1], "quotes": [quote]}]}), case.hits)


@pytest.mark.parametrize("text", ["RMSE 为 0.133", "RMSE 为 −0.024", "RMSE 为 0.024e-5", "结果是 95%"])
def test_full_answer_numbers_must_match_cited_spans(case, text):
    # 新契约没有 quotes 字段：程序按 spans 回取原句，核对 answer 中的数值、符号与百分比。
    with pytest.raises(InvalidAnswer):
        validate_full_answer(json.dumps(full(text + " [1]", "S1-2")), case.hits)


def test_mixed_analysis_with_paper(case):
    answer = mixed("论文采用 GAN。 [1]", "可做消融实验。", "VAE 可学习潜在表示。")
    case.replies.append(full(answer, "S1-1"))
    result = case.send("作者为什么选择 GAN？只用 VAE 行不行？")
    assert result["answer"] == answer and result["citations"] == [{"refs": [1], "spans": ["S1-1"]}]
    assert result["mode"].startswith("综合分析") and len(result["sources"]) == 1
    assert answer.count("[1]") == 1 and len(case.calls) == 1
    assert case.db.messages(case.sid)[-1]["content"] == answer


@pytest.mark.parametrize("ids", [[], ["p"]])
def test_no_evidence_does_not_block_independent_reasoning(case, ids):
    case.hits.clear()
    answer = mixed("本轮没有检索到可核实的原文，无法核实作者为何选择 GAN。",
                   "可比较 VAE 和 VAE-GAN 的消融结果。")
    case.replies.append({"answer": answer, "citations": []})
    result = case.send("为什么作者用 GAN？如果改成 VAE 呢？", ids=ids)
    assert result["answer"] == answer and "消融" in result["answer"] and "无法核实" in result["answer"]
    assert not result["sources"] and result["citations"] == []
    assert result["mode"].startswith("通用分析 · 无论文依据")
    assert json.loads(case.calls[0][0][-1]["content"])["evidence"] == []
    assert case.db.messages(case.sid)[-1]["content"] == answer


def test_ambiguous_followup_and_strict_mode(case):
    boundary = "本轮原文只提到作者使用了 GAN，没有给出温度范围，无法核实。 [1]"
    case.replies.extend([{"intent": "chat", "answer": "我能解释常见算法。"},
                         {"intent": "fact", "query": "EIS 测试实验条件"}, full(boundary, "S1-1")])
    assert case.send("你能帮我做点啥？")["answer"] == "我能解释常见算法。"
    assert not case.searches
    followed = case.send("温度范围呢？")
    assert followed["answer"] == boundary and followed["sources"][0]["page"] == 1
    assert case.searches[0][0] == "EIS 测试实验条件"
    case.hits.clear()
    assert case.send("什么是 GPR？", strict=True)["answer"] == REFUSAL
    assert case.send("仅根据论文分析方法的局限性")["answer"] == REFUSAL
    assert len(case.calls) == 3


def test_indirect_references():
    history = [{"role": "user", "content": "这篇论文采用了什么模型？"}]
    assert classify("它的输入呢？", history, selected=True) == Intent.FACT
    assert classify("这个方法有什么缺点？", history, selected=True) == Intent.MIXED
    assert classify("你好，这篇论文的 RMSE 是多少？", history, selected=True) == Intent.FACT
    assert classify("什么是 GPR？", history, selected=True) == Intent.CHAT


@pytest.mark.parametrize("bad", [
    # 旧 items/background/analysis 结构不再是合法回复。
    {"items": [{"text": "基于虚构数据的推断", "refs": [1], "quotes": ["bogus"]}],
     "background": "虚构背景", "analysis": "虚构分析"},
    # 分析分栏不得用引用编号给自己的推断背锅。
    full(mixed("论文采用 GAN。 [1]", "基于虚构数据的推断 [1]"), "S1-1"),
    # 数值与所引原句不符。
    full(mixed("测试集 RMSE 为 0.133。 [1]", "基于虚构数据的推断"), "S1-2"),
])
def test_invalid_mixed_draft_is_rewritten_without_showing_unverified_content(case, bad):
    rewritten = mixed("论文采用 GAN。 [1]", "可做对照实验。")
    case.replies.extend([bad, full(rewritten, "S1-1")])
    result = case.send("作者为什么选择 GAN？只用 VAE 行不行？")
    assert result["answer"] == rewritten and "未通过原文校验" not in result["answer"]
    assert "虚构" not in result["answer"] and "0.133" not in result["answer"]
    assert result["answer"].count("[1]") == 1 and len(result["sources"]) == 1
    assert len(case.calls) == 2
    retry, structured = case.calls[1]
    assert structured and len(retry) == 2 and retry[1]["role"] == "user"
    assert prompts.FULL_ANSWER_REWRITE in retry[0]["content"]
    payload = json.loads(retry[1]["content"])
    assert payload["question"] == "作者为什么选择 GAN？只用 VAE 行不行？" and payload["history"] == []
    draft = bad.get("answer") or json.dumps(bad, ensure_ascii=False)
    assert payload["previous_answer"] == draft and payload["previous_errors"]
    assert payload["evidence"][0]["sentences"]["S1-1"] == "The authors used a GAN."
    assert case.db.messages(case.sid)[-1]["content"] == rewritten


def test_invalid_reference_is_rewritten_and_never_falls_back_to_local_excerpt(case):
    bad = {"answer": "虚构结论。 [5]", "citations": [{"refs": [5], "spans": ["S1-1"]}]}
    valid = "论文采用 GAN。 [1]"
    case.replies.extend([bad, full(valid, "S1-1")])
    result = case.send("作者为什么选择 GAN？", strict=True)
    assert result["answer"] == valid and result["mode"].startswith("原文核实")
    assert "虚构" not in result["answer"] and "The authors used a GAN" not in result["answer"]
    errors = json.loads(case.calls[1][0][-1]["content"])["previous_errors"]
    assert any("不存在的引用编号" in error for error in errors)
    # 整稿重写仍无效：只给独立失败提示，不展示任何一稿，也不回退本地摘录。
    case.replies.extend([bad, bad])
    failed = case.send("作者为什么选择 GAN？", strict=True)
    assert failed["mode"] == "回答未完成" and not failed["sources"] and len(case.calls) == 4
    assert failed["answer"].startswith("模型回答未通过原文校验，未展示未通过稿。")
    assert "虚构" not in failed["answer"] and "The authors used a GAN" not in failed["answer"]
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == failed["answer"] and stored["mode"] == "回答未完成"


def test_switch_topic_with_documents_selected(case):
    boundary = "论文采用 GAN，但未说明输入特征，无法核实。 [1]"
    case.replies.extend([full("测试集 RMSE 为 0.024。 [1]", "S1-2"),
                         "GPR 是高斯过程回归。", full(boundary, "S1-1")])
    assert case.send("这篇论文的 RMSE 是多少？")["answer"] == "测试集 RMSE 为 0.024。 [1]"
    assert "高斯过程回归" in case.send("什么是 GPR？")["answer"]
    assert case.send("这篇论文的输入特征有哪些？")["answer"] == boundary
    assert len(case.searches) == 2 and "GPR" not in case.searches[-1][0]


def test_greeting_without_online_service(case):
    assert "你好" in case.send("你好", online=False)["answer"]
    assert "你好" in case.send("hi", ids=[], online=False)["answer"]
    assert not case.calls and not case.searches


@pytest.mark.parametrize("strict", [True, False])
def test_contribution_question_uses_paper_without_planner(case, strict):
    case.hits[0].update(page=11, excerpt="主要贡献如下：\n(1) 构建跨工况数据集。")
    answer = "作者列出的主要贡献是构建了跨工况数据集。 [1]"
    case.replies.append(full(answer, "S1-1"))
    result = case.send("论文有哪些创新点", strict=strict)
    assert len(case.calls) == 1 and case.searches[0][0] == "论文有哪些创新点"
    assert "作者列出的主要贡献" in case.calls[0][0][0]["content"]
    assert result["answer"] == answer and result["citations"] == [{"refs": [1], "spans": ["S1-1"]}]
    assert result["sources"][0]["page"] == 11 and result["mode"].startswith("原文核实")


def test_unrelated_numbered_sentences_are_not_contributions(case):
    case.hits[0].update(excerpt="实验流程如下：\n(1) 采集数据。\n(2) 训练模型。")
    online = "原文只描述了实验流程，没有列出作者贡献，无法核实创新点。 [1]"
    case.replies.append(full(online, "S1-1"))
    result = case.send("作者的主要贡献是什么？", strict=True)
    assert result["answer"] == online and result["sources"][0]["page"] == 1
    assert "作者列出的贡献" not in result["answer"]
    # 离线模式由程序抽取贡献列表：编号句子不是作者贡献时，不得冠以作者贡献的标题。
    offline = case.send("作者的主要贡献是什么？", online=False)
    assert offline["mode"] == "本地摘录" and "作者列出的贡献" not in offline["answer"]


def test_ambiguous_question_can_trigger_mixed_search(case):
    answer = mixed("原文只说明作者使用了 GAN，未讨论只用 VAE 是否可行，无法核实。 [1]",
                   "可比较不同损失函数。")
    case.replies.extend([{"intent": "mixed", "query": "GAN model selection"}, full(answer, "S1-1")])
    result = case.send("只用 VAE 行不行？")
    assert case.searches == [("GAN model selection", ["p"])]
    assert result["answer"] == answer and "比较不同损失函数" in result["answer"]
    assert result["mode"].startswith("综合分析")
    assert result["citations"] == [{"refs": [1], "spans": ["S1-1"]}] and result["sources"][0]["page"] == 1


def test_general_explanation_is_not_a_source_only_request(case):
    case.replies.append("GPR 是一种回归方法。")
    assert "回归方法" in case.send("请明确说明什么是 GPR。")["answer"]
    assert not case.searches
    assert classify("作者是否明确说明了为什么用 GAN？", [], selected=True) == Intent.FACT
    assert classify("这篇论文的 RMSE 是多少？写一段计算 RMSE 的 Python 代码。", [],
                    selected=True) == Intent.MIXED


def test_strict_inputs_cite_sentences_without_retyping_pdf(case):
    case.hits[0].update(page=9, excerpt="训练集另行划分。门控网络接收40×3矩阵；专家网络接收1×8向量。")
    answer = "门控网络的输入为 40 × 3。 [1]\n\n专家网络的输入为 1x8。 [1]"
    case.replies.append(full(answer, "S1-2", "S1-3"))
    result = case.send("这篇论文使用了哪些输入特征？", strict=True)
    payload = json.loads(case.calls[0][0][-1]["content"])
    assert payload["evidence"][0]["sentences"]["S1-2"] == "门控网络接收40×3矩阵；"
    assert result["answer"] == answer and result["mode"].startswith("原文核实")
    assert result["citations"] == [{"refs": [1], "spans": ["S1-2"]}, {"refs": [1], "spans": ["S1-3"]}]
    assert len(result["sources"]) == 1 and result["sources"][0]["page"] == 9
    assert "训练集" not in result["sources"][0]["excerpt"]
    stored = case.db.messages(case.sid)[-1]
    assert stored["content"] == answer and "1×8" in stored["sources"][0]["excerpt"]


@pytest.mark.parametrize(("claim", "citation"), [
    ("无效编号。", {"refs": [1], "spans": ["S2-1"]}),
    ("伪造结果为 0.133。", {"refs": [1], "spans": ["S1-2"]}),
    ("输入为 20×4。", {"refs": [1], "spans": ["S1-1"]}),
    ("无法核实的内容。", {"refs": [2], "spans": ["S1-1"]}),
])
def test_any_invalid_citation_rejects_whole_draft_and_rewrites(case, claim, citation):
    draft = "使用 GAN。 [1]\n\n" + claim + " [1]"
    case.replies.extend([{"answer": draft,
                          "citations": [{"refs": [1], "spans": ["S1-1"]}, citation]},
                         full("使用 GAN。 [1]", "S1-1")])
    result = case.send("这篇论文采用了什么模型？", strict=True)
    assert result["answer"] == "使用 GAN。 [1]" and "已省略" not in result["answer"]
    assert claim not in result["answer"] and result["sources"][0]["excerpt"] == "The authors used a GAN."
    assert len(case.calls) == 2
    payload = json.loads(case.calls[1][0][-1]["content"])
    assert payload["previous_answer"] == draft and payload["previous_errors"]


def test_missing_span_cannot_supply_numbers_from_another_sentence(case):
    raw = json.dumps({"items": [{"text": "RMSE 为 0.024。", "spans": ["S1-1"]}]})
    with pytest.raises(InvalidAnswer):
        validate(raw, case.hits)
    with pytest.raises(InvalidAnswer, match="0.024"):
        validate_full_answer(json.dumps(full("RMSE 为 0.024。 [1]", "S1-1")), case.hits)


def test_invalid_draft_is_rewritten_once_with_full_original_and_errors(case):
    draft = "测试集 RMSE 为 0.133。 [1]\n\n\n  作者使用了 GAN。 [1]  \n"
    rewritten = "测试集 RMSE 为 0.024。 [1]"
    case.replies.extend([{"answer": draft,
                          "citations": [{"refs": [1], "spans": ["S1-2"]}, {"refs": [1], "spans": ["S1-1"]}]},
                         full(rewritten, "S1-2")])
    result = case.send("这篇论文的 RMSE 是多少？")
    assert result["answer"] == rewritten and result["citations"] == [{"refs": [1], "spans": ["S1-2"]}]
    assert len(case.calls) == 2 and all(structured for _, structured in case.calls)
    system, user = case.calls[1][0]
    assert prompts.FULL_ANSWER_REWRITE in system["content"] and user["role"] == "user"
    payload = json.loads(user["content"])
    assert payload["previous_answer"] == draft  # 完整原稿：不截断、不去空行或首尾空白
    assert payload["previous_errors"] and any("0.133" in error for error in payload["previous_errors"])
    assert payload["evidence"][0]["sentences"]["S1-2"] == "The test RMSE was 0.024."
    assert case.db.messages(case.sid)[-1]["content"] == rewritten


@pytest.mark.parametrize("bad", [
    full("测试集 RMSE 为 0.133。 [1]", "S1-2"),
    {"items": [{"text": "测试集 RMSE 为 0.133。", "refs": [1], "quotes": ["The test RMSE was 0.024."]}]},
    {"answer": "测试集 RMSE 为 0.133。", "citations": []},
])
def test_two_invalid_drafts_return_independent_notice_without_draft_or_local_excerpt(case, bad):
    case.replies.extend([bad, bad])
    result = case.send("这篇论文的 RMSE 是多少？")
    assert result["mode"] == "回答未完成" and not result["sources"]
    assert result["answer"] == "模型回答未通过原文校验，未展示未通过稿。请重试或换一种问法。"
    assert "0.133" not in result["answer"] and "The authors used a GAN" not in result["answer"]
    assert len(case.calls) == 2 and case.calls[1][1]
    stored = case.db.messages(case.sid)[-1]
    assert stored["mode"] == "回答未完成" and stored["content"] == result["answer"]


def test_agentic_invalid_drafts_stop_after_rewrite_within_call_budget(case):
    bad = full("测试集 RMSE 为 0.133。 [1]", "S1-2")
    case.replies.extend([{"intent": "paper", "queries": ["RMSE"], "direct_answer": ""}, bad, bad])
    result = case.send("这篇论文的 RMSE 是多少？", agentic=True)
    assert result["mode"] == "智能研读 · 回答未完成" and result["model_calls"] == 3
    assert len(case.calls) == 3 and not result["sources"] and not result.get("diagram")
    assert "未通过原文校验" in result["answer"] and "0.133" not in result["answer"]
    assert "本地摘录" not in result["answer"] and case.db.messages(case.sid)[-1]["content"] == result["answer"]


def test_offline_excerpt_keeps_shapes_and_online_never_falls_back_to_it(case):
    formula = "；".join("f" + str(i) for i in range(60))
    case.hits[0].update(page=9, excerpt=f"门控网络使用X1=[{formula}]，数据为40×3矩阵；"
                                       f"专家网络使用X2=[{formula}]，数据为1×8向量。")
    offline = case.send("论文的输入特征有哪些？", online=False, strict=True)
    assert offline["mode"] == "本地摘录"
    assert "40×3" in offline["answer"] and "1×8" in offline["answer"]
    assert formula not in offline["answer"] and formula in offline["sources"][0]["excerpt"]
    # 在线无效稿绝不回退到本地摘录：整稿重写仍失败后只给独立提示。
    bad = {"answer": "错误结论。 [1]", "citations": [{"refs": [1], "spans": ["S4-2"]}]}
    case.replies.extend([bad, bad])
    online = case.send("论文的输入特征有哪些？", strict=True)
    assert online["mode"] == "回答未完成" and not online["sources"] and len(case.calls) == 2
    assert "40×3" not in online["answer"] and "1×8" not in online["answer"]
    assert "错误结论" not in online["answer"] and "本地摘录" not in online["mode"]
