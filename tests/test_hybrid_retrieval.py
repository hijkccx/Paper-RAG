"""只用合成文本、向量和 pytest 临时目录验证混合检索，不加载真实模型或论文。"""
import math

from config import Settings
from src.database import Database
from src.hybrid_retriever import BM25Index, rerank_candidates, rrf_fuse, tokenize
from src.library import Library
from src.retriever import contextualize, retrieve


class HybridEncoder:
    def query(self, text):
        return [1.0, 0.0, 0.0]

    def passages(self, texts):
        return [self.query(text) for text in texts]


def _chunk(cid, text, score=0.0):
    return {"chunk_id": cid, "paper_id": cid.split(":")[0], "filename": "synthetic.pdf",
            "page": 1, "excerpt": text, "score": score}


def _library(tmp_path):
    cfg = Settings(data=tmp_path)
    library = Library(cfg, Database(tmp_path), HybridEncoder())
    common = "A dense-only candidate describes calm gardens."
    lexical = "Method: QuantumX 427 first preprocesses input, then predicts output."
    library.db.record_paper("p", "p.pdf", 2, 4, cfg.index_name)
    library.db.record_paper("other", "other.pdf", 1, 1, cfg.index_name)
    library.store.write("p", "p.pdf", 0, [
        (1, common),
        (1, lexical),
        (2, lexical),
        (2, "References\n[1] QuantumX 427 is available at https://example.invalid"),
    ], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    library.store.write("other", "other.pdf", 0, [(1, common)], [[1.0, 0.0, 0.0]])
    return library


def test_tokenize_chinese_english_terms_and_numbers():
    tokens = tokenize("阻抗谱 Impedance GPR-Model E5 70.5% 70 %")
    assert {"阻", "抗", "谱", "阻抗", "抗谱"}.issubset(tokens)
    assert {"impedance", "gpr-model", "gpr", "model", "e5"}.issubset(tokens)
    assert {"70.5%", "70.5", "70%", "70"}.issubset(tokens)
    assert "Impedance" not in tokens


def test_bm25_exact_english_number_and_chinese_recall():
    index = BM25Index([
        _chunk("a", "QuantumX uses 70% of cycles for training."),
        _chunk("b", "A different model uses 50% of cycles."),
        _chunk("c", "阻抗谱提取欧姆电阻和电荷转移电阻。"),
    ])
    english = index.search("quantumx 70%", 2)
    assert english[0][0] == "a"
    assert english[0][1] > 0
    assert index.search("阻抗", 1)[0][0] == "c"
    assert index.search("missing", 5) == []
    assert [cid for cid, _ in index.search("cycles", 1)] == ["a"]


def test_rrf_combines_complementary_rankings_and_deduplicates():
    fused = rrf_fuse([
        [("a", 0.9), ("b", 0.8), ("a", 0.7)],
        [("b", 20.0), ("c", 10.0)],
    ])
    assert fused[0][0] == "b"
    assert abs(dict(fused)["b"] - (1 / 61 + 1 / 62)) < 1e-12
    assert len({cid for cid, _ in fused}) == 3
    assert {cid for cid, _ in fused} == {"a", "b", "c"}


def test_multifeature_rerank_has_explanations_and_noise_penalty():
    lexical = _chunk("lexical", "Method: QuantumX 427 first takes input then predicts output.", 0.2)
    dense = _chunk("dense", "An unrelated but semantically selected passage.", 0.9)
    noise = _chunk("noise", "QuantumX 427 data availability: https://example.invalid", 1.0)
    hits = rerank_candidates(
        [dense, noise, lexical], "QuantumX 427",
        rankings=[[("dense", 0.9), ("noise", 1.0), ("lexical", 0.2)],
                  [("noise", 8.0), ("lexical", 9.0)]],
        bm25_scores={"noise": 8.0, "lexical": 9.0},
    )
    assert hits[0]["chunk_id"] == "lexical"
    assert hits[0]["score"] == 0.2  # 重排分不覆盖原 dense 分数。
    required = {"rrf", "bm25", "dense", "query_coverage", "method_support", "noise_penalty"}
    for hit in hits:
        assert required <= hit["retrieval_explain"].keys()
        assert hit["retrieval_score"] == hit["retrieval_explain"]["final_score"]
    by_id = {hit["chunk_id"]: hit for hit in hits}
    assert by_id["lexical"]["retrieval_explain"]["query_coverage"] > 0
    assert by_id["lexical"]["retrieval_explain"]["method_support"] > 0
    assert by_id["noise"]["retrieval_explain"]["noise_penalty"] > 0


def test_retrieve_independent_recall_scope_topk_dedup_noise_and_threshold(tmp_path, monkeypatch):
    library = _library(tmp_path)
    original_scan = library.store.scan

    def dense_without_lexical(vectors, scope):
        # 模拟 ANN 截断：BM25 必须能独立补回 dense 候选之外的精确术语块。
        return (row for row in original_scan(vectors, scope) if row["chunk_id"] != "p:1")

    monkeypatch.setattr(library.store, "scan", dense_without_lexical)
    hits = retrieve(library, "QuantumX 427", ["p"], 5, -1)
    ids = {hit["chunk_id"] for hit in hits}
    assert "p:1" in ids       # BM25 独有召回。
    assert "p:0" in ids       # dense 独有召回仍然保留。
    assert "p:3" not in ids   # 参考文献噪声仍由既有正文过滤剔除。
    assert len(ids) == len(hits)
    assert len({hit["excerpt"] for hit in hits}) == len(hits)  # p:1/p:2 重复文本只留一条。
    assert all(hit["paper_id"] == "p" for hit in hits)
    assert [hit["number"] for hit in hits] == list(range(1, len(hits) + 1))
    assert all("retrieval_explain" in hit for hit in hits)

    assert len(retrieve(library, "QuantumX 427", ["p"], 1, -1)) == 1
    high_threshold = retrieve(library, "QuantumX 427", ["p"], 5, 0.95)
    assert "p:1" not in {hit["chunk_id"] for hit in high_threshold}

    other = retrieve(library, "QuantumX 427", ["other"], 5, -1)
    assert other and all(hit["paper_id"] == "other" for hit in other)
    assert "p:1" not in {hit["chunk_id"] for hit in other}


def test_compare_preserves_per_paper_quota_even_with_identical_text(tmp_path):
    library = _library(tmp_path)
    hits = retrieve(library, "QuantumX 427", ["p", "other"], 1, 0.7, compare=True)
    assert len(hits) == 2
    assert {hit["paper_id"] for hit in hits} == {"p", "other"}
    assert hits[0]["excerpt"] == hits[1]["excerpt"]
    assert [hit["number"] for hit in hits] == [1, 2]


def test_contribution_priority_and_high_threshold_remain_compatible(tmp_path):
    class ContributionEncoder:
        def query(self, text):
            return [0.0, 1.0, 0.0]

    cfg = Settings(data=tmp_path)
    library = Library(cfg, Database(tmp_path), ContributionEncoder())
    chunks = [(page, "期刊固定页眉") for page in range(1, 4)]
    chunks += [
        (1, "摘要：研究多种工况下的测量。"),
        (4, "结论\n本文提出测量方案，主要贡献如下：\n(1) 建立多工况数据集。"),
        (5, "(2) 提取可重复测量的特征。"),
        (5, "参考文献：\n[1] 其他工作。"),
    ]
    library.store.write("p", "contribution.pdf", 0, chunks, [
        [0.0, 1.0, 0.0] if text == "期刊固定页眉" else [0.6, 0.8, 0.0]
        for _, text in chunks
    ])
    library.db.record_paper("p", "contribution.pdf", 5, len(chunks), cfg.index_name)
    hits = retrieve(library, "论文有哪些创新点", ["p"], 5, 0.7)
    assert hits[0]["page"] == 4
    assert {hit["page"] for hit in hits[:2]} == {4, 5}
    assert all("固定页眉" not in hit["excerpt"] and "参考文献" not in hit["excerpt"]
               for hit in hits)
    assert len(retrieve(library, "论文有哪些创新点", ["p"], 1, 0.7)) == 1
    assert retrieve(library, "论文有哪些创新点", ["p"], 5, 0.95) == []


def _chroma_library_with_scores(tmp_path, papers):
    """建立带真实 Chroma store.col 的合成库，让每段原始余弦分恰好等于给定分数。"""
    cfg = Settings(data=tmp_path)
    library = Library(cfg, Database(tmp_path), HybridEncoder())
    for pid, parts in papers.items():
        chunks = [(3, text) for text, _ in parts]
        vectors = [[score, math.sqrt(max(0.0, 1.0 - score * score)), 0.0]
                   for _, score in parts]
        library.store.write(pid, f"{pid}.pdf", 0, chunks, vectors)
        library.db.record_paper(pid, f"{pid}.pdf", 3, len(chunks), cfg.index_name)
    return library


def test_hybrid_ranking_keeps_choice_followup_decision_rule_with_real_chroma(tmp_path):
    history = [{"role": "user", "content": "风速如何测量？"},
               {"role": "user", "content": "如何分组训练不同的专家分支？"},
               {"role": "assistant", "content": "上次模型未经验证的说法"}]
    query = contextualize("那部署的时候选哪一个？", history)
    library = _chroma_library_with_scores(tmp_path, {
        "a": [("我们讨论了专家分组的选择。", .9),
              ("按置信度选择得分较高的专家，并合并结果。", .86)],
    })
    assert library.store.col is not None
    hits = retrieve(library, query, ["a"], 1, .8)
    assert hits[0]["chunk_id"] == "a:1" and "得分" in hits[0]["excerpt"]
    assert "retrieval_explain" in hits[0]


def test_hybrid_ranking_keeps_partition_table_order_with_real_chroma(tmp_path):
    papers = {
        "a": [("按风向划分传感器。", .95), ("传感器按安装位置分组。", .94),
              ("划分的实际意义与成本。", .93), ("划分的前期准备。", .92),
              ("表8 的正号与负号表示相反方向。", .87),
              ("表8 4组传感器的温度\n10 2.1\n20 1.5", .86),
              ("20 1.5\n−20 3.0\n−10 1.0", .81)],
        "b": [("无关文档的分组方法。", .99)],
    }
    library = _chroma_library_with_scores(tmp_path, papers)
    assert library.store.col is not None
    question = "这4组怎么划分？"
    hits = retrieve(library, question, ["a"], 5, .8)
    assert [hit["chunk_id"] for hit in hits] == ["a:0", "a:1", "a:4", "a:5", "a:6"]
    assert [hit["number"] for hit in hits] == [1, 2, 3, 4, 5]
    assert [hit["chunk_id"] for hit in retrieve(library, question, ["a"], 2, .8)] == ["a:0", "a:1"]
    assert all(hit["score"] >= .84 for hit in retrieve(library, question, ["a"], 5, .84))
