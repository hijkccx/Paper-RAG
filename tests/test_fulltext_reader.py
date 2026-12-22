"""全文读取器测试：只用合成文本块和假索引，不读取真实论文、.local 或 .env。"""
import copy
from threading import RLock
from types import SimpleNamespace

import pytest

from src.fulltext_reader import (
    DEFAULT_FULLTEXT_BUDGET, build_fulltext_bundle, merge_overlap, spread_order)

WORDS = ["阻抗", "特征", "提取", "模型", "分类", "训练", "样本", "精度", "预测", "寿命"]


def page_text(seed, length):
    """每句带唯一编号，避免周期性文本造成假重叠。"""
    parts, index = [], 0
    while sum(map(len, parts)) < length:
        parts.append(f"第{seed}-{index}句研究{WORDS[index % len(WORDS)]}。")
        index += 1
    return "".join(parts)[:length]


def split_text(text, size=120, overlap=50):
    """模拟切块器：相邻块重叠 overlap 个字符，与真实索引一样只保留块文本。"""
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return pieces


def make_chunks(papers, size=120, overlap=50, shuffle=False):
    """papers: {paper_id: (filename, [页文本, ...])} → [(chunk_id, 文本, 元数据)]，块编号规则与真实入库一致。"""
    rows = []
    for pid, (filename, pages) in papers.items():
        counter = 0
        for number, text in enumerate(pages, 1):
            for piece in split_text(text, size, overlap):
                rows.append((f"{pid}:{counter}", piece,
                             {"paper_id": pid, "filename": filename, "page": number}))
                counter += 1
    if shuffle:
        rows.reverse()
    return rows


class FakeCollection:
    """模仿 Chroma 的 get：支持 where $in 与 offset/limit 分页；paging=False 时忽略分页参数。"""

    def __init__(self, rows, paging=True):
        self.rows = {cid: (text, dict(meta)) for cid, text, meta in rows}
        self.paging = paging
        self.calls = []

    def get(self, where=None, include=None, offset=0, limit=None):
        if not self.paging:
            offset, limit = 0, None
        wanted = set(where["paper_id"]["$in"]) if where else None
        rows = [(cid, text, meta) for cid, (text, meta) in self.rows.items()
                if wanted is None or meta.get("paper_id") in wanted]
        window = rows[offset:offset + limit] if limit else rows[offset:]
        self.calls.append({"where": copy.deepcopy(where), "offset": offset, "limit": limit})
        return {"ids": [cid for cid, _, _ in window],
                "documents": [text for _, text, _ in window],
                "metadatas": [dict(meta) for _, _, meta in window]}


class NoPagingCollection(FakeCollection):
    """不接受 offset/limit 参数的最简假索引。"""

    def get(self, where=None, include=None):
        return super().get(where=where, include=include)


class BrokenCollection:
    def __init__(self, error):
        self.error = error

    def get(self, **kwargs):
        raise self.error


class CountingLock:
    def __init__(self):
        self.entered = 0

    def __enter__(self):
        self.entered += 1

    def __exit__(self, *exc):
        return False


def fake_library(rows, paging=True, lock=True):
    col = FakeCollection(rows, paging=paging)
    library = SimpleNamespace(store=SimpleNamespace(col=col))
    if lock:
        library.lock = RLock()
    return library, col


def test_pages_rebuilt_in_order_without_overlap_duplicates():
    pid = "a" * 64
    pages = [page_text(1, 700), page_text(2, 650), page_text(3, 540)]
    library, col = fake_library(make_chunks({pid: ("synthetic.pdf", pages)}, shuffle=True))
    bundle = build_fulltext_bundle(library, [pid])
    assert bundle["complete"] is True and bundle["reason"] is None
    assert [source["number"] for source in bundle["sources"]] == [1, 2, 3]
    assert [source["page"] for source in bundle["sources"]] == [1, 2, 3]
    assert [source["excerpt"] for source in bundle["sources"]] == pages  # 整页重建，重叠只保留一次
    assert bundle["used_chars"] == bundle["available_chars"] == sum(map(len, pages))
    assert bundle["omitted_pages"] == 0
    first = bundle["sources"][0]
    assert first["paper_id"] == pid and first["filename"] == "synthetic.pdf"
    assert first["chunk_id"] == f"fulltext:{pid}:1" and first["score"] == 1.0
    assert first["first_chunk_id"] == f"{pid}:0"
    total = sum(map(len, pages))
    assert bundle["papers"] == [{"paper_id": pid, "filename": "synthetic.pdf", "pages": 3,
                                 "included_pages": 3, "omitted_pages": 0, "chars": total,
                                 "used_chars": total, "status": "complete"}]
    assert col.calls[0]["where"] == {"paper_id": {"$in": [pid]}}


def test_merge_overlap_rules():
    assert merge_overlap("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "PQRSTUVWXYZ0123456789") == "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    # 过短的重叠视为巧合（例如 3 个字），不合并以免误删原文。
    assert merge_overlap("甲乙丙丁戊己庚辛壬癸子丑", "癸子丑寅卯") == "甲乙丙丁戊己庚辛壬癸子丑癸子丑寅卯"
    # 没有重叠：中文直接衔接，英文在词句边界补回被去掉的空白。
    assert merge_overlap("句子一。", "句子二。") == "句子一。句子二。"
    assert merge_overlap("Sentence one.", "Sentence two follows.") == "Sentence one. Sentence two follows."
    assert merge_overlap("LSTM", "网络") == "LSTM网络"
    assert merge_overlap("", "abc") == "abc" and merge_overlap("abc", "") == "abc"
    # 过短的重叠视为巧合；搜索窗口之外的重叠不处理。
    assert merge_overlap("值。", "。") == "值。。"
    assert merge_overlap("甲" * 30, "甲" * 30, max_overlap=5) == "甲" * 60


def test_spread_order_covers_every_page():
    assert spread_order(0) == [] and spread_order(1) == [0]
    assert spread_order(8) == [0, 7, 4, 2, 6, 1, 3, 5]
    assert sorted(spread_order(13)) == list(range(13))


def test_sources_follow_selection_order_then_page_order():
    papers = {"zeta": ("z.pdf", [page_text(1, 300), page_text(2, 300)]),
              "alpha": ("a.pdf", [page_text(3, 300)])}
    library, _ = fake_library(make_chunks(papers, shuffle=True))
    bundle = build_fulltext_bundle(library, ["zeta", "alpha"])
    assert [(s["paper_id"], s["page"]) for s in bundle["sources"]] == [("zeta", 1), ("zeta", 2), ("alpha", 1)]
    assert [s["number"] for s in bundle["sources"]] == [1, 2, 3]
    assert bundle["complete"] and bundle["used_chars"] == 900


def test_over_budget_keeps_whole_pages_within_budget():
    pid = "b" * 64
    pages = [page_text(n, 1000) for n in range(1, 31)]  # 30000 字符 > 24000
    library, _ = fake_library(make_chunks({pid: ("long.pdf", pages)}))
    bundle = build_fulltext_bundle(library, [pid], budget=DEFAULT_FULLTEXT_BUDGET)
    assert bundle["complete"] is False and bundle["reason"] == "over_budget"
    assert bundle["used_chars"] <= DEFAULT_FULLTEXT_BUDGET < bundle["available_chars"]
    assert bundle["used_chars"] == sum(len(s["excerpt"]) for s in bundle["sources"])
    assert bundle["omitted_pages"] == 30 - len(bundle["sources"]) == 6
    full = {n + 1: text for n, text in enumerate(pages)}
    assert all(s["excerpt"] == full[s["page"]] for s in bundle["sources"])  # 不截断单页
    assert [s["page"] for s in bundle["sources"]] == sorted(s["page"] for s in bundle["sources"])
    assert [s["number"] for s in bundle["sources"]] == list(range(1, 25))
    assert bundle["papers"][0]["included_pages"] == 24 and bundle["papers"][0]["omitted_pages"] == 6
    assert bundle["papers"][0]["status"] == "partial"


def test_budget_is_shared_fairly_across_papers():
    ids = ["p1", "p2", "p3"]
    papers = {pid: (f"{pid}.pdf", [page_text(i, 600) for i in range(10)]) for i, pid in enumerate(ids)}
    library, _ = fake_library(make_chunks(papers), paging=False)
    bundle = build_fulltext_bundle(library, ids, budget=10000)
    counts = [paper["included_pages"] for paper in bundle["papers"]]
    assert [paper["paper_id"] for paper in bundle["papers"]] == ids
    assert bundle["complete"] is False and bundle["used_chars"] <= 10000
    assert sum(counts) == len(bundle["sources"]) == 16
    assert max(counts) - min(counts) <= 1 and min(counts) > 0


def test_every_paper_gets_a_representative_page_before_filling():
    papers = {"big": ("big.pdf", [page_text(i, 5000) for i in range(10)]),
              "small": ("small.pdf", [page_text(10 + i, 300) for i in range(10)])}
    library, _ = fake_library(make_chunks(papers))
    bundle = build_fulltext_bundle(library, ["big", "small"], budget=8000)
    by_id = {paper["paper_id"]: paper for paper in bundle["papers"]}
    assert bundle["complete"] is False and bundle["used_chars"] == 8000
    assert by_id["big"]["included_pages"] == 1 and by_id["big"]["omitted_pages"] == 9
    assert by_id["small"]["included_pages"] == 10 and by_id["small"]["omitted_pages"] == 0


def test_page_larger_than_budget_is_skipped_not_truncated():
    pid = "c" * 64
    pages = [page_text(1, 3000), page_text(2, 30000), page_text(3, 3000)]
    library, _ = fake_library(make_chunks({pid: ("mixed.pdf", pages)}))
    bundle = build_fulltext_bundle(library, [pid], budget=24000)
    assert [s["page"] for s in bundle["sources"]] == [1, 3]
    assert bundle["omitted_pages"] == bundle["papers"][0]["omitted_pages"] == 1
    assert bundle["used_chars"] == 6000 and bundle["available_chars"] == 36000
    assert bundle["complete"] is False
    nothing = build_fulltext_bundle(library, [pid], budget=100)
    assert nothing["sources"] == [] and nothing["used_chars"] == 0 and nothing["omitted_pages"] == 3


def test_inputs_and_index_are_not_modified():
    ids = ["d" * 64, "d" * 64, "e" * 64]
    rows = make_chunks({"d" * 64: ("d.pdf", [page_text(1, 500)]), "e" * 64: ("e.pdf", [page_text(2, 500)])})
    library, col = fake_library(rows)
    before_rows, before_ids, before_state = copy.deepcopy(rows), list(ids), copy.deepcopy(col.rows)
    bundle = build_fulltext_bundle(library, ids, budget=500)
    assert ids == before_ids and rows == before_rows and col.rows == before_state
    assert [paper["paper_id"] for paper in bundle["papers"]] == ["d" * 64, "e" * 64]
    assert bundle["used_chars"] <= 500 and not bundle["complete"]


def test_paper_without_chunks_or_empty_selection_is_incomplete_not_error():
    library, _ = fake_library(make_chunks({"f" * 64: ("one.pdf", [page_text(1, 400)])}))
    bundle = build_fulltext_bundle(library, ["f" * 64, "0" * 64])
    assert bundle["complete"] is False and bundle["reason"] == "no_chunks"
    assert [s["page"] for s in bundle["sources"]] == [1] and bundle["used_chars"] == 400
    assert {paper["status"] for paper in bundle["papers"]} == {"complete", "no_chunks"}
    assert bundle["omitted_pages"] == 0
    empty = build_fulltext_bundle(library, [])
    assert empty["complete"] is False and empty["sources"] == [] and empty["used_chars"] == 0
    assert empty["reason"] == "empty_selection"


def test_paging_and_simple_fakes_do_not_duplicate_pages():
    pid = "p" * 64
    pages = [page_text(n, 900) for n in range(1, 26)]
    rows = make_chunks({pid: ("paged.pdf", pages)})
    assert len(rows) > 256
    library, col = fake_library(rows)
    bundle = build_fulltext_bundle(library, [pid])
    assert bundle["complete"] and [s["excerpt"] for s in bundle["sources"]] == pages
    assert [call["offset"] for call in col.calls] == list(range(0, len(rows), 256))
    for simple in (fake_library(rows, paging=False)[0],
                   SimpleNamespace(store=SimpleNamespace(col=NoPagingCollection(rows)))):
        again = build_fulltext_bundle(simple, [pid])
        assert again["complete"] and [s["excerpt"] for s in again["sources"]] == pages


def test_store_failure_is_reported_without_internal_details():
    col = BrokenCollection(RuntimeError("C:/secret/.local/chroma_db"))
    bundle = build_fulltext_bundle(SimpleNamespace(store=SimpleNamespace(col=col), lock=RLock()), ["a" * 64])
    assert bundle["complete"] is False and bundle["reason"] == "read_failed"
    assert bundle["sources"] == [] and bundle["papers"][0]["status"] == "read_failed"
    assert "secret" not in " ".join(bundle["warnings"]) and ".local" not in " ".join(bundle["warnings"])


def test_library_lock_is_held_while_reading():
    library, _ = fake_library(make_chunks({"g" * 64: ("g.pdf", [page_text(1, 300)])}), lock=False)
    lock = CountingLock()
    library.lock = lock
    assert build_fulltext_bundle(library, ["g" * 64])["complete"] is True
    assert lock.entered == 1


def test_invalid_budget_is_rejected():
    with pytest.raises(ValueError):
        build_fulltext_bundle(SimpleNamespace(), ["x"], budget=-1)
    with pytest.raises(ValueError):
        build_fulltext_bundle(SimpleNamespace(), ["x"], budget="much")
