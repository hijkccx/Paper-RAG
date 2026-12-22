"""不连接外部 API。测试目录、模拟 PDF 和正式文献库相互隔离。"""
import json
from dataclasses import replace
from tempfile import TemporaryDirectory

import pytest
import pymupdf
from config import Settings, ROOT
from src import llm_client
from src.citation import evidence_sentences, validate, InvalidAnswer, REFUSAL
from src.database import Database
from src.demo import demo_papers
from src.library import Library
from src.llm_client import ModelUnavailable
from src.pdf_parser import extract_pages
from src.rag_pipeline import ask
from src.retriever import contextualize, retrieve
from src.text_splitter import split_pages


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return list(text)


class StubEncoder:
    tokenizer = FakeTokenizer()
    limit = 512

    @staticmethod
    def query(text):
        if "无关" in text:
            return [0., 0., 1.]
        return [1., 0., 0.] if ("阻抗" in text or text == "impedance") else [0., 1., 0.]

    def passages(self, texts):
        return [self.query(text) for text in texts]


@pytest.fixture
def data_dir():
    # 使用项目内短路径，避免 Windows 的长临时目录影响 SQLite。
    (ROOT / ".local").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / ".local", ignore_cleanup_errors=True) as folder:
        from pathlib import Path
        yield Path(folder)


@pytest.fixture
def library(data_dir):
    cfg = Settings(data=data_dir / "testing")
    return Library(cfg, Database(cfg.data), StubEncoder())


def test_file_parsing():
    a, b = list(demo_papers())
    assert "阻抗" in extract_pages(a[1])[0]
    assert "remaining cycles" in extract_pages(b[1])[1]
    assert a == list(demo_papers())[0]
    with pytest.raises(ValueError):
        extract_pages(b"broken")
    with pymupdf.open() as doc:
        doc.new_page()
        with pytest.raises(ValueError, match="OCR"):
            extract_pages(doc.tobytes())


def test_two_columns_with_full_width_abstract_and_footer():
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((60, 80), "An abstract covering both columns of this research paper.", fontsize=14)
        for i in range(5):
            page.insert_text((40, 140 + i * 17), f"Left column method description {i}.")
            page.insert_text((325, 140 + i * 17), f"Right column feature description {i}.")
        page.insert_text((40, 785), "Journal footer")
        text = extract_pages(doc.tobytes())[0]
        assert text.index("abstract") < text.index("Left column method description 4.")
        assert text.index("description 4.") < text.index("Right column feature description 0.")
        assert text.index("Right column feature description 4.") < text.index("Journal footer")


def test_layout_upgrade_retains_history_scope_and_old_index(library):
    pid, _ = library.ingest(*next(demo_papers()))
    db, cfg = library.db, library.cfg
    sid = db.new_session([pid])
    ask(library, sid, "阻抗", [pid], cfg)
    before = db.messages(sid)
    paper = db.papers()[0]
    db.record_paper(pid, paper["name"], paper["pages"], paper["chunks"], cfg.previous_index_name)
    old = db.papers()[0]
    original = library.path(pid).read_bytes()
    library.path(pid).write_bytes(b"modified")
    with pytest.raises(ValueError, match="旧索引"):
        library.upgrade_layout(old)
    assert db.papers()[0] == old
    library.path(pid).write_bytes(original)
    assert library.upgrade_layout(old)
    assert not library.upgrade_layout(db.papers()[0])
    assert db.papers()[0]["index_name"] == cfg.index_name
    assert db.selection(sid) == [pid] and db.messages(sid) == before
    assert "旧索引" not in db.history(sid, [pid], 1)[-1]["content"]
    assert before[-1]["content"] != db.history(sid, [pid], 1)[-1]["content"]


def test_split_and_limits():
    cfg = Settings(chunk_size=40, overlap=5)
    parts = split_pages(["", "甲乙" * 40, "hello " * 10], StubEncoder(), cfg)
    assert {p for p, _ in parts} == {2, 3}
    assert max(len(t) for _, t in parts) <= 40
    assert all("甲" not in t for p, t in parts if p == 3)
    with pytest.raises(ValueError):
        Settings(chunk_size=80, overlap=80)
    assert cfg.index_name != replace(cfg, embedding="other").index_name


def test_selection_and_dedup(library):
    (name, raw), (other, pdf) = demo_papers()
    pid, fresh = library.ingest(name, raw)
    assert fresh
    assert library.ingest("copy.pdf", raw) == (pid, False)
    pid2, _ = library.ingest(name, pdf)
    assert len({p["name"] for p in library.db.papers()}) == 2
    assert not retrieve(library, "阻抗", [pid2], 5, .7)
    assert retrieve(library, "阻抗", [pid], 5, .7)[0]["page"] == 1
    hits = retrieve(library, "阻抗", [pid, pid2], 1, -1, True)
    assert {x["paper_id"] for x in hits} == {pid, pid2}
    with pytest.raises(ValueError):
        retrieve(library, "阻抗", [pid], 1, 0, True)
    with pytest.raises(ValueError):
        library.path("../name")


def test_contributions_beyond_top_k_and_across_pages(library, monkeypatch):
    cfg, db = library.cfg, library.db
    pid = "paper"
    chunks = [(page, "期刊固定页眉") for page in range(1, 15)]
    chunks += [(1, "摘要：研究多种工况下的测量。"),
               (14, "3 结论\n本文提出测量方案，主要贡献如下：\n(1) 建立多工况数据集。"),
               (14, "(2) 提取可重复测量的特征。"),
               (14, "2026 Vol.1 No.3 148"),
               (15, "期刊固定页眉"),
               (15, "(3) 用独立电芯验证方法。\n参考文献：\n[1] 其他作者提出的新模型。"),
               (15, "[2] 另一篇论文。")]
    # 刻意让页眉比贡献段有更高的余弦相似度。
    vectors = [[0., 1., 0.] if len(text) < 8 else [.6, .8, 0.] for _, text in chunks]
    library.store.write(pid, "synthetic.pdf", 0, chunks, vectors)
    db.record_paper(pid, "synthetic.pdf", 15, len(chunks), cfg.index_name)
    sid = db.new_session([pid])
    q = "论文有哪些创新点"

    def forbidden(*args, **kwargs):
        pytest.fail("Offline contribution extraction must not call the API.")

    # 在线路径已不再回退本地摘录；作者列出的贡献只在离线模式下由程序从原文抽取。
    monkeypatch.setattr(llm_client, "_complete", forbidden)
    result = ask(library, sid, q, [pid], cfg, online=False)
    assert result["mode"] == "本地摘录"
    assert "作者列出的贡献" in result["answer"]
    assert all(w in result["answer"] for w in ["建立多工况", "可重复测量", "独立电芯"])
    assert [s["page"] for s in result["sources"]] == [14, 14, 15]
    assert len(retrieve(library, q, [pid], 1, .7)) == 1
    assert not retrieve(library, q, [pid], 5, .95)
    for query in [q, "What are the main contributions?", "总结这篇论文", "具体测量方法"]:
        hits = retrieve(library, query, [pid], 5, .7)
        assert hits
        assert all(not any(t in h["excerpt"] for t in ("固定页眉", "参考文献", "另一篇论文", "Vol."))
                   for h in hits)


def test_contribution_scope_and_english_paper(library):
    cfg, db = library.cfg, library.db
    for pid in ("one", "two"):
        chunks = [(1, "Abstract: Details of the study."),
                  (3, f"Our main contributions are as follows:\n(1) We built dataset {pid}.")]
        library.store.write(pid, pid, 0, chunks, [[0., 1., 0.]] * 2)
        db.record_paper(pid, pid, 3, 2, cfg.index_name)
    q = "论文有哪些创新点"
    hits = retrieve(library, q, ["one"], 1, .7)
    assert hits[0]["paper_id"] == "one" and hits[0]["page"] == 3
    hits = retrieve(library, q, ["one", "two"], 1, .7, compare=True)
    assert [(s["paper_id"], s["page"]) for s in hits] == [("one", 3), ("two", 3)]


def test_session_and_snapshot(library):
    ids = [library.ingest(*paper)[0] for paper in demo_papers()]
    db, cfg = library.db, library.cfg
    sid = db.new_session(ids)
    other = db.new_session()
    ask(library, sid, "阻抗", ids, cfg)
    reopened = Database(cfg.data)
    assert reopened.selection(sid) == ids
    assert reopened.history(sid, ids[:1], 5) == []
    assert len(reopened.history(sid, ids, 5)) == 2
    assert reopened.messages(other) == []
    assert "阻抗" in contextualize("它的输入呢？", reopened.history(sid, ids, 5))
    snap = reopened.messages(sid)[-1]["sources"]
    assert snap[0]["page"] == 1
    library.remove(ids[0])
    assert reopened.selection(sid) == ids[1:]
    assert not library.path(ids[0]).exists()
    assert reopened.messages(sid)[-1]["sources"] == snap
    assert not library.store.search([1., 0., 0.], [ids[0]], 1)
    reopened.delete_session(sid)
    assert reopened.rows("SELECT * FROM citations") == []


@pytest.mark.parametrize("bad", ["{}", "x", '{"items":[{"text":"假引用","refs":[2]}]}',
                                   '{"items":[{"text":"错误 [3]","refs":[1]}]}',
                                   '{"items":[{"text":"缺失","refs":[]}]}'])
def test_ref_validation(bad):
    with pytest.raises(InvalidAnswer):
        validate(bad, [{"number": 1}])


def test_answer_modes(library):
    pid, _ = library.ingest(*next(demo_papers()))
    sid = library.db.new_session([pid])
    answer = "论文使用电化学阻抗谱估计电池健康状态，并从采集的阻抗中提取输入特征。 [1]"
    used = []

    def simulate(*args, **kwargs):
        hits = args[3]
        assert hits[0]["page"] == 1
        spans = [key for key, text in evidence_sentences(hits[0]).items() if "阻抗" in text]
        assert spans
        used.append(spans[0])
        return json.dumps({"answer": answer, "citations": [{"refs": [1], "spans": [spans[0]]}]},
                          ensure_ascii=False)

    def fail(*args, **kwargs):
        raise ModelUnavailable("模拟失败")

    def forbidden(*args, **kwargs):
        pytest.fail("No evidence or offline mode must not call the API.")

    request = (library, sid, "这篇论文中的阻抗", [pid], library.cfg)
    assert ask(*request, generator=forbidden)["mode"] == "本地摘录"
    online = ask(*request, online=True, generator=simulate)
    assert online["answer"] == answer and online["mode"].startswith("原文核实")
    assert online["citations"] == [{"refs": [1], "spans": used}] and online["sources"][0]["page"] == 1
    assert library.db.messages(sid)[-1]["content"] == answer
    unavailable = ask(*request, online=True, generator=fail)
    assert "模拟失败" in unavailable["answer"] and unavailable["mode"] == "服务提示"
    assert "本地检索原文" not in unavailable["answer"] and not unavailable["sources"]
    invalid = ask(*request, online=True, generator=lambda *a, **kw: "{}")
    assert invalid["mode"] == "回答未完成" and not invalid["sources"]
    assert "未通过原文校验" in invalid["answer"] and "未展示" in invalid["answer"]
    assert "本地检索原文" not in invalid["answer"] and "本地摘录" not in invalid["answer"]
    assert library.db.messages(sid)[-1]["content"] == invalid["answer"]
    result = ask(library, sid, "这篇论文中无关的指标是多少？", [pid], library.cfg,
                  online=True, expand=False, generator=forbidden)
    assert result["answer"] == REFUSAL and not result["sources"]


def test_failed_ingest_leaves_no_record(library):
    def interrupt(_):
        raise RuntimeError("模拟中断")
    with pytest.raises(RuntimeError):
        library.ingest(*next(demo_papers()), progress=interrupt)
    assert library.store.col.count() == 0
    assert library.db.papers() == []


def test_real_cpu_index(data_dir):
    if not (ROOT / "models/multilingual-e5-small/model.safetensors").is_file():
        pytest.skip("运行 download_model.py 后测试真实模型。")
    from src.embedding import Encoder
    cfg = Settings(data=data_dir / "real-index")
    enc = Encoder(cfg)
    assert len(enc.query("中英检索")) == 384
    lib = Library(cfg, Database(cfg.data), enc)
    ids = [lib.ingest(*p)[0] for p in demo_papers()]
    for question, pid, page in [
        ("哪个模型使用充电电压和电流序列？", ids[1], 1),
        ("What are the impedance features used by Gaussian process regression?", ids[0], 1),
        ("哪篇论文采用前70%的循环作为训练集？", ids[1], 2),
    ]:
        hits = retrieve(lib, question, ids, 3, cfg.min_score)
        assert any(h["paper_id"] == pid and h["page"] == page for h in hits), hits


def test_compatible_api_offline(monkeypatch):
    import httpx
    import json
    import openai
    from src import llm_client

    def check(request):
        assert request.url.path == "/chat/completions"
        payload = json.loads(request.content)
        assert payload["response_format"]["type"] == "json_object"
        context = json.loads(payload["messages"][1]["content"])
        assert context["evidence"][0]["page"] == 7
        return httpx.Response(200, json={"id":"local-test", "object":"chat.completion",
            "model":payload["model"], "created":1, "choices":[{"index":0,"finish_reason":"stop",
            "message":{"role":"assistant","content":'{"items":[{"text":"模拟响应","refs":[1],"quotes":["example"]}]}'}}]})

    def local_client(**kwargs):
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(check)))

    monkeypatch.setattr(llm_client, "OpenAI", local_client)
    evidence = [dict(number=1, filename="test.pdf", page=7, excerpt="example")]
    cfg = Settings(api_key="local-test", base_url="https://mock.invalid")
    raw = llm_client.generate(cfg, "问题", [], evidence, False)
    assert validate(raw, evidence)[0] == "模拟响应 [1]"
