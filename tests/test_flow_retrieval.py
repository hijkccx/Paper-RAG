"""合成向量验证全文流程图检索优先正文方法段，同时保留 top_k、论文范围和追问主题。"""
from config import Settings
from src.database import Database
from src.library import Library
from src.retriever import diagram_query, retrieve


class FlowEncoder:
    def query(self, text):
        if "阻抗" in text:
            return [0., 0., 1.]
        if "research framework methodology workflow" in text:
            return [0., 1., 0.]
        return [1., 0., 0.]

    def passages(self, texts):
        return [self.query(text) for text in texts]


def _library(tmp_path):
    cfg = Settings(data=tmp_path)
    db = Database(tmp_path)
    library = Library(cfg, db, FlowEncoder())
    db.record_paper("p", "synthetic.pdf", 8, 8, cfg.index_name)
    db.record_paper("other", "other.pdf", 9, 1, cfg.index_name)
    chunks = [
        (1, "A synthetic study of signal prediction\nAbstract: We investigate a problem."),
        (2, "Fig. 1. Overview of the dataset and data availability."),
        (3, "Data availability: all records are available at https://example.invalid/data."),
        (4, "Figure 2. ðŸ§ª broken glyph text Þ unrelated figure noise."),
        (5, "The dataset contains 120 samples collected for experiments."),
        (6, "Research framework. The method first takes the input, preprocesses features, "
            "then processes them and finally outputs a prediction."),
        (7, "Next, the extracted features are fed into the classifier, followed by output "
            "calibration and final prediction."),
        (8, "Research framework for impedance feature extraction: first input impedance spectra, "
            "then preprocessing, model training and finally output prediction."),
    ]
    library.store.write("p", "synthetic.pdf", 0, chunks, [
        [1., 0., 0.], [1., 0., 0.], [1., 0., 0.], [1., 0., 0.],
        [1., 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 0., 1.],
    ])
    library.store.write("other", "other.pdf", 0, [
        (9, "Research framework: first input data, then processing model, finally output result."),
    ], [[0., 1., 0.]])
    return library


def test_diagram_query_is_bilingual_and_keeps_original_topic():
    query = diagram_query("画这个论文的流程图")
    assert "画这个论文的流程图" in query
    assert "研究框架" in query and "输入" in query and "输出" in query
    assert "research framework" in query and "input" in query and "output" in query
    assert "阻抗" in diagram_query("把它画成流程图\n这篇论文的阻抗特征如何提取？")


def test_flow_query_prefers_method_body_and_respects_top_k_and_scope(tmp_path):
    library = _library(tmp_path)
    hits = retrieve(library, "画这个论文的流程图", ["p"], 3, .7, expand=True)
    assert len(hits) == 3
    assert {hit["chunk_id"] for hit in hits[:2]} == {"p:5", "p:6"}
    assert all(hit["paper_id"] == "p" for hit in hits)
    assert all(hit["chunk_id"] not in {"p:1", "p:2", "p:3"} for hit in hits)
    assert all(hit["number"] == index for index, hit in enumerate(hits, 1))

    one = retrieve(library, "画这个论文的流程图", ["p"], 1, .7, expand=True)
    assert len(one) == 1 and one[0]["chunk_id"] in {"p:5", "p:6"}


def test_flow_followup_keeps_specific_topic(tmp_path):
    library = _library(tmp_path)
    hits = retrieve(library, "把它画成流程图\n这篇论文的阻抗特征如何提取？", ["p"], 2, .7)
    assert hits and hits[0]["chunk_id"] == "p:7"
    assert all(hit["paper_id"] == "p" for hit in hits)
