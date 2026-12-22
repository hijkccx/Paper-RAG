"""纯 CPU 的中英文 BM25、倒数排名融合和可解释重排。

本模块只依赖标准库；向量仍由调用方生成，这里不加载模型或访问外部服务。
"""
from collections import Counter, defaultdict
import math
import re


_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKEN = re.compile(
    rf"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*|"
    rf"\d+(?:\.\d+)?(?:\s*[%％])?|[{_CJK}]+", re.I)
_CJK_TEXT = re.compile(rf"^[{_CJK}]+$")
_METHOD_HEADING = re.compile(
    r"(?i)\b(?:method(?:s|ology)?|framework|approach|architecture|workflow|pipeline|"
    r"proposed\s+(?:method|model|framework)|experimental\s+procedure)\b|"
    r"研究方法|方法流程|技术路线|研究框架|模型结构|实验步骤")
_METHOD_BODY = re.compile(
    r"(?i)\b(?:first|next|then|finally|input\w*|output\w*|preprocess\w*|extract\w*|"
    r"train\w*|predict\w*|classif\w*)\b|首先|然后|接着|最后|输入|输出|预处理|提取|训练|预测|分类")
_NOISE = re.compile(
    r"(?i)https?://|\bdoi\s*:|\bwww\.|data availability|code availability|"
    r"参考文献|数据可用性|代码可用性|通讯作者|收稿日期")
_REFERENCES = re.compile(r"(?im)^\s*(?:references|bibliography|参考文献)\s*[:：]?\s*$")
_CAPTION = re.compile(r"^\s*(?:fig(?:ure)?\.?|table|图|表)\s*\d", re.I)
_GARBLED = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]|ð[^。]{0,40}Þ")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "which",
}


def tokenize(text):
    """返回大小写归一的中英文 token。

    每个中文字符保留为 unigram，并为相邻中文字符加入 bigram；英文单词、
    带连字符术语、字母数字型号和小数/百分数不会被中文分词拆开。
    """
    if not text:
        return []
    tokens = []
    for match in _TOKEN.finditer(str(text).casefold()):
        value = match.group(0)
        if _CJK_TEXT.fullmatch(value):
            tokens.extend(value)
            tokens.extend(value[i:i + 2] for i in range(len(value) - 1))
            continue
        value = re.sub(r"\s*[%％]", "%", value)
        tokens.append(value)
        if "-" in value or "_" in value:
            tokens.extend(part for part in re.split(r"[-_]", value) if part)
        if value.endswith("%"):
            # 同时保留数值部分，让“70%”与“70 %”及数值查询具有共同特征。
            tokens.append(value[:-1])
    return tokens


class BM25Index:
    """从 ``{"chunk_id", "excerpt"}`` 字典集合构建的内存 BM25 索引。"""

    def __init__(self, chunks, k1=1.5, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 参数需满足 k1 > 0 且 0 <= b <= 1。")
        self.k1, self.b = float(k1), float(b)
        self.postings = defaultdict(dict)
        self.lengths = {}
        for row in chunks:
            cid = row["chunk_id"]
            if cid in self.lengths:
                continue
            tokens = tokenize(row.get("excerpt", ""))
            self.lengths[cid] = len(tokens)
            for term, frequency in Counter(tokens).items():
                self.postings[term][cid] = frequency
        self.document_count = len(self.lengths)
        self.average_length = (sum(self.lengths.values()) / self.document_count
                               if self.document_count else 0.0)

    def search(self, query, limit):
        """返回按 BM25 分数降序排列的 ``(chunk_id, score)`` 列表。"""
        if limit is not None and limit <= 0:
            return []
        terms = set(tokenize(query))
        if not terms or not self.document_count:
            return []
        scores = defaultdict(float)
        for term in terms:
            posting = self.postings.get(term)
            if not posting:
                continue
            document_frequency = len(posting)
            idf = math.log(1.0 + (self.document_count - document_frequency + 0.5)
                           / (document_frequency + 0.5))
            for cid, frequency in posting.items():
                length = self.lengths[cid]
                normalization = 1.0 - self.b + self.b * length / max(self.average_length, 1e-12)
                scores[cid] += idf * frequency * (self.k1 + 1.0) / (
                    frequency + self.k1 * normalization)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))
        return ordered if limit is None else ordered[:int(limit)]


def _ranking_chunk_id(item):
    if isinstance(item, dict):
        return item["chunk_id"]
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return item[0]
    return item


def rrf_fuse(rankings, k=60, weights=None):
    """融合多个排名，单个排名内部及跨排名的 chunk_id 均只计一次最佳名次。

    排名元素可以是 chunk_id、``(chunk_id, score)`` 或含 chunk_id 的字典；原分数
    不参与 RRF，避免 BM25 与余弦相似度量纲不同造成偏差。
    """
    if k < 0:
        raise ValueError("RRF 的 k 不能为负数。")
    rankings = list(rankings)
    if weights is None:
        weights = [1.0] * len(rankings)
    else:
        weights = list(weights)
        if len(weights) != len(rankings):
            raise ValueError("RRF 权重数必须与排名数一致。")
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        if weight < 0:
            raise ValueError("RRF 权重不能为负数。")
        seen = set()
        for rank, item in enumerate(ranking, 1):
            cid = _ranking_chunk_id(item)
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] += float(weight) / (float(k) + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))


def _query_coverage(query_tokens, document_tokens):
    weighted = {term: (2.0 if len(term) > 1 else 1.0)
                for term in query_tokens if term not in _STOPWORDS}
    if not weighted:
        return 0.0, []
    matched = [term for term in weighted if term in document_tokens]
    coverage = sum(weighted[term] for term in matched) / sum(weighted.values())
    return coverage, sorted(matched)


def _method_support(text):
    heading = 1.0 if _METHOD_HEADING.search(text) else 0.0
    signals = {match.group(0).casefold() for match in _METHOD_BODY.finditer(text)}
    return min(1.0, 0.45 * heading + 0.16 * len(signals))


def _noise_penalty(text):
    if _GARBLED.search(text):
        return 1.0
    penalty = 0.0
    if _NOISE.search(text):
        penalty = max(penalty, 0.85)
    if _REFERENCES.search(text):
        penalty = max(penalty, 0.95)
    if _CAPTION.match(text.strip()):
        penalty = max(penalty, 0.30)
    return penalty


def rerank_candidates(candidates, query, *, rankings=None, rrf_scores=None,
                      bm25_scores=None, dense_scores=None, limit=None):
    """用 RRF、BM25、dense、覆盖、方法正文和噪声特征进行可解释重排。

    返回带 ``retrieval_score`` 和 ``retrieval_explain`` 的新字典，不修改输入。
    ``score`` 保留调用方的 dense 相似度，便于继续执行既有阈值语义。
    """
    rows = list(candidates)
    if not rows or (limit is not None and limit <= 0):
        return []
    bm25_scores = dict(bm25_scores or {})
    if dense_scores is None:
        dense_scores = {row["chunk_id"]: row.get("score", -1.0) for row in rows}
    else:
        dense_scores = dict(dense_scores)
    if rrf_scores is None:
        rrf_scores = dict(rrf_fuse(rankings or []))
    else:
        rrf_scores = dict(rrf_scores)

    max_bm25 = max([0.0] + [float(bm25_scores.get(row["chunk_id"], 0.0)) for row in rows])
    max_rrf = max([0.0] + [float(rrf_scores.get(row["chunk_id"], 0.0)) for row in rows])
    weights = {"rrf": 0.24, "bm25": 0.20, "dense": 0.30,
               "query_coverage": 0.14, "method_support": 0.12}
    query_tokens = set(tokenize(query))
    reranked = []
    for row in rows:
        cid = row["chunk_id"]
        text = row.get("excerpt", "")
        bm25 = float(bm25_scores.get(cid, 0.0))
        rrf = float(rrf_scores.get(cid, 0.0))
        dense = float(dense_scores.get(cid, row.get("score", -1.0)))
        dense_normalized = max(0.0, min(1.0, (dense + 1.0) / 2.0))
        bm25_normalized = bm25 / max_bm25 if max_bm25 > 0 else 0.0
        rrf_normalized = rrf / max_rrf if max_rrf > 0 else 0.0
        coverage, matched = _query_coverage(query_tokens, set(tokenize(text)))
        method = _method_support(text)
        noise = _noise_penalty(text)
        normalized = {"rrf": rrf_normalized, "bm25": bm25_normalized,
                      "dense": dense_normalized, "query_coverage": coverage,
                      "method_support": method}
        final = sum(weights[name] * value for name, value in normalized.items()) - 0.25 * noise
        explain = {
            "rrf": rrf, "bm25": bm25, "dense": dense,
            "query_coverage": coverage, "method_support": method,
            "noise_penalty": noise, "normalized": normalized,
            "matched_terms": matched, "weights": dict(weights, noise_penalty=-0.25),
            "final_score": final,
        }
        reranked.append(dict(row, retrieval_score=final, retrieval_explain=explain))
    reranked.sort(key=lambda row: (-row["retrieval_score"], str(row["chunk_id"])))
    return reranked if limit is None else reranked[:int(limit)]
