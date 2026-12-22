"""复用一次问题向量。对比模式为每篇入选论文分别检索。"""
import re
from src.mermaid import diagram_requested
from src.terminology import concepts, matches, translate_terms
from src.sections import body_candidates, grouping_table, overview_kind, overview_translation
from src.hybrid_retriever import BM25Index, rerank_candidates, rrf_fuse


_FEATURE_FALLBACK_QUERIES = (
    "输入特征和各网络的目标值、学习目标、输出及用途\n"
    "model inputs, features used by each network, target values, learning objectives, outputs and their roles",
    "各网络分别以什么特征作为输入，以什么作为目标值训练？\n"
    "what features does each network take as input and what target value does it learn?",
)
_GENERIC_FEATURE = re.compile(
    r"^\s*(?:(?:请|麻烦|帮我)?(?:说说|介绍一下|介绍|说明|总结|概括|告诉我)?[，,]?\s*)?"
    r"(?:(?:这|该|本|那)?(?:篇|个)?(?:论文|文章|研究|文献|工作)(?:中)?(?:的)?"
    r"(?:(?:主要|核心|基本)?(?:输入)?特征(?:是|有|包括|包含|分为|指|为)?"
    r"(?:哪些|什么|哪几种|哪几类|是什么|有什么)"
    r"|(?:主要|核心|基本)?(?:使用|采用|接收|输入)?了?(?:哪些|什么)"
    r"(?:主要|核心|基本)?(?:输入)?特征"
    r"|(?:有哪些|有什么|包括哪些|包含哪些)(?:主要|核心|基本)?(?:输入)?特征))"
    r"\s*[？?。!！]?\s*$")
_NOT_MODEL_FEATURE = re.compile(
    r"论文(?:的)?(?:特点|创新|贡献|亮点|优点|缺点|局限|特色)|"
    r"(?:特点|创新点|贡献|亮点)|特征的?(?:定义|含义|概念|解释)|什么是.{0,8}特征",
    re.I)


def generic_feature_question(question):
    """只匹配几乎不含额外限定的“论文的特征是哪些”类泛问。"""
    question = str(question or "").strip()
    return bool(question and not _NOT_MODEL_FEATURE.search(question)
                and _GENERIC_FEATURE.search(question))


def feature_question(question):
    """较宽的模型输入/特征问题识别；用于提示词与检索偏好，不用于强制替换查询。"""
    question = str(question or "").strip()
    if not question or _NOT_MODEL_FEATURE.search(question):
        return False
    if generic_feature_question(question):
        return True
    return bool(re.search(
        r"(?:论文|本文|该文|文章|研究).{0,14}(?:输入|特征)|"
        r"(?:输入|特征).{0,10}(?:论文|本文|该文|文章|研究)", question, re.I))


def feature_fallback_queries():
    """不绑定论文名、数据或专有术语的通用输入/特征/目标查询。"""
    return list(_FEATURE_FALLBACK_QUERIES)


def asks_inputs(question):
    return bool(generic_feature_question(question)
                or re.search(r"输入|特征有哪些|哪些特征|特征.{0,15}(?:例子|来源|哪里来)|"
                             r"缺少|没有.{0,8}(?:记录|测量|采集)|\binputs?\b|\bfeatures?\b",
                             question, re.I))


def input_support(text):
    """区分模型的实际输入定义与引言中对其他工作的介绍。"""
    shape = bool(re.search(r"\d+\s*[×xX]\s*\d+", text))
    definition = bool(re.search(r"特征数据集|特征向量|特征矩阵|输入特征|提取.{0,16}(?:因子|特征)|"
                                r"input (?:matrix|features?|vector)|as inputs?", text, re.I))
    review = bool(re.search(r"(?:等|et al\.?)\s*\[\d+", text, re.I))
    return 2 * shape + definition - 2 * review


_DIAGRAM_QUERY_ZH = (
    "研究框架 研究方法 方法流程 技术路线 模型结构 算法流程 步骤 "
    "输入 预处理 特征提取 处理 模型 输出 结果")
_DIAGRAM_QUERY_EN = (
    "research framework methodology workflow pipeline architecture method steps "
    "input preprocessing feature extraction model processing output results")


def diagram_query(question):
    """给全文流程图问题补充不绑定具体论文/领域的双语检索词，保留原主题。"""
    return question + "\n" + _DIAGRAM_QUERY_ZH + "\n" + _DIAGRAM_QUERY_EN


def diagram_queries(question):
    """中英文各查一次；多个查询向量取最大相似度，保留原问题主题。"""
    return [question + "\n" + _DIAGRAM_QUERY_ZH, question + "\n" + _DIAGRAM_QUERY_EN]


_FLOW_HEADING = re.compile(
    r"(?i)\b(?:research\s+framework|methodology|method(?:s)?|framework|approach|architecture|"
    r"workflow|pipeline|proposed\s+(?:method|model|framework|approach|network)|"
    r"overall\s+(?:framework|architecture|process)|experimental\s+procedure|procedure)\b|"
    r"研究框架|总体框架|技术路线|研究方法|方法(?:流程|框架|步骤|概述)|模型框架|模型结构|"
    r"网络结构|算法流程|实现流程|总体流程|整体流程|研究流程|方法流程")
_FLOW_SEQUENCE = re.compile(
    r"(?i)\b(?:first|second|third|next|then|afterwards|subsequently|finally|"
    r"step\s*\d+|stage\s*\d+|phase\s*\d+|preprocess\w*|extract\w*|transform\w*|"
    r"train\w*|classif\w*|predict\w*|inference|output\w*|input\w*)\b|"
    r"首先|然后|接着|随后|最后|第一步|第二步|第三步|先将|先把|先对|"
    r"再(?:将|把|对|提取|输入|进行|经过)|预处理|提取|特征|训练|分类|预测|推理|输出|输入|阶段|步骤")
_FLOW_IO = re.compile(
    r"(?i)\b(?:input|inputs|output|outputs|preprocess\w*|features?|extract\w*|train\w*|"
    r"predict\w*|classifier|model|network|representation)\b|"
    r"输入|特征|预处理|提取|训练|分类器|模型|预测|输出|表征")
_FLOW_CAPTION = re.compile(r"^\s*(?:图|表|fig(?:ure)?\.?|table)\s*\d", re.I)
_FLOW_GARBLED = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]|ð[^。]{0,40}Þ")
_FLOW_LINK_NOISE = re.compile(
    r"https?://|\bdoi\s*:|\bwww\.|"
    r"\b(?:data availability|code availability|available at|accessed on|zenodo|figshare|"
    r"github\.com|supplementary materials?)\b|"
    r"数据可用性|数据可用性声明|数据获取声明|代码可用性|可用性声明|补充材料|通讯作者|收稿日期", re.I)
_FLOW_RELATED = re.compile(
    r"(?im)^\s*(?:\d+[.、)]?\s*)?(?:related work|literature review|"
    r"相关工作|研究现状|国内外研究现状)\b")
_FLOW_ABSTRACT = re.compile(r"(?im)^\s*(?:\d+[.、)]?\s*)?(?:abstract|摘要)\b")


def _flow_candidate(text):
    """过滤数据可用性/链接/严重乱码与纯图注，避免它们挤占正文方法证据。"""
    text = text.strip()
    if _FLOW_GARBLED.search(text) or _FLOW_CAPTION.match(text):
        return False
    if _FLOW_LINK_NOISE.search(text):
        # 方法正文偶尔带代码链接；只有同时具有明确流程信号时才保留。
        steps = {match.group(0).casefold() for match in _FLOW_SEQUENCE.finditer(text)}
        return bool(_FLOW_HEADING.search(text) and len(steps) >= 2)
    return True


def _flow_support(text):
    """偏好包含研究框架、输入→处理→模型→输出及连续步骤的正文。"""
    score = .055 if _FLOW_HEADING.search(text) else 0.0
    steps = {match.group(0).casefold() for match in _FLOW_SEQUENCE.finditer(text)}
    score += min(len(steps), 4) * .016
    if _FLOW_IO.search(text):
        score += .018
    if _FLOW_RELATED.match(text.strip()):
        score -= .10
    elif _FLOW_ABSTRACT.match(text.strip()):
        score -= .025
    if (re.search(r"\b(?:dataset|benchmark)\b|数据集", text, re.I)
            and not steps and not _FLOW_HEADING.search(text)):
        score -= .025
    return score


_FOLLOWUP = re.compile(
    r"它|该(?:模型|方法)|上述|其中|前者|后者|这(?:种|个|一方法|些)|呢[?？]?$|^(?:那|继续|再详细)|"
    r"^(?:为什么|为何)[?？]?$|\b(?:it|its|they|these|that|their|which one|the latter|the former)\b", re.I)


def contextualize(question, history):
    # 只沿连续追问回溯用户的原问题，避免把之前无关的话题或生成结论带入检索。
    earlier = [m["content"] for m in history if m["role"] == "user"]
    queries = [question]
    for past in reversed(earlier[-2:]):
        if not _FOLLOWUP.search(queries[-1]):
            break
        queries.append(past[:100])
    return "\n".join(queries)


def _method_support(text, focus):
    """同一问题往往需要性能数值和比较依据，或模型构造和具体决策规则。"""
    bonus = 0
    if "比较" in focus:
        if re.search(r"(?:比较|对照|基线|基准).{0,15}(?:代表|对应|是|为|采用|使用)|"
                     r"(?:作为|用作).{0,8}(?:基线|对照|基准)|baseline (?:is|was|consists)|"
                     r"(?:compared (?:with|to)|relative to) ", text, re.I):
            bonus += .075
    if "选择" in focus:
        if re.search(r"选择策略|激活对应|分配给|路由策略|selection (?:rule|strategy)", text, re.I):
            bonus += .04
        if re.search(r"(?:选择|选取|筛选|根据).{0,12}(?:得分|分数|概率|权重|置信度)|"
                     r"select(?:s|ed)? the (?:best|highest)|argmax", text, re.I):
            bonus += .07
    if focus.intersection({"降低", "平均绝对误差", "均方根误差", "决定系数", "平均绝对百分比误差"}):
        if re.search(r"(?:[A-Z]{2,}|R[²2]|误差).{0,14}\d+(?:\.\d+|%)|"
                     r"\d+\s*[%％].{0,10}(?:误差|降低|下降|reduction)", text, re.I):
            bonus += .025
    return bonus


def _case_context(best, eligible):
    """案例中的结果常与实验对象分开叙述，给相邻的实验设置保留至多两个位置。"""
    if len(best) < 3:
        return best
    for anchor in best[:3]:
        if not re.search(r"如图|见图|as shown in|Fig\.\s*\d", anchor["excerpt"], re.I):
            continue
        suffix = anchor["chunk_id"].rsplit(":", 1)[-1]
        if not suffix.isdigit():
            continue
        prior = []
        for row, _ in eligible:
            idx = row["chunk_id"].rsplit(":", 1)[-1]
            if (row["paper_id"] == anchor["paper_id"] and idx.isdigit()
                    and 0 < int(suffix) - int(idx) <= 5
                    and 0 <= anchor["page"] - row["page"] <= 1
                    and len(row["excerpt"]) >= 90):
                prior.append((int(idx), row))
        context = [row for _, row in sorted(prior, reverse=True)[:min(2, len(best) - 2)]]
        if not context:
            continue
        keep = [anchor] + context
        return keep + [r for r in best if r not in keep][:len(best) - len(keep)]
    return best


def _scoped_collection_chunks(store, scope, dense_rows=()):
    """读取选中论文的全部 chunk，供 BM25 使用，并保留向量以补算 BM 独召回分数。"""
    col = getattr(store, "col", None)
    if col is None:
        # 兼容只有 scan/search 的轻量检索测试/适配器：本轮 dense 候选即全部可见块。
        return [dict(row) for row in dense_rows if row.get("paper_id") in scope]
    batch = col.get(
        where={"paper_id": {"$in": list(scope)}},
        include=["documents", "metadatas", "embeddings"],
    )
    ids = batch.get("ids") or []
    documents = batch.get("documents") or []
    metadatas = batch.get("metadatas") or []
    embeddings = batch.get("embeddings")
    rows = []
    for index, cid in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else {}
        metadata = metadata or {}
        # 即使后端过滤失效，也不能把选中文献范围外的内容带入候选。
        if metadata.get("paper_id") not in scope:
            continue
        row = dict(metadata, chunk_id=cid,
                   excerpt=documents[index] if index < len(documents) else "")
        if embeddings is not None and index < len(embeddings):
            row["_embedding"] = embeddings[index]
        rows.append(row)
    return rows


def _bm_only_dense_score(row, vectors):
    """E5 向量已归一化，点积与现有 scan 的余弦打分一致。"""
    embedding = row.get("_embedding")
    if embedding is None:
        # 无向量时保守处理：只有用户明确允许最低阈值时才可进入候选。
        return -1.0
    best = -1.0
    for vector in vectors:
        score = sum(float(a) * float(b) for a, b in zip(embedding, vector))
        best = max(best, max(-1.0, min(1.0, score)))
    return best


def retrieve(library, question, ids, k, threshold, compare=False, expand=True):
    if not ids:
        raise ValueError("请先选择论文。")
    if compare and not 2 <= len(ids) <= 5:
        raise ValueError("对比时请选择 2 到 5 篇论文。")
    with library.lock:
        ready = {p["id"]: p for p in library.db.papers() if p["index_name"] == library.cfg.index_name}
        if any(pid not in ready for pid in ids):
            raise ValueError("部分论文已删除或索引过期，请在论文库检查。")
        current = question.splitlines()[0]
        kind = overview_kind(current)
        flow_query = diagram_requested(question)
        generic_features = generic_feature_question(question)
        vectors = [library.encoder.query(question)]
        if flow_query:
            vectors.extend(library.encoder.query(query) for query in diagram_queries(question))
        if generic_features:
            vectors.extend(library.encoder.query(query)
                           for query in feature_fallback_queries())
        if kind and expand:
            vectors.append(library.encoder.query(overview_translation(question, kind)))
        groups = concepts(question) if expand else []
        focus = {g[0] for g in concepts(current)} if expand else set()
        # 选择/划分类短追问主要依赖决策规则、表格与领域启发式；降低混合分权重，
        # 避免词面/BM25 命中掩盖更关键的规则证据。其他问题仍采用完整混合增益。
        hybrid_weight = 0.04 if focus.intersection({"选择", "划分"}) else 0.20
        # 追问时，历史术语用于找回主题，权重为本轮术语的三分之一。
        weighted = [(group, 3 if group[0] in focus else 1) for group in groups]
        total_weight = sum(weight for _, weight in weighted) or 1
        if groups:
            vectors.append(library.encoder.query(translate_terms(question, groups)))
        scopes = [[pid] for pid in ids] if compare else [ids]
        focus_inputs = asks_inputs(current) and not kind
        case_study = re.search(r"案例|实例|case stud(?:y|ies)|real.world example", current, re.I)
        correlation = re.search(r"相关性|相关系数|correlation|pearson|spearman", current, re.I)
        hits = []
        for scope in scopes:
            chunks = sum(ready[p]["chunks"] for p in scope)
            if kind or chunks <= 256:
                # 小范围可用一批本地向量精确打分，避免近邻截断丢掉表格或术语定义。
                dense_rows = list(library.store.scan(vectors, scope))
            else:
                limit = min(max(24, k * 4), chunks)
                candidates = {}
                for vector in vectors:
                    for row in library.store.search(vector, scope, limit):
                        cid = row["chunk_id"]
                        if cid not in candidates or row["score"] > candidates[cid]["score"]:
                            candidates[cid] = row
                dense_rows = list(candidates.values())

            # BM25 与 dense 独立召回。BM 独有的候选补算原有 E5 分数，之后仍须通过
            # 用户 threshold，杜绝精确术语命中绕过相似度阈值。
            raw_chunks = _scoped_collection_chunks(library.store, scope, dense_rows)
            raw_by_id = {row["chunk_id"]: row for row in raw_chunks}
            bm_index = BM25Index(raw_chunks)
            bm_query_parts = [question]
            if flow_query:
                bm_query_parts.extend(diagram_queries(question))
            if generic_features:
                bm_query_parts.extend(feature_fallback_queries())
            if kind and expand:
                bm_query_parts.append(overview_translation(question, kind))
            if groups:
                bm_query_parts.append(translate_terms(question, groups))
            bm_query = "\n".join(bm_query_parts)
            bm_ranking = bm_index.search(bm_query, min(len(raw_chunks), max(24, k * 4)))
            dense_by_id = {row["chunk_id"]: row for row in dense_rows}
            # 固定独立 dense 排名后再并入 BM 独有项，避免同一候选被 RRF 双重奖励。
            dense_ranking = sorted(
                ((cid, row["score"]) for cid, row in dense_by_id.items()),
                key=lambda item: (-item[1], str(item[0])))
            for cid, _ in bm_ranking:
                if cid in dense_by_id or cid not in raw_by_id:
                    continue
                raw = raw_by_id[cid]
                row = dict(raw, score=_bm_only_dense_score(raw, vectors))
                row.pop("_embedding", None)
                dense_by_id[cid] = row
                dense_rows.append(row)
            fused = dict(rrf_fuse([dense_ranking, bm_ranking]))

            def rank(pair):
                row, priority = pair
                text = row["excerpt"]
                covered = sum(weight for group, weight in weighted if matches(text, group))
                bonus = _method_support(text, focus)
                if case_study and re.search(r"如图|见图|as shown in|Fig\.\s*\d", text, re.I):
                    if re.search(r"早于|先于|迟于|提前|延后|earlier|prior to|later than", text, re.I):
                        bonus += .055
                if correlation and re.search(r"相关系数|correlation coefficient|pearson|spearman", text, re.I):
                    bonus += .035
                    if re.search(r"衡量|线性相关|linear correlation", text, re.I):
                        bonus += .03
                    if re.search(r"仅能|只能|limited to|only measures", text, re.I):
                        bonus += .035
                if focus_inputs:
                    bonus += .018 * input_support(text)
                if flow_query:
                    bonus += _flow_support(text)
                domain_score = row["score"] + 0.12 * covered / total_weight + bonus
                ranking_score = domain_score + hybrid_weight * row.get("retrieval_score", 0.0)
                row["retrieval_explain"].update(
                    domain_score_before_hybrid=domain_score,
                    final_ranking_score=ranking_score,
                )
                return priority, ranking_score

            eligible = [pair for pair in body_candidates(dense_rows, question, kind)
                        if pair[0]["score"] >= threshold]
            if flow_query:
                eligible = [pair for pair in eligible if _flow_candidate(pair[0]["excerpt"])]
            if eligible:
                reranked = rerank_candidates(
                    [row for row, _ in eligible], bm_query,
                    rrf_scores=fused, bm25_scores=dict(bm_ranking),
                    dense_scores={row["chunk_id"]: row["score"] for row, _ in eligible},
                )
                reranked_by_id = {row["chunk_id"]: row for row in reranked}
                eligible = [(reranked_by_id[row["chunk_id"]], priority) for row, priority in eligible]
            best = [row for row, _ in sorted(eligible, key=rank, reverse=True)[:k]]
            if case_study and not kind:
                best = _case_context(best, eligible)
            if "划分" in focus and not kind and best:
                # 至少保留两条高相关正文；表注与每个续块均单独占用一个名额。
                same_paper = [r for r, _ in eligible if r["paper_id"] == best[0]["paper_id"]]
                table = grouping_table(same_paper, current)
                if table and len(table) <= k - 2:
                    best = [r for r in best if r not in table][:k-len(table)] + table
            hits.extend(best)
    # chunk_id 在融合时已去重；这里再清理跨页/跨论文复制文本。compare 下按论文
    # 隔离文本去重，避免相同模板让某篇论文失去自己的公平配额。
    unique, seen_ids, seen_texts = [], set(), set()
    for hit in hits:
        text = " ".join(hit["excerpt"].split()).casefold()
        text_key = (hit["paper_id"], text) if compare else text
        if hit["chunk_id"] in seen_ids or text_key in seen_texts:
            continue
        seen_ids.add(hit["chunk_id"])
        seen_texts.add(text_key)
        unique.append(hit)
    return [dict(hit, number=i) for i, hit in enumerate(unique, 1)]
