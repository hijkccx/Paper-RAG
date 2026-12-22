"""在线智能研读编排：规划、证据选择、自检与至多一轮补检/修订。

模型调用通过注入的 call_model / generate_fn 执行，预算由共享 CallBudget 计数，
确保规划、初稿、补图、自检和修订合计不超过 5 次。
"""
import json
import inspect
import re

from src import prompts
from src.citation import NO_PAPER, REFUSAL
from src.intent import Intent, classify, social_reply
from src.mermaid import diagram_requested

MAX_MODEL_CALLS = 5
MAX_EVIDENCE_CHARS = 24000


class BudgetExceeded(RuntimeError):
    pass


class CallBudget:
    def __init__(self, limit=MAX_MODEL_CALLS):
        self.limit = int(limit)
        self.used = 0

    @property
    def remaining(self):
        return max(0, self.limit - self.used)

    def take(self):
        if self.used >= self.limit:
            raise BudgetExceeded("本轮模型调用已达到上限。")
        self.used += 1


def _step(stage, label, status, summary):
    return {"stage": stage, "label": label, "status": status,
            "summary": re.sub(r"\s+", " ", str(summary)).strip()[:240]}


def _result(mode, answer, sources=None, trace=None, model_calls=0):
    return {"mode": mode, "answer": str(answer or ""), "sources": list(sources or []),
            "trace": list(trace or []), "model_calls": int(model_calls)}


def _json_object(raw):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _string_list(value, *, limit=3, max_len=320):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()
        if text and text not in out:
            out.append(text[:max_len])
        if len(out) >= limit:
            break
    return out


def _renumber(sources):
    return [dict(source, number=index) for index, source in enumerate(sources or [], 1)]


def _hit_key(hit):
    if hit.get("chunk_id"):
        return ("chunk", str(hit["chunk_id"]))
    excerpt = str(hit.get("excerpt", ""))
    return ("text", hit.get("paper_id"), hit.get("page"), excerpt[:200])


def _merge_retrieval_hits(groups, *, limit, max_chars, compare=False):
    """按各组已重排的名次做 RRF，不用余弦分数覆盖混合重排结果。"""
    rank_scores, best, first_seen = {}, {}, {}
    for hits in groups:
        seen_in_group = set()
        for rank, hit in enumerate(hits or [], 1):
            if not isinstance(hit, dict) or not hit.get("excerpt"):
                continue
            key = _hit_key(hit)
            if key in seen_in_group:
                continue
            seen_in_group.add(key)
            rank_scores[key] = rank_scores.get(key, 0.0) + 1.0 / (60 + rank)
            first_seen.setdefault(key, len(first_seen))
            if (key not in best
                    or float(hit.get("score", 0.0)) > float(best[key].get("score", 0.0))):
                best[key] = dict(hit)
    candidates = [best[key] for key in sorted(
        rank_scores, key=lambda key: (-rank_scores[key], first_seen[key]))]
    if compare:
        by_paper, paper_order = {}, []
        for candidate in candidates:
            paper_id = candidate.get("paper_id")
            if paper_id not in by_paper:
                by_paper[paper_id] = []
                paper_order.append(paper_id)
            by_paper[paper_id].append(candidate)
        selected, used = [], 0
        # 每篇轮流取，每篇最多 K 条；字符预算不足时不会让第一篇挤掉其他论文。
        for round_index in range(max(1, limit)):
            for paper_id in paper_order:
                if round_index >= len(by_paper[paper_id]):
                    continue
                candidate = by_paper[paper_id][round_index]
                size = len(str(candidate.get("excerpt", "")))
                if used + size > max_chars:
                    continue
                selected.append(candidate)
                used += size
        return _renumber(selected)
    selected, used = [], 0
    for candidate in candidates:
        if len(selected) >= limit:
            break
        size = len(str(candidate.get("excerpt", "")))
        if used + size > max_chars:
            continue
        selected.append(candidate)
        used += size
    return _renumber(selected)


def _append_new_evidence(existing, new_hits, *, max_chars):
    keys = {_hit_key(source) for source in existing}
    used = sum(len(str(source.get("excerpt", ""))) for source in existing)
    added = []
    for hit in new_hits or []:
        if not isinstance(hit, dict) or not hit.get("excerpt"):
            continue
        key = _hit_key(hit)
        if key in keys:
            continue
        size = len(str(hit.get("excerpt", "")))
        if used + size > max_chars:
            continue
        keys.add(key)
        added.append(dict(hit))
        used += size
    return _renumber(list(existing) + added), len(added)


def _append_representative_pages(existing, pages, *, max_chars):
    """优先保留相关命中，再补入不同页的全文代表页；不超预算且去重。"""
    keys = {_hit_key(source) for source in existing}
    covered_pages = {(source.get("paper_id"), source.get("page")) for source in existing}
    used = sum(len(str(source.get("excerpt", ""))) for source in existing)
    added = []
    for page in pages or []:
        if not isinstance(page, dict) or not page.get("excerpt"):
            continue
        page_key = (page.get("paper_id"), page.get("page"))
        key = _hit_key(page)
        if page_key in covered_pages or key in keys:
            continue
        size = len(str(page.get("excerpt", "")))
        if used + size > max_chars:
            continue
        keys.add(key)
        covered_pages.add(page_key)
        added.append(dict(page))
        used += size
    return _renumber(list(existing) + added), len(added)


def _alternate_queries(question, history, tried):
    from src.retriever import contextualize
    candidates = [contextualize(question, history), question]
    try:
        from src.terminology import concepts, translate_terms
        groups = concepts(question)
        if groups:
            candidates.append(translate_terms(question, groups))
    except Exception:
        pass
    if diagram_requested(question):
        try:
            from src.retriever import diagram_query
            candidates.append(diagram_query(question))
        except Exception:
            pass
    out = []
    for query in candidates:
        query = " ".join(str(query or "").split()).strip()
        if query and query not in tried and query not in out:
            out.append(query[:500])
        if len(out) >= 3:
            break
    return out


def _guard_intent(question, history, ids, *, strict, compare):
    try:
        return classify(question, history, selected=bool(ids), compare=compare, strict=strict)
    except Exception:
        return Intent.CHAT if not strict else Intent.FACT


def _normalize_intent(raw, guard, *, ids, strict, has_direct_answer):
    intent = str(raw or "").strip().lower()
    if intent not in {"chat", "paper", "mixed"}:
        if guard == Intent.FACT:
            intent = "paper"
        elif guard == Intent.MIXED:
            intent = "mixed"
        elif guard == Intent.CHAT:
            intent = "chat"
        else:
            intent = "mixed" if ids else "chat"
    if strict:
        return "paper"
    # 明确论文提问/严格模式不得由模型规划成绕过原文的 chat。
    if intent == "chat" and guard == Intent.FACT:
        intent = "paper"
    elif intent == "chat" and guard == Intent.MIXED:
        intent = "mixed"
    if intent == "paper" and not ids and guard == Intent.CHAT and not has_direct_answer:
        intent = "chat"
    return intent


def _as_bool(value, default=False):
    return value if isinstance(value, bool) else default


def _critique_feedback(critic):
    parts = []
    for label in ("missing", "issues"):
        values = _string_list(critic.get(label), limit=4, max_len=420)
        if values:
            parts.append(label + "：" + "；".join(values))
    problem_types = _string_list(critic.get("problem_types"), limit=6, max_len=80)
    if problem_types:
        labels = {"off_topic": "跑题/无关铺垫", "repetition": "重复",
                  "fragmented": "摘录拼接/结构碎片化", "missing_transition": "缺少自然衔接"}
        parts.append("表达组织问题：" + "；".join(labels.get(value, value)
                                               for value in problem_types))
    style_flags = ("style_ok", "on_topic_ok", "no_repetition_ok",
                   "coherent_ok", "transitions_ok")
    if any(_as_bool(critic.get(flag, True), False) is False for flag in style_flags):
        parts.append("请整体重写为有主次的自然叙述：先直接回答核心问题，再按“组成—用途—关系”展开；"
                     "合并重复信息，删除跑题铺垫，补足相邻子句的自然承接，不要逐句摘录拼接。")
    if not parts:
        parts.append("自检未通过，请更严格地依据 evidence 修订。")
    return "\n".join(parts)[:1800]


_MULTI_PARAGRAPH_FORMAT_ERROR = (
    "格式错误：本问题是简短的论文输入/特征泛问，默认应只写一个连续、简洁的自然段，"
    "但当前整稿出现了多个正文段落。请把完整原稿整体重写为一个连续自然段："
    "只围绕输入特征的组成、用途和模块配合，以特征为主线，"
    "不扩写数据规模、卷积参数、相关性分析、训练流程等无关内容；"
    "保持事实与引用准确，不得只删改或拼接局部。"
)


def _body_paragraphs(answer):
    """按空行切分正文段落；忽略 fenced code 块内部的空行。"""
    text = str(answer or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(
        r"(?ms)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}\1[ \t]*$", "", text
    )
    return [block for block in re.split(r"\n[ \t]*\n+", text.strip()) if block.strip()]


def _generic_feature_format_issue(question, answer, *, compare=False, mixed=False):
    """简短输入特征泛问的确定性格式检查；返回给模型修订的明确错误或空串。"""
    from src.retriever import generic_feature_question

    if compare or mixed or diagram_requested(question):
        return ""
    if not generic_feature_question(question) or not prompts.one_paragraph(question):
        return ""
    if len(_body_paragraphs(answer)) <= 1:
        return ""
    return _MULTI_PARAGRAPH_FORMAT_ERROR


def _has_mermaid(result):
    result = result or {}
    if result.get("diagram"):
        return True
    return "```mermaid" in str(result.get("answer", ""))


def _bad_result(result):
    mode = str((result or {}).get("mode", ""))
    answer = str((result or {}).get("answer", "")).strip()
    return (not answer) or any(token in mode for token in
                               ("证据不足", "流程图未生成", "服务提示", "回答未完成"))


def _drop_untrusted(trace, budget, summary):
    trace.append(_step("revise", "修订", "warn", summary))
    return _finish(_result(
        "智能研读 · 自检未通过",
        "自检发现初稿可能超出原文证据，未展示该稿。请缩小问题范围或换一种问法后重试。",
        [], [], budget.used), trace, budget)


def _add_budget_step(trace, budget):
    trace.append(_step("budget", "模型调用", "ok", f"本轮 {budget.used}/{budget.limit} 次"))


def _finish(result, trace, budget, *, prefix="智能研读"):
    _add_budget_step(trace, budget)
    result = dict(result or {})
    mode = str(result.get("mode") or "原文核实")
    result["mode"] = mode if mode.startswith(prefix) else f"{prefix} · {mode}"
    result.setdefault("citations", [])
    result.setdefault("diagram", "")
    result.setdefault("diagram_error", "")
    result.setdefault("notice", "")
    result["trace"] = list(trace)
    result["model_calls"] = budget.used
    return result


def _safe_generate(generate_fn, question, history, sources, mixed, *, feedback="",
                   max_calls=1, budget=None, previous_answer=""):
    if budget is not None and budget.remaining <= 0:
        raise BudgetExceeded("本轮模型调用已达到上限。")
    kwargs = {
        "feedback": feedback,
        "max_calls": max(1, min(max_calls, budget.remaining if budget else max_calls)),
        "budget": budget,
    }
    if previous_answer:
        try:
            parameters = inspect.signature(generate_fn).parameters.values()
            accepts_previous = any(p.name == "previous_answer" or p.kind == inspect.Parameter.VAR_KEYWORD
                                   for p in parameters)
        except (TypeError, ValueError):
            accepts_previous = False
        if accepts_previous:
            kwargs["previous_answer"] = previous_answer
    return generate_fn(question, history, sources, mixed, **kwargs)


def run_agentic(question, history, cfg, *, ids=(), strict=False, compare=False, expand=True,
                allow_fulltext=False, budget=None, call_model=None, retrieve_fn=None,
                fulltext_fn=None, generate_fn=None, max_evidence_chars=MAX_EVIDENCE_CHARS):
    """执行一轮有预算上限的智能研读；返回 mode/answer/sources/trace。"""
    if call_model is None or generate_fn is None:
        raise ValueError("智能研读需要 call_model 与 generate_fn。")
    budget = budget or CallBudget()
    ids = list(ids or [])
    trace = [
        _step("scope", "范围",
              "ok",
              f"{len(ids)} 篇论文 · Top-K {getattr(cfg, 'top_k', 5)} · "
              f"{'严格核对' if strict else '自动/综合'} · "
              f"{'允许发送全文' if allow_fulltext and ids else '仅检索片段'}")
    ]
    quick = social_reply(question)
    if quick:
        trace.append(_step("plan", "规划", "ok", "日常问候 · 直接回应"))
        return _finish(_result("智能研读 · 日常交流", quick, [], [], 0), trace, budget)

    guard = _guard_intent(question, history, ids, strict=strict, compare=compare)
    plan = None
    plan_raw = None
    plan_error = None
    if budget.remaining <= 0:
        trace.append(_step("plan", "规划", "warn", "模型调用额度不足"))
        return _finish(_result("智能研读 · 回答未完成", "本轮没有可用的模型调用额度。", [], [], 0),
                       trace, budget)
    try:
        budget.take()
        plan_raw = call_model(
            prompts.agent_plan_messages(question, history, selected_count=len(ids),
                                        strict=strict, compare=compare), structured=True)
        plan = _json_object(plan_raw)
    except Exception as exc:
        plan_error = str(exc) or type(exc).__name__
    if plan is None:
        if plan_error and plan_raw is None:
            trace.append(_step("plan", "规划", "warn", "规划请求失败"))
            return _finish(_result("智能研读 · 服务提示", plan_error), trace, budget)
        trace.append(_step("plan", "规划", "warn", "规划格式异常，使用保守路由"))
        plan = {}
    raw_intent = plan.get("intent")
    direct_answer = str(plan.get("direct_answer") or plan.get("answer") or "").strip()
    intent = _normalize_intent(raw_intent, guard, ids=ids, strict=strict,
                               has_direct_answer=bool(direct_answer))
    queries = _string_list(plan.get("queries") or plan.get("query"), limit=2)
    if intent != "chat":
        from src.retriever import (contextualize, feature_fallback_queries,
                                   feature_question, generic_feature_question)
        if generic_feature_question(question):
            # 泛化的“论文的特征是哪些”不沿用可能跑题的“核心特征/研究方法”改写：
            # 两组通用查询分别覆盖组成/用途与目标值，再加上原始问题，正好是三轮查询预算。
            queries = feature_fallback_queries()[:2]
        elif feature_question(question):
            # 保留提问已有具体限定；只在有空余名额时补一条通用特征/目标查询保底。
            for fallback in feature_fallback_queries():
                if len(queries) >= 2:
                    break
                if fallback not in queries:
                    queries.append(fallback)
        if not queries:
            queries = [contextualize(question, history)[:500]]
    trace.append(_step(
        "plan", "规划", "ok",
        f"{'普通对话' if intent == 'chat' else ('综合研读' if intent == 'mixed' else '论文核实')}"
        f" · {len(queries)} 组改写检索"))

    if intent == "chat":
        if not direct_answer:
            if budget.remaining <= 0:
                return _finish(_result("智能研读 · 回答未完成", "本轮模型调用额度不足。", [], [], budget.used),
                               trace, budget)
            try:
                budget.take()
                direct_answer = call_model(prompts.dialogue(question, history), structured=False).strip()
            except Exception as exc:
                return _finish(_result("智能研读 · 服务提示", str(exc) or "模型调用失败。", [], [], budget.used),
                               trace, budget)
        trace.append(_step("answer", "回答", "ok", "普通对话 · 直接回应"))
        return _finish(_result("智能研读 · 普通对话", direct_answer, [], [], budget.used),
                       trace, budget)

    mixed = intent == "mixed"
    sources = []
    fulltext_complete = False
    partial_fulltext = []
    if allow_fulltext and ids and fulltext_fn is not None:
        try:
            bundle = fulltext_fn() or {}
        except Exception as exc:
            trace.append(_step("evidence", "全文", "warn", f"全文读取失败，改用检索（{type(exc).__name__}）"))
            bundle = {}
        if bundle.get("complete") and bundle.get("sources"):
            sources = _renumber(bundle["sources"])
            fulltext_complete = True
            trace.append(_step(
                "evidence", "全文", "ok",
                f"完整读取 {len(sources)} 页 · {int(bundle.get('used_chars', 0))} 字符"
                f"（预算 {max_evidence_chars}）"))
        elif bundle:
            partial_fulltext = _renumber(bundle.get("sources") or [])
            trace.append(_step(
                "evidence", "全文", "warn",
                f"总全文约 {int(bundle.get('available_chars', 0))} 字符，超过预算 "
                f"{max_evidence_chars}；改用相关片段并补入不同页代表"))

    if not sources and ids and retrieve_fn is not None:
        query_plan = []
        for query in [*queries, question]:
            query = " ".join(str(query or "").split()).strip()
            if query and query not in query_plan:
                query_plan.append(query[:500])
        tried = []
        groups = []
        for query in query_plan[:3]:
            tried.append(query)
            try:
                groups.append(retrieve_fn(query) or [])
            except Exception:
                groups.append([])
        hits = _merge_retrieval_hits(
            groups, limit=max(1, int(getattr(cfg, "top_k", 5))),
            max_chars=max_evidence_chars, compare=compare)
        if not hits:
            for query in _alternate_queries(question, history, tried):
                tried.append(query)
                try:
                    groups.append(retrieve_fn(query) or [])
                except Exception:
                    groups.append([])
            hits = _merge_retrieval_hits(
                groups, limit=max(1, int(getattr(cfg, "top_k", 5))),
                max_chars=max_evidence_chars, compare=compare)
        sources = hits
        if sources:
            added_pages = 0
            if partial_fulltext:
                before_pages = len(sources)
                sources, added_pages = _append_representative_pages(
                    sources, partial_fulltext, max_chars=max_evidence_chars)
            trace.append(_step("evidence", "检索", "ok",
                               f"混合检索 {len(tried)} 组查询 · 保留 {len(sources)} 条证据"))
            if added_pages:
                trace.append(_step("evidence", "全文补充", "ok",
                                   f"优先相关片段，并补入 {added_pages} 页不同页代表"))
        elif partial_fulltext:
            sources = partial_fulltext
            trace.append(_step("evidence", "全文", "ok",
                               f"全文超出预算，按页分散保留 {len(sources)} 页"))
        else:
            trace.append(_step("evidence", "检索", "warn", "本轮没有召回可核实的论文证据"))

    if not sources:
        if strict or intent == "paper" or not ids:
            message = NO_PAPER if not ids else REFUSAL
            trace.append(_step("draft", "初稿", "skip", "没有原文证据，停止生成论文结论"))
            return _finish(_result("智能研读 · 证据不足", message, [], [], budget.used),
                           trace, budget)
        # mixed 但证据为空：只允许独立分析，不冒充论文事实。
        try:
            fallback = _safe_generate(
                generate_fn, question, history, [], True, feedback="",
                max_calls=budget.remaining, budget=budget)
        except Exception as exc:
            return _finish(_result("智能研读 · 回答未完成", str(exc) or "无法生成回答。", [], [], budget.used),
                           trace, budget)
        trace.append(_step("draft", "初稿", "ok", "无原文证据 · 仅展示独立分析"))
        return _finish(fallback, trace, budget)

    before = budget.used
    draft_max = max(1, min(2, budget.remaining - 2)) if budget.remaining > 2 else 1
    try:
        draft = _safe_generate(generate_fn, question, history, sources, mixed,
                               feedback="", max_calls=draft_max, budget=budget)
    except Exception as exc:
        trace.append(_step("draft", "初稿", "warn", "生成未完成"))
        return _finish(_result("智能研读 · 回答未完成", str(exc) or "无法生成回答。", [], [], budget.used),
                       trace, budget)
    has_draft_sources = bool(draft.get("sources"))
    has_draft_graph = _has_mermaid(draft)
    if has_draft_sources:
        draft_summary = f"初稿已完成 · {len(draft.get('sources', []))} 条来源"
    elif mixed:
        draft_summary = "初稿已完成 · 仅独立分析"
    else:
        draft_summary = "初稿未形成可核实回答"
    if has_draft_graph:
        draft_summary += " · 含流程图"
    elif diagram_requested(question):
        draft_summary += " · 流程图未生成"
    trace.append(_step("draft", "初稿", "ok", draft_summary))
    if budget.remaining <= 0:
        return _finish(draft, trace, budget)

    try:
        budget.take()
        critic_raw = call_model(
            prompts.agent_critic_messages(question, history, sources, draft.get("answer", "")),
            structured=True)
        critic = _json_object(critic_raw)
    except Exception as exc:
        trace.append(_step("review", "自检", "warn", "自检未完成，保留已校验初稿"))
        return _finish(draft, trace, budget)
    if critic is None:
        trace.append(_step("review", "自检", "warn", "自检格式异常，保留已校验初稿"))
        return _finish(draft, trace, budget)

    ok = _as_bool(critic.get("ok"), False)
    coverage_ok = _as_bool(critic.get("coverage_ok", ok), False)
    faithful = _as_bool(critic.get("faithful", ok), False)
    style_ok = _as_bool(critic.get("style_ok", ok), False)
    on_topic_ok = _as_bool(critic.get("on_topic_ok", style_ok), False)
    no_repetition_ok = _as_bool(critic.get("no_repetition_ok", style_ok), False)
    coherent_ok = _as_bool(critic.get("coherent_ok", style_ok), False)
    transitions_ok = _as_bool(critic.get("transitions_ok", style_ok), False)
    problem_types = _string_list(critic.get("problem_types"), limit=6, max_len=80)
    missing = _string_list(critic.get("missing"), limit=4, max_len=180)
    issues = _string_list(critic.get("issues"), limit=4, max_len=220)
    new_queries = _string_list(critic.get("queries"), limit=2, max_len=320)
    format_issue = _generic_feature_format_issue(
        question, draft.get("answer", ""), compare=compare, mixed=mixed
    )
    if format_issue:
        issues = [format_issue] + [item for item in issues if item != format_issue]
        issues = issues[:4]
        ok = False
        style_ok = False
    style_good = (style_ok and on_topic_ok and no_repetition_ok
                  and coherent_ok and transitions_ok and not problem_types)
    needs_work = ((not ok) or (not coverage_ok) or (not faithful) or (not style_good)
                  or bool(missing) or bool(issues) or (not has_draft_sources))
    if not needs_work:
        trace.append(_step("review", "自检", "ok", "证据覆盖、完整性、忠实性与表达组织通过"))
        return _finish(draft, trace, budget)

    trace.append(_step(
        "review", "自检", "warn",
        f"发现 {len(missing)} 项覆盖缺口、{len(issues)} 项待修订"
        + ("" if faithful else " · 忠实性需复核")
        + ("" if style_good else " · 表达组织需重写")))

    added = 0
    if new_queries and ids and retrieve_fn is not None and not fulltext_complete:
        extra_groups = []
        for query in new_queries:
            try:
                extra_groups.append(retrieve_fn(query) or [])
            except Exception:
                extra_groups.append([])
        extra = _merge_retrieval_hits(
            extra_groups, limit=max(1, int(getattr(cfg, "top_k", 5))),
            max_chars=max_evidence_chars, compare=compare)
        sources, added = _append_new_evidence(sources, extra, max_chars=max_evidence_chars)
        trace.append(_step("supplement", "补充检索", "ok" if added else "warn",
                           f"新增 {added} 条证据" if added else "未召回新的证据"))

    if budget.remaining <= 0:
        if not faithful:
            return _drop_untrusted(trace, budget, "忠实性未通过且调用额度不足，未展示初稿")
        trace.append(_step("revise", "修订", "skip", "模型调用额度不足，保留初稿"))
        return _finish(draft, trace, budget)

    if format_issue:
        critic_for_feedback = dict(critic)
        critic_for_feedback["issues"] = issues
        critic_for_feedback["style_ok"] = False
        feedback = _critique_feedback(critic_for_feedback)
    else:
        feedback = _critique_feedback(critic)
    try:
        revised = _safe_generate(generate_fn, question, history, sources, mixed,
                                 feedback=feedback, max_calls=budget.remaining, budget=budget,
                                 previous_answer=draft.get("answer", ""))
    except Exception as exc:
        if not faithful:
            return _drop_untrusted(trace, budget, "忠实性未通过且修订失败，未展示初稿")
        trace.append(_step("revise", "修订", "warn", "修订未完成，保留初稿"))
        return _finish(draft, trace, budget)
    if _bad_result(revised) or not revised.get("sources"):
        if not faithful:
            return _drop_untrusted(trace, budget, "忠实性未通过且修订稿不完整，未展示初稿")
        trace.append(_step("revise", "修订", "warn", "修订稿未通过完整性检查，保留初稿"))
        return _finish(draft, trace, budget)
    if has_draft_graph and not _has_mermaid(revised):
        if not faithful:
            return _drop_untrusted(trace, budget, "忠实性未通过且修订稿丢失流程图，未展示初稿")
        trace.append(_step("revise", "修订", "warn", "修订稿未保留流程图，保留初稿"))
        return _finish(draft, trace, budget)
    trace.append(_step("revise", "修订", "ok",
                       f"修订稿已完成 · {len(revised.get('sources', []))} 条来源"))
    return _finish(revised, trace, budget)
