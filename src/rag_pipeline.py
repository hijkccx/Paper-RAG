"""先判断是否需要论文，然后分开处理通用对话、原文核实和综合分析。"""
import inspect
import json
import re
from src import llm_client
from src.citation import (
    evidence_sentences, merge_sources, validate_diagram_only,
    InvalidAnswer, REFUSAL, NO_PAPER)
from src.intent import classify, Intent, social_reply
from src.llm_client import ModelUnavailable
from src.full_answer import validate_full_answer
from src.mermaid import diagram_requested
from src.prompts import one_paragraph
from src.retriever import asks_inputs, contextualize, input_support, retrieve
from src.sections import listed_contributions, overview_kind
from src.terminology import concepts, matches


_NOISE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]|ð[^。]{0,40}Þ|"
    r"(?i:https?://|\bdoi\s*:|\bvol\.\s*\d+)|(?:[A-Z]{2,} [A-Z][a-z]+,\s*){2,}|"
    r"(?im:^\s*(?:收稿日期|通讯作者|corresponding author|author affiliations))")
_MATH = re.compile(r"[∑∫∀⊙]|(?:[\d.−-]+\s+){6}|^~?\w{1,8}\s*=\s*[^，。]+[\(\[]", re.M)
_PROPOSED = re.compile(
    r"(?:本文|本研究|本工作|我们|^所)(?:的)?(?:提出|开发|设计|构建|引入|方法|模型)|"
    r"(?:提出|开发|设计)了?一种|"
    r"\b(?:we (?:propos|present|develop|introduc)|our (?:method|model|approach)|the proposed)", re.I)
_PURPOSE = re.compile(r"为(?:了)?(?:解决|改善|应对|克服|避免)|\bto (?:address|solve|overcome|tackle)\b", re.I)
_DECISION = re.compile(
    r"(?:选[择取]|选用|激活|筛选)[^，。；]{0,8}(?:得分|分数|概率|权重|置信度|阈值|最[大小高低])|"
    r"(?:得分|概率|权重|置信度|阈值)[^，。；]{0,12}(?:选[择取]|激活)|"
    r"\b(?:select\w*|choos\w*|pick\w*).{0,45}(?:score|highest|lowest|probability|threshold)|"
    r"\b(?:highest|lowest).{0,45}(?:selected|chosen)|\barg\s*max\b", re.I)


def _excerpt_sentences(hit, overview, formula):
    sentences = iter(evidence_sentences(hit).values())
    for sentence in sentences:
        # 摘要常用分号连接方法的前后两个步骤。仅在原文确实连续时一起展示。
        if overview and sentence.endswith("；"):
            following = next(sentences, "")
            if len(sentence + following) <= 210 and sentence + following in hit["excerpt"]:
                sentence += following
            else:
                yield sentence
                sentence = following
        if _NOISE.search(sentence) or (not formula and _MATH.search(sentence)):
            # PDF 页眉或损坏的公式可能与正文处在同一个句号内。
            for line in sentence.splitlines():
                if _NOISE.search(line) or (not formula and (_MATH.search(line) or line.endswith(("：", ":")))):
                    continue
                if re.search(r"[\u3400-\u9fff]{5}|[a-z]{6}", line, re.I):
                    yield line.strip()
        elif sentence:
            yield sentence


def _short_excerpt(text, inputs, decision=None):
    if decision:
        # 决策规则前常有长串超参数，用原句的分句边界截取，保留条件和对象。
        prefix = text[:decision.start()]
        cut = max(prefix.rfind(char) for char in ("，", "；", "; ", ", "))
        if cut >= 50 and (len(prefix) >= 160 or re.search(r"\d", prefix[:cut])):
            text = "…" + text[cut+1:].lstrip()
    if len(text) <= 210:
        return text
    if inputs:
        # 保留原句的变量名、维度及枚举，略去很长的向量展开式。
        pieces = re.split(r"=\s*\[[^\]]+\]", text)
        if len(pieces) > 1:
            useful = [part for i, part in enumerate(pieces)
                      if (i == 0 and len(part) <= 48) or "、" in part
                      or re.search(r"\d+\s*[×xX]\s*\d+", part)]
            if len(useful) >= 2 and len("…".join(useful)) <= 220:
                return "…".join(useful) + ("…" if useful[-1] != pieces[-1] else "")
    cut = max(text.rfind(char, 100, 210) for char in ("，", "；", ", ", "; ", " "))
    return text[:cut if cut > 0 else 210].rstrip() + "…"


def excerpt_answer(hits, compare, question):
    """正文只给出相关的短摘录，完整片段留在原文展开框。"""
    groups = concepts(question)
    inputs = asks_inputs(question)
    overview = overview_kind(question)
    choice = any(group[0] == "选择" for group in groups)
    structure = choice or compare or re.search(r"网络|结构|架构|\b(?:network|architecture)\b", question, re.I)
    formula = re.search(r"公式|推导|方程|\b(?:formula|equation|derivation)\b", question, re.I)
    examples = re.search(r"举例|例子|哪些|哪里来|来源|examples?|derived from", question, re.I)
    measure = re.search(r"采集|测量|收集|measure|collect", question, re.I)
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    candidates = []
    for hit in hits:
        for sentence in _excerpt_sentences(hit, overview, formula):
            text = " ".join(sentence.split())  # 只用于评分，输出仍取原文
            score = 2 * sum(bool(matches(text, g)) for g in groups)
            if chinese == bool(re.search(r"[\u3400-\u9fff]", text)):
                score += 1
            if len(text) < 12 or re.match(r"^(?:图|表|Fig\.?|Table)\s*\d+", text, re.I):
                score -= 3
            if re.search(r"(?:等|et al\.?)\s*\[\d+|^\d+，", text, re.I):
                score -= 5
            if inputs:
                score += 2 * input_support(text)
                if examples and re.search(r"、|such as|e\.g\.|including", text, re.I):
                    score += 3
                    if re.search(r"提取|导出|辨识|测得|用作|derived|extracted|measured", text, re.I):
                        score += 2
            if measure and re.search(r"采集|测量|测得|measure|collect", text, re.I):
                score += 2
            if structure and re.search(r"(?:网络|模型|方法).{0,12}采用|(?:network|model|method) uses", text, re.I):
                score += 3
            if overview:
                score += 4 * bool(_PROPOSED.search(text)) + 6 * bool(_PURPOSE.search(text))
                if re.search(r"用于|实现|以增强|以提高|估计|预测|并结合|to (?:predict|estimate|monitor|improve)", text, re.I):
                    score += 2
                if "；" in text and re.search(r"采用|构建|提取", text):
                    score += 3
                if re.search(r"主要贡献如下|contributions are as follows|(?:关键词|keywords):", text, re.I):
                    score -= 4
            decision = _DECISION.search(sentence) if choice else None
            if decision:
                score += 9
            candidates.append((score, hit, _short_excerpt(sentence, inputs, decision)))
    lines, seen, papers = [], set(), set()
    for _, hit, text in sorted(candidates, key=lambda c: -c[0]):
        if (compare and hit["paper_id"] in papers) or (not compare and text in seen):
            continue
        seen.add(text)
        papers.add(hit["paper_id"])
        label = f"{hit['filename']} · " if compare else ""
        lines.append(f"{text}  [{hit['number']}] {label}第 {hit['page']} 页")
        if not compare and len(lines) == 2:
            break
    return "\n\n".join(lines) or REFUSAL


def _reply(mode, answer, sources=None):
    return {"mode": mode, "answer": answer, "sources": sources or []}


def _author_list(question, hits):
    if overview_kind(question) != "contribution":
        return None
    points = listed_contributions(hits)
    if not points:
        return None
    lines = ["作者列出的贡献与验证结果（原文摘录）"]
    sources = {}
    for i, (hit, point) in enumerate(points, 1):
        n = hit["number"]
        lines.append(f"{i}. {' '.join(point.split())} [{n}]")
        sources[n] = hit
    return _reply("本地摘录", "\n\n".join(lines), list(sources.values()))


def _draft_answer_text(raw):
    """从失败的原始回复中取出可读原稿，供整稿重写参考；不改动原稿。"""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return str(raw or "")
    if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
        return obj["answer"]
    return str(raw or "")


def _default_diagram_retry(cfg, question, history, sources, compare, *, mixed=False,
                           previous_error=None, previous_text=None):
    return llm_client.generate_full_answer_diagram(
        cfg, question, history, sources, compare, mixed=mixed,
        previous_error=previous_error, previous_answer=previous_text)


def _diagram_block(code):
    """把已校验的 Mermaid 源码包装成独立附件代码块；空值返回空串。"""
    code = str(code or "").strip()
    if not code:
        return ""
    if code.startswith("```"):
        return code
    return f"```mermaid\n{code}\n```"


def _call_generator(generator, cfg, question, history, hits, compare, mixed,
                    previous_answer="", errors=None):
    """调用新的整稿生成器；仅对不接受重写字段的旧回调省去可选参数。"""
    kwargs = {"mixed": mixed}
    try:
        parameters = inspect.signature(generator).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    names = {parameter.name for parameter in parameters}
    accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD
                         for parameter in parameters)
    if accepts_kwargs or "previous_answer" in names:
        kwargs["previous_answer"] = previous_answer or ""
    if accepts_kwargs or "errors" in names:
        kwargs["errors"] = errors
    return generator(cfg, question, history, hits, compare, **kwargs)


def _generate(cfg, question, history, hits, compare, mixed, missing, generator,
              diagram_generator=None, analysis_generator=None, previous_answer=""):
    """整篇 answer 只校验、只原样返回；无效时整稿重写一次，失败不展示任何未通过稿。"""
    asked_diagram = diagram_requested(question)

    def attempt(prev_answer="", errors=None):
        raw = _call_generator(generator, cfg, question, history, hits, compare, mixed,
                              previous_answer=prev_answer, errors=errors)
        try:
            return raw, validate_full_answer(raw, hits, mixed=mixed), None
        except InvalidAnswer as exc:
            return raw, None, exc

    raw = None
    raw, validated, first_error = attempt(previous_answer)
    if first_error is not None:
        rewrite_draft = _draft_answer_text(raw) if raw is not None else (previous_answer or "")
        errors = [str(first_error)]
        raw2, validated2, second_error = attempt(rewrite_draft, errors)
        if second_error is not None:
            raise InvalidAnswer(
                "模型回答未通过原文校验，未展示未通过稿。"
                f"初稿错误：{first_error}；整稿重写后错误：{second_error}"
            ) from None
        raw, validated = raw2, validated2

    # answer 是模型返回的原始字符串，必须逐字符透传；程序不删句、不改标点/空行/编号。
    answer = validated["answer"]
    citations = validated.get("citations", [])
    sources = validated.get("sources", [])
    diagram = validated.get("diagram")
    diagram_error = validated.get("diagram_error")

    # 流程图是独立附件：只校验/恢复图形，不改写 answer。
    if asked_diagram and not diagram and hits:
        retry_generator = diagram_generator or _default_diagram_retry
        previous_error = diagram_error or "首次回答没有返回可核实的 diagram。"
        try:
            retry_raw = retry_generator(
                cfg, question, history, hits, compare, mixed=mixed,
                previous_error=previous_error, previous_text=answer)
            retry_code, retry_sources, retry_note = validate_diagram_only(retry_raw, hits)
        except ModelUnavailable as exc:
            diagram_error = f"补充构图请求失败：{exc}"
        except InvalidAnswer as exc:
            diagram_error = str(exc) or "流程图格式不符。"
        else:
            if retry_code:
                diagram = retry_code
                diagram_error = None
                sources = merge_sources(sources, retry_sources, hits)
            else:
                diagram_error = retry_note or "模型未返回可核实的 diagram。"

    if not hits and not mixed:
        return _reply("证据不足", missing or answer)
    mode = "综合分析" if mixed else "原文核实"
    if not sources:
        mode = "通用分析 · 无论文依据"
    result = _reply(f"{mode} · {cfg.model}", answer, sources)
    result["citations"] = citations
    result["diagram"] = _diagram_block(diagram)
    result["diagram_error"] = diagram_error or ""
    return result


def _respond(library, question, ids, history, cfg, online, compare, expand, strict, generator,
             diagram_generator=None):
    intent = classify(question, history, selected=bool(ids), compare=compare, strict=strict)
    small_talk = social_reply(question)
    if not online:
        if small_talk:
            return _reply("日常交流", small_talk)
        if not ids and intent == Intent.CHAT:
            return _reply("本地模式", "打开侧栏的「启用大模型生成」即可聊天、解释概念或写代码，无需上传论文。")
        # 未启用在线服务时，只执行本地检索，不把片段当作模型的推理。
        intent = Intent.FACT

    query = ""
    if intent == Intent.AUTO:
        intent, output = llm_client.plan_or_answer(cfg, question, history)
        if intent == Intent.CHAT:
            return _reply("普通对话 · " + cfg.model, output)
        query = output
    if intent == Intent.CHAT:
        return _reply("普通对话 · " + cfg.model, llm_client.chat(cfg, question, history))

    mixed = intent == Intent.MIXED
    hits = []
    if ids:
        search = query or contextualize(question, history)
        hits = retrieve(library, search, ids, cfg.top_k, cfg.min_score, compare, expand)
    missing = REFUSAL if ids else NO_PAPER
    if diagram_requested(question):
        missing += "\n\n没有可核实的原文证据，不能为论文绘制流程图，也不会用常识补造。"
    if not hits and not mixed:
        if not online and ids:
            missing += "\n\n如需解释概念或讨论研究思路，可在侧栏打开「启用大模型生成」。"
        return _reply("证据不足" if ids else "待选论文", missing)

    if not online:
        result = _author_list(question, hits) or _reply("本地摘录", excerpt_answer(hits, compare, question), hits)
    else:
        try:
            result = _generate(cfg, question, history, hits, compare, mixed, missing, generator,
                               diagram_generator)
        except InvalidAnswer:
            notice = "模型回答未通过原文校验，未展示未通过稿。请重试或换一种问法。"
            if diagram_requested(question):
                notice += " 未展示流程图。"
            return _reply("回答未完成", notice)
        except ModelUnavailable as exc:
            notice = str(exc)
            if diagram_requested(question):
                notice += " 未展示流程图。"
            return _reply("服务提示", notice)

    if compare and hits:
        used = {r["paper_id"] for r in result["sources"]}
        absent = [p["name"] for p in library.db.papers() if p["id"] in ids and p["id"] not in used]
        if absent:
            result["notice"] = "以下论文没有可引用的结论：" + "、".join(absent)
    return result


def _agentic_turn(library, question, ids, history, cfg, *, compare, expand, strict,
                  allow_fulltext):
    from src.agentic import CallBudget, MAX_EVIDENCE_CHARS, run_agentic

    call_budget = CallBudget(5)

    def call_model(messages, *, structured=False):
        return llm_client._complete(cfg, messages, structured=structured)

    def generate_fn(question_, history_, hits_, mixed_, *, feedback="", max_calls=1,
                    budget=None, previous_answer=""):
        active_budget = budget or call_budget
        before = active_budget.used
        limit = min(active_budget.limit, before + max(1, int(max_calls)))

        def guarded_generate(cfg_, q_, h_, sources_, compare_, *, mixed=False,
                             previous_answer="", errors=None):
            if active_budget.used >= limit:
                raise ModelUnavailable("已达到本轮模型调用上限。")
            active_budget.take()
            combined_errors = errors
            if feedback and not combined_errors:
                combined_errors = feedback
            elif feedback and combined_errors:
                if isinstance(combined_errors, (list, tuple)):
                    combined_errors = [feedback, *combined_errors]
                else:
                    combined_errors = f"{feedback}\n{combined_errors}"
            return llm_client.generate_full_answer(
                cfg_, q_, h_, sources_, compare_, mixed=mixed,
                previous_answer=previous_answer or "", errors=combined_errors)

        def guarded_analysis(cfg_, q_, h_):
            if active_budget.used >= limit:
                raise ModelUnavailable("已达到本轮模型调用上限。")
            active_budget.take()
            return llm_client.independent_analysis(cfg_, q_, h_)

        def guarded_diagram(cfg_, q_, h_, sources_, compare_, *, mixed=False,
                            previous_error=None, previous_text=None):
            if active_budget.used >= limit:
                raise ModelUnavailable("已达到本轮模型调用上限。")
            active_budget.take()
            return llm_client.generate_full_answer_diagram(
                cfg_, q_, h_, sources_, compare_, mixed=mixed,
                previous_error=previous_error, previous_answer=previous_text)

        missing = REFUSAL if ids else NO_PAPER
        if diagram_requested(question_):
            missing += "\n\n没有可核实的原文证据，不能为论文绘制流程图，也不会用常识补造。"
        try:
            result = _generate(cfg, question_, history_, hits_, compare, mixed_, missing,
                               guarded_generate, guarded_diagram, guarded_analysis,
                               previous_answer=previous_answer)
        except InvalidAnswer as exc:
            # 用户只看到独立失败提示；详细错误已在整稿重写/修订请求中传给模型。
            raise InvalidAnswer("模型回答未通过原文校验，未展示未通过稿。请重试或换一种问法。") from exc
        result = dict(result)
        result["model_calls"] = active_budget.used - before
        return result

    def retrieve_fn(query):
        return retrieve(library, query, ids, cfg.top_k, cfg.min_score, compare, expand)

    def fulltext_fn():
        from src.fulltext_reader import DEFAULT_FULLTEXT_BUDGET, build_fulltext_bundle
        return build_fulltext_bundle(
            library, ids, budget=min(DEFAULT_FULLTEXT_BUDGET, MAX_EVIDENCE_CHARS))

    try:
        result = run_agentic(
            question, history, cfg, ids=ids, strict=strict, compare=compare, expand=expand,
            allow_fulltext=allow_fulltext, budget=call_budget, call_model=call_model,
            retrieve_fn=retrieve_fn, fulltext_fn=fulltext_fn, generate_fn=generate_fn,
            max_evidence_chars=MAX_EVIDENCE_CHARS)
    except ModelUnavailable as exc:
        result = _reply("智能研读 · 服务提示", str(exc))
        result["trace"] = [{"stage": "service", "label": "服务", "status": "warn",
                            "summary": "模型服务暂不可用，未完成本轮智能研读"}]
        result["model_calls"] = call_budget.used

    if compare and result.get("sources"):
        used = {source["paper_id"] for source in result["sources"]}
        absent = [paper["name"] for paper in library.db.papers()
                  if paper["id"] in ids and paper["id"] not in used]
        if absent:
            result["notice"] = "以下论文没有可引用的结论：" + "、".join(absent)
    return result


def ask(library, sid, question, ids, cfg, *, online=False, compare=False, expand=True,
        strict=False, generator=None, diagram_generator=None, agentic=False,
        allow_fulltext=False):
    question = question.strip()
    if not 1 <= len(question) <= 1200:
        raise ValueError("请输入 1~1200 个字符的问题。")
    history = library.db.history(sid, ids, cfg.history_turns)
    try:
        if online and agentic:
            result = _agentic_turn(
                library, question, ids, history, cfg, compare=compare, expand=expand,
                strict=strict, allow_fulltext=bool(allow_fulltext))
        else:
            result = _respond(library, question, ids, history, cfg, online, compare, expand,
                              strict, generator or llm_client.generate_full_answer, diagram_generator)
    except ModelUnavailable as exc:
        prefix = "智能研读 · 服务提示" if online and agentic else "服务提示"
        result = _reply(prefix, social_reply(question) or str(exc))
        if online and agentic:
            result["trace"] = [{"stage": "service", "label": "服务", "status": "warn",
                                "summary": "模型服务暂不可用，未完成本轮智能研读"}]
    library.db.save_turn(sid, ids, question, result)
    return result
