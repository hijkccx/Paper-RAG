"""校验论文事实的出处和逐字引文。专业背景与分析单独展示。"""
import json
import re
import unicodedata

from src.mermaid import MAX_LABEL_CHARS, build_evidence_mermaid, sanitize_source

REFUSAL = "本轮检索没有找到足以回答这个问题的原文，暂时无法核实。可以补充论文名、指标或具体实验条件。"
NO_PAPER = "尚未选择论文，无法核实具体文献内容。请先上传或选中要查阅的论文。"


class InvalidAnswer(ValueError):
    pass


def evidence_sentences(source):
    """给本轮片段内的原句编号。提示词与引用校验共用同一种切分方式。"""
    text = source["excerpt"]
    parts = re.split(r"(?<=[。！？!?])\s*|(?<=\.)\s+(?=[A-Z])|(?<=；)(?=[\u3400-\u9fff])|\n{2,}", text)
    sentences = (s.strip() for s in parts if s.strip())
    return {f"S{source['number']}-{i}": s for i, s in enumerate(sentences, 1)}


def continuation_hints(sources):
    """提示模型核对前后两句，不自动为未引用的片段补引文。"""
    ordered = []
    for src in sources:
        suffix = src.get("chunk_id", "").rsplit(":", 1)[-1]
        if suffix.isdigit() and src.get("paper_id") and src["excerpt"].strip():
            ordered.append((src["paper_id"], int(suffix), src))
    ordered.sort(key=lambda row: row[:2])
    links = []
    for (pid, idx, before), (other, nxt, after) in zip(ordered, ordered[1:]):
        if pid != other or after["page"] - before["page"] not in (0, 1):
            continue
        # 跨页的同一份编号列表之间可能跳过单独成块的短页眉、页脚。
        same_list = before.get("contribution_list") and after.get("contribution_list")
        if nxt - idx != 1 and not (same_list and 1 < nxt - idx <= 3):
            continue
        left = evidence_sentences(before)
        right = evidence_sentences(after)
        last, first = next(reversed(left)), next(iter(right))
        if (not re.search(r"[。！？.!?：:]$", left[last])
                and not re.match(r"^(?:[（(]?\d+[)）]|图\d|表\d|[A-Z][a-z]+:)", right[first])):
            links.append([last, first])
    return links


def _compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def _numbers(text):
    text = unicodedata.normalize("NFKC", text).replace("−", "-").casefold()
    # “70 percent / 70 per cent”与“70%”是同一数值；只认 percent 完整单词，
    # 不把“percentage points”或“71 percent”误当成 70%。
    text = re.sub(
        r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*(?:%|percent(?![a-z0-9])|per\s+cent(?![a-z0-9]))",
        r"\1%", text)
    text = re.sub(r"\s+%", "%", text)
    # 学术排版常将较长的小数分组，如 0.003 2。
    text = re.sub(r"(\d+\.\d{3})[ \u2009](\d{1,3})(?!\d)", r"\1\2", text)
    # 保留小数、百分比和科学计数法中的符号和指数，避免把正负值视为同一个结果。
    return set(re.findall(r"(?<![\d.])[-+]?(?:\d*\.\d+(?:e[+-]?\d+)?%?|\d+e[+-]?\d+%?|\d+%)", text))


def _shapes(text):
    return set(re.findall(r"(\d+)\s*[×xX*]\s*(\d+)", unicodedata.normalize("NFKC", text)))


_CAUSAL_CUE = re.compile(
    r"导致|致使|造成|引起|使得|归因|"
    r"\b(?:causes?|caused|causing|leads? to|led to|leading to|results? in|"
    r"resulted in|resulting in|contribut(?:e|es|ed|ing) to|"
    r"attribut(?:e|ed|able) to|as a result of|because of|due to)\b",
    re.I)
_SUMMARY_START = re.compile(
    r"^\s*(?:(?:因此|所以|因而|从而|由此可见|也就是说|换言之)[，,：:]?\s*|"
    r"(?:therefore|thus|hence|in other words)\b[，,：:]?\s*)",
    re.I)
_RESTATEMENT_CUE = re.compile(
    r"不是.{0,14}(?:输入|特征|目标|标签|输出)|并非.{0,14}(?:输入|特征|目标|标签|输出)|"
    r"而非.{0,14}(?:输入|特征|目标|标签|输出)|"
    r"(?:是|属于|即为|也就是).{0,14}(?:训练目标|输入特征|目标值|标签|输入|输出)", re.I)
_DEPENDENT_START = re.compile(
    r"^\s*(?:因此|所以|因而|从而|然而|但是|不过|同时|此外|另外|而且|并且|"
    r"具体(?:来说|而言)?|例如|比如|其中|这些|这种|这一|该(?!文|篇|研)|上述|前述|"
    r"在此基础上|据此|由此|"
    r"(?:therefore|thus|hence|however|but|also|moreover|furthermore|specifically|"
    r"for example|for instance|these|this|such|it|they|in addition)\b)",
    re.I)


def _unsupported_connectors(text, evidence):
    """只拦截明确断言因果、但所引证据没有因果提示的表达。

    普通顺序、转折、对照与自然的“第一步/先使用/first cycle/second-order”等转述
    不在这里硬性否决，交给模型语义自检；避免因原文没有出现同类词而误删正确事实。
    """
    if _CAUSAL_CUE.search(text) and not _CAUSAL_CUE.search(evidence):
        return ["cause"]
    return []


_ROLE_VOCAB = (
    "是 不是 并非 而非 属于 即 为 的 其 或 而 也 还 及 与 和 作为 训练 目标 目标值 "
    "标签 输出 任务 特征 输入 变量 特征值 值 角色 学习 预测 表示 指 用来 用于 "
    "is are was were be being been not no nor a an the as of for to than rather instead but and or "
    "in on with by at from training target targets input inputs feature features label labels "
    "output outputs task tasks learning objective objectives prediction value values variable "
    "variables role roles used use uses using given take takes taken"
)


def _content_tokens(text):
    """把文本压成中文单字、英文词和数字，供“是否引入新变量/条件”的保守比较。"""
    value = unicodedata.normalize("NFKC", text).casefold()
    return set(re.findall(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*|"
                          r"\d+(?:\.\d+)?%?|[\u3400-\u9fff]", value))


_ROLE_TOKENS = _content_tokens(_ROLE_VOCAB)
_SENTENCE_MARK = re.compile(r"[。！？!?]|(?<=[a-z])\.(?=\s|$)")
_ROLE_WORDS = (
    "是", "不是", "并非", "而非", "属于", "即", "为", "的", "作为", "训练",
    "目标", "目标值", "标签", "输出", "任务", "特征", "输入", "变量", "值",
    "角色", "学习", "预测", "表示", "指", "用来", "用于",
    "其", "或", "而", "也", "还", "及", "与", "和",
)
_ROLE_CHARS = set("".join(_ROLE_WORDS))


def _cjk_bigrams(text):
    value = unicodedata.normalize("NFKC", str(text or ""))
    found = set()
    for part in re.findall(r"[\u3400-\u9fff]+", value):
        found.update(part[i:i + 2] for i in range(len(part) - 1))
    return found


_ROLE_BIGRAMS = set()
for _left in _ROLE_WORDS:
    for _right in _ROLE_WORDS:
        _ROLE_BIGRAMS |= _cjk_bigrams(_left + _right)


def _trim_repeated_summary(text):
    """仅去掉“分号 + 因此/所以 + 原句变量与重复角色”的简单定义复述。

    出现新变量、新数字、时间/条件限定、多句，或前半句本身含多句时保持原样；
    普通的“因此”推论不截断，交由模型语义自检判断，避免误删正常结句。
    """
    if not isinstance(text, str) or len(re.findall(r"[；;]", text)) != 1:
        return text
    pattern = re.compile(
        r"[；;]\s*(?=(?:因此|所以|因而|从而|由此可见|也就是说|换言之|"
        r"therefore|thus|hence|in other words))", re.I)
    match = pattern.search(text)
    if not match:
        return text
    prefix, tail = text[:match.start()].strip(), text[match.end():].strip()
    if not prefix or not tail or _SENTENCE_MARK.search(prefix):
        return text
    content = _SUMMARY_START.sub("", tail).strip()
    if not content or not _RESTATEMENT_CUE.search(content):
        return text
    marks = list(_SENTENCE_MARK.finditer(content))
    if len(marks) > 1 or (marks and marks[0].end() < len(content)):
        return text
    prefix_tokens = _content_tokens(prefix)
    content_tokens = _content_tokens(content)
    if content_tokens - (prefix_tokens | _ROLE_TOKENS):
        return text
    # 中文新变量可能由原句不同词里的单字组成（如“电压/容量”拼出“电容”），
    # 用连续二元词再核一次；只放行角色词与已有变量之间的跨词二元词。
    prefix_bigrams = _cjk_bigrams(prefix)
    prefix_chars = set(re.findall(r"[\u3400-\u9fff]", prefix))
    for bigram in _cjk_bigrams(content) - (prefix_bigrams | _ROLE_BIGRAMS):
        if not (any(ch in _ROLE_CHARS for ch in bigram)
                and all(ch in _ROLE_CHARS or ch in prefix_chars for ch in bigram)):
            return text
    # 至少重复一个原句中的非角色变量（如 A/B/电压），而不只是泛泛改写角色词。
    if not content_tokens & (prefix_tokens - _ROLE_TOKENS):
        return text
    ending = "" if prefix[-1] in "。！？.!?" else "。"
    return prefix.rstrip(" ，,；;") + ending


def _table_percentages(text, pairs, lookup):
    """只认已引用表头中标有 /% 的首列。续块必须与上块同页且有完全相同的交叠行。"""
    found = set()
    previous = None
    for number, quote in pairs:
        src = lookup[number]
        page = (src.get("paper_id"), src.get("page"))
        suffix = src.get("chunk_id", "").rsplit(":", 1)[-1]
        index = int(suffix) if suffix.isdigit() else None
        lines = unicodedata.normalize("NFKC", quote).replace("−", "-").splitlines()
        width = None
        if (previous and all(page) and index is not None
                and previous[:3] == (page, index, lines[0].split())):
            width = previous[3]
        previous = None
        for line in lines:
            fields = line.split()
            if width and len(fields) == width and all(
                    re.fullmatch(r"[-+]?\d+(?:\.\d+)?", v) for v in fields):
                found.add(fields[0] + "%")
                if index is not None:
                    previous = (page, index + 1, fields, width)
                continue
            width, previous = None, None
            header = re.search(r"([A-Za-z][A-Za-z0-9_]*)\s*/\s*%\s+(.+)$", line)
            if header and re.search(rf"(?<![a-z]){header[1]}(?![a-z])", text, re.I):
                columns = header[2].split()
                if all(re.fullmatch(r"[A-Za-z]\w*", name) for name in columns):
                    width = len(columns) + 1
    return found


# A cited lead/lag is not an absolute cycle index, even if it contains the same integer.
_RELATIVE_ZH = re.compile(
    r"(?:领先|提前|滞后|早于?|晚于?)\s*(?:大约|约|近)?\s*(\d+)\s*(?:次)?\s*(?:循环|周期)"
    r"|(?<!\d)(\d+)\s*(?:次)?\s*(?:循环|周期)\s*[)）]?\s*(?:早于|晚于|之前|之后|提前|滞后)"
)
_ABSOLUTE_ZH = re.compile(
    r"(?:在|于|到|第)\s*(?:大约|约|近)?\s*(\d+)\s*(?:次)?\s*(?:循环|周期)"
    r"(?!\s*[)）]?\s*(?:早于|晚于|之前|之后|提前|滞后))"
)
_RELATIVE_EN = re.compile(
    r"(?<!\w)(\d+)\s+cycles?\s+(?:earlier|later|ahead|before|after)\b", re.I
)
_ABSOLUTE_EN = re.compile(
    r"\b(?:at|by|in)\s+(?:about\s+|around\s+|approximately\s+)?"
    r"(?:cycles?\s+(\d+)|(\d+)\s+cycles?\b(?!\s+(?:earlier|later|ahead|before|after)\b))", re.I
)


def _cycle_counts(value, *patterns):
    value = unicodedata.normalize("NFKC", value)
    return {int(n) for pattern in patterns for hit in pattern.finditer(value)
            for n in hit.groups() if n is not None}


def _check_fact_parts(item, lookup, sentences):
    """校验一条事实，返回去掉引用编号的展示文本、引用编号和原句对。"""
    if not isinstance(item, dict):
        raise InvalidAnswer("结论格式不符。")
    text, refs, quotes = item.get("text"), item.get("refs"), item.get("quotes")
    if "spans" in item:
        spans = item["spans"]
        if (not isinstance(spans, list) or not spans
                or any(not isinstance(s, str) or s not in sentences for s in spans)):
            raise InvalidAnswer("引用的句子不在本轮原文中。")
        # 由程序回取原句，不让模型重抄有公式、上下标和换行的 PDF。
        refs, quotes = zip(*(sentences[s] for s in spans))
        refs, quotes = list(refs), list(quotes)
    if (not isinstance(text, str) or not text.strip() or re.search(r"\[\s*\d+", text)
            or not isinstance(refs, list) or not refs
            or any(type(n) is not int or n not in lookup for n in refs)):
        raise InvalidAnswer("引用编号不在本轮证据中。")
    if "```" in text or re.search(
            r"(?im)^\s*(?:flowchart|graph)\s*(?:(?:TB|TD|BT|RL|LR)\b|$)", text):
        raise InvalidAnswer("结论文字中不能夹带图表源代码。")
    if not isinstance(quotes, list) or len(quotes) != len(refs):
        raise InvalidAnswer("缺少可核对的原文摘录。")
    for number, quote in zip(refs, quotes):
        if (not isinstance(quote, str) or not _compact(quote)
                or _compact(quote) not in _compact(lookup[number]["excerpt"])):
            raise InvalidAnswer("引用摘录与原文不符。")
    evidence = " ".join(quotes)
    absolute = _cycle_counts(text, _ABSOLUTE_ZH, _ABSOLUTE_EN)
    relative_evidence = _cycle_counts(evidence, _RELATIVE_ZH, _RELATIVE_EN)
    absolute_evidence = _cycle_counts(evidence, _ABSOLUTE_ZH, _ABSOLUTE_EN)
    if (absolute & relative_evidence) - absolute_evidence:
        raise InvalidAnswer("引文只支持相对循环提前量或滞后量，不能作为绝对循环编号。")
    missing = _numbers(text) - _numbers(evidence)
    if missing and all(value.endswith("%") for value in missing):
        missing -= _table_percentages(text, zip(refs, quotes), lookup)
    if missing or _shapes(text) - _shapes(evidence):
        raise InvalidAnswer("回答中的数值与引文不匹配。")
    display = neutralize_section_markers(text.strip())
    ordered_refs = list(dict.fromkeys(refs))
    return display, ordered_refs, list(zip(refs, quotes))


def _check_fact(item, lookup, sentences):
    display, refs, pairs = _check_fact_parts(item, lookup, sentences)
    return display + " " + " ".join(f"[{n}]" for n in refs), pairs


def without_refs(value):
    # 只给论文事实附证据序号。保留代码中的数组下标。
    pieces = value.strip().split("```")
    for i in range(0, len(pieces), 2):
        pieces[i] = re.sub(r"(?<![A-Za-z0-9_\]])\[\d+(?:\s*[,，]\s*\d+)*\]", "", pieces[i])
    return "```".join(pieces).strip()


def _selected(used, sources):
    return [dict(s, excerpt="\n…\n".join(used[s["number"]])) for s in sources if s["number"] in used]


def _record(used, pairs):
    for number, sentence in pairs:
        snippets = used.setdefault(number, [])
        if sentence not in snippets:
            snippets.append(sentence)


def _mixed_answer(obj, facts, used, has_facts, errors, missing):
    sections = ["【论文依据】\n" + (facts or missing)]
    if errors:
        # 不展示可能依赖错误前提的综合推断。
        return obj, sections[0], used, has_facts, True, errors
    for key, label in (("background", "专业背景"), ("analysis", "模型分析与建议")):
        value = obj.get(key) or ""
        if not isinstance(value, str):
            raise InvalidAnswer("补充说明格式不符。")
        value = neutralize_section_markers(without_refs(value))
        if value:
            sections.append(f"【{label}】\n" + value)
    if not facts and len(sections) == 1:
        return obj, sections[0], used, False, True, errors
    return obj, "\n\n".join(sections), used, has_facts, False, errors


def _validate_narrative(raw_segments, lookup, sentences):
    """校验有序叙述子句，返回整段文本、引用使用表、是否有事实和局部错误。

    每个 segment 都用与旧 items 完全相同的 ``_check_fact_parts`` 校验；
    额外限制受控衔接，并在前一片段被省略时丢弃依赖它的续句，避免断裂或误导连接。
    """
    if not isinstance(raw_segments, list) or not raw_segments:
        raise InvalidAnswer("缺少可核验的叙述片段。")
    parsed, errors = {}, []
    for index, segment in enumerate(raw_segments):
        if not isinstance(segment, dict):
            errors.append(InvalidAnswer("叙述片段格式不符。"))
            continue
        segment_text = _trim_repeated_summary(segment.get("text"))
        try:
            display, refs, pairs = _check_fact_parts(
                {"text": segment_text, "spans": segment.get("spans")},
                lookup, sentences)
        except InvalidAnswer as exc:
            errors.append(exc)
            continue
        quotes = [quote for _, quote in pairs]
        evidence = " ".join(quotes)
        if _unsupported_connectors(display, evidence):
            errors.append(InvalidAnswer("叙述中的关系衔接缺少原文依据。"))
            continue
        parsed[index] = {
            "index": index, "text": display, "refs": refs, "pairs": pairs,
            "quotes": quotes,
        }
    if not parsed:
        raise errors[0] if errors else InvalidAnswer("本轮没有可核实的叙述。")

    retained, previous_kept = [], False
    for index in range(len(raw_segments)):
        segment = parsed.get(index)
        if segment is None:
            previous_kept = False
            continue
        if index > 0 and not previous_kept and _DEPENDENT_START.search(segment["text"]):
            errors.append(InvalidAnswer("前一片段未通过校验，依赖它的片段已省略。"))
            previous_kept = False
            continue
        retained.append(segment)
        previous_kept = True
    if not retained:
        raise errors[0] if errors else InvalidAnswer("本轮没有可核实的叙述。")

    used, parts = {}, []
    for segment in retained:
        parts.append(segment["text"] + " " + " ".join(f"[{n}]" for n in segment["refs"]))
        for number, sentence in segment["pairs"]:
            snippets = used.setdefault(number, [])
            if sentence not in snippets:
                snippets.append(sentence)
    facts = " ".join(parts)
    if errors:
        facts += "\n\n部分结论未通过原文校验，已省略。"
    return facts, used, bool(retained), errors


def _validate_items(raw, sources, *, mixed=False, missing=REFUSAL, single_paragraph=False):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise InvalidAnswer("回答格式无法核验。") from exc
    if not isinstance(obj, dict):
        raise InvalidAnswer("回答格式无法核验。")
    lookup = {s["number"]: s for s in sources}
    sentences = {key: (n, text) for n, src in lookup.items() if src.get("excerpt")
                 for key, text in evidence_sentences(src).items()}

    # 自然段默认优先使用 narrative；显式分点/列表且同时提供 items 时仍尊重旧 items 结构。
    has_narrative = obj.get("narrative") not in (None, "", [])
    if has_narrative and (single_paragraph or "items" not in obj):
        try:
            facts, used, has_facts, errors = _validate_narrative(
                obj["narrative"], lookup, sentences)
        except InvalidAnswer:
            if "items" not in obj:
                raise
        else:
            if not mixed:
                return obj, facts or missing, used, has_facts, False, errors
            return _mixed_answer(obj, facts, used, has_facts, errors, missing)

    items = obj.get("items")
    if not isinstance(items, list):
        raise InvalidAnswer("缺少结论列表。")
    used, lines, errors = {}, [], []
    for item in items:
        try:
            text, pairs = _check_fact(item, lookup, sentences)
        except InvalidAnswer as exc:
            errors.append(exc)
            continue
        for number, sentence in pairs:
            snippets = used.setdefault(number, [])
            if sentence not in snippets:
                snippets.append(sentence)
        if single_paragraph:
            text = " ".join(text.split())
        lines.append(text)
    if errors:
        if not lines:
            raise errors[0]
        lines.append("部分结论未通过原文校验，已省略。")
    facts = (" " if single_paragraph else "\n\n").join(lines)
    if not mixed:
        return obj, facts or missing, used, bool(lines), False, errors
    return _mixed_answer(obj, facts, used, bool(lines), errors, missing)


def validate(raw, sources, *, mixed=False, missing=REFUSAL, single_paragraph=False):
    _, answer, used, _, only_basis, _ = _validate_items(
        raw, sources, mixed=mixed, missing=missing, single_paragraph=single_paragraph)
    if only_basis:
        raise InvalidAnswer("本轮没有可核实的结论或分析。")
    return answer, _selected(used, sources)


_DIRECTIONS = {"TD", "TB", "LR", "RL", "BT"}


def _endpoint(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _clean_label(value):
    return re.sub(r"\s+", " ", value).strip()


_SECTION_MARKER = re.compile(r"(?m)^(\s*)【(论文依据|专业背景|模型分析与建议)】(\s*)$")


def neutralize_section_markers(value):
    """模型生成的正文/分析不能伪造程序使用的三个分栏标题。"""
    return _SECTION_MARKER.sub(lambda m: f"{m.group(1)}［{m.group(2)}］{m.group(3)}", value)


def _validate_diagram_nodes(raw_nodes, lookup, sentences):
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise InvalidAnswer("论文流程图缺少节点。")
    if len(raw_nodes) > 60:
        raise InvalidAnswer("论文流程图节点过多，已停止生成。")
    mapping, nodes, node_spans, used = {}, [], {}, {}
    for index, node in enumerate(raw_nodes, 1):
        if not isinstance(node, dict):
            raise InvalidAnswer("论文流程图节点格式不符。")
        raw_id = node.get("id", index)
        node_id = _endpoint(raw_id)
        if not node_id or len(node_id) > 80:
            raise InvalidAnswer("论文流程图节点编号无效。")
        if node_id in mapping:
            raise InvalidAnswer("论文流程图节点编号重复。")
        label = next((node.get(key) for key in ("label", "text", "name", "title") if key in node), None)
        if not isinstance(label, str) or not label.strip():
            raise InvalidAnswer("论文流程图节点缺少标签。")
        label = _clean_label(without_refs(label))
        if not label or len(label) > MAX_LABEL_CHARS:
            raise InvalidAnswer("论文流程图节点标签为空或过长。")
        spans = node.get("spans")
        if not isinstance(spans, list) or not spans:
            raise InvalidAnswer("论文流程图节点必须提供本轮非空 spans 引用。")
        if any(not isinstance(span, str) or span not in sentences for span in spans):
            raise InvalidAnswer("引用的句子不在本轮原文中。")
        fact = {"text": label, "spans": spans}
        checked, pairs = _check_fact(fact, lookup, sentences)
        generated = f"N{index}"
        mapping[node_id] = generated
        node_spans[generated] = set(spans)
        nodes.append((generated, _clean_label(checked)))
        _record(used, pairs)
    return mapping, nodes, node_spans, used


def _validate_diagram_edge(edge, mapping, node_spans, lookup, sentences):
    if not isinstance(edge, dict):
        raise InvalidAnswer("论文流程图连线格式不符。")
    source = _endpoint(edge.get("from", edge.get("source", edge.get("src"))))
    target = _endpoint(edge.get("to", edge.get("target", edge.get("dst"))))
    if source not in mapping or target not in mapping:
        raise InvalidAnswer("论文流程图连线指向不存在的节点。")
    label = next((edge.get(key) for key in ("label", "text", "relation") if key in edge), "")
    if label is None:
        label = ""
    if not isinstance(label, str):
        raise InvalidAnswer("论文流程图连线标签格式不符。")
    label = _clean_label(without_refs(label))
    if len(label) > MAX_LABEL_CHARS:
        raise InvalidAnswer("论文流程图连线标签过长。")
    spans = edge.get("spans")
    if not isinstance(spans, list) or not spans:
        raise InvalidAnswer("论文流程图连线必须提供本轮非空 spans 引用。")
    if any(not isinstance(span, str) or span not in sentences for span in spans):
        raise InvalidAnswer("引用的句子不在本轮原文中。")
    edge_spans = set(spans)
    if (not (edge_spans & node_spans[mapping[source]])
            or not (edge_spans & node_spans[mapping[target]])):
        raise InvalidAnswer("论文流程图连线 spans 必须同时覆盖两端节点的证据。")
    fact = {"text": label or "连接", "spans": spans}
    checked, pairs = _check_fact(fact, lookup, sentences)
    if label:
        edge_label = _clean_label(checked)
    else:
        # 无显式关系标签的边也展示自己的引用编号，便于在图中核对来源。
        edge_label = " ".join(f"[{n}]" for n in dict.fromkeys(number for number, _ in pairs))
    return mapping[source], mapping[target], edge_label, pairs


def _validate_diagram(diagram, lookup, sentences):
    """严格校验：任一节点或连线不合格即拒绝整张图。"""
    if not isinstance(diagram, dict):
        raise InvalidAnswer("论文流程图须使用带 spans 的节点和连线结构，不能直接使用未校验的 Mermaid 字符串。")
    raw_nodes = diagram.get("nodes")
    if raw_nodes is None:
        raw_nodes = diagram.get("steps")
    raw_edges = diagram.get("edges", diagram.get("links", []))
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise InvalidAnswer("论文流程图缺少节点。")
    if len(raw_nodes) > 60:
        raise InvalidAnswer("论文流程图节点过多，已停止生成。")
    if not isinstance(raw_edges, list) or len(raw_edges) > 120:
        raise InvalidAnswer("论文流程图连线格式不符或数量过多。")
    if len(raw_nodes) < 2 or not raw_edges:
        raise InvalidAnswer("论文流程图至少需要两个有证据的节点和一条有证据的连线。")
    direction = diagram.get("direction") or "TD"
    if not isinstance(direction, str) or direction.strip().upper() not in _DIRECTIONS:
        raise InvalidAnswer("论文流程图方向须为 TD、TB、LR、RL 或 BT。")
    direction = direction.strip().upper()
    mapping, nodes, node_spans, used = _validate_diagram_nodes(raw_nodes, lookup, sentences)
    edges = []
    for edge in raw_edges:
        source, target, edge_label, pairs = _validate_diagram_edge(
            edge, mapping, node_spans, lookup, sentences)
        edges.append((source, target, edge_label))
        _record(used, pairs)
    code = build_evidence_mermaid(direction, nodes, edges)
    _, reason = sanitize_source(code)
    if reason:
        raise InvalidAnswer(f"流程图源码未通过安全清洗：{reason}")
    return code, used


def recover_partial_diagram(raw, sources):
    """仅从原始候选中恢复有依据的连通子图；所有节点必须合法，只容忍少数坏边。

    这是完整校验和一次专门补答都失败后的受限降级，不修改严格校验函数。
    只使用候选已有的节点、边和 spans；不会自动新增任何连线或证据。
    """
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("diagram"), dict):
        return None
    diagram = obj["diagram"]
    raw_nodes = diagram.get("nodes")
    if raw_nodes is None:
        raw_nodes = diagram.get("steps")
    raw_edges = diagram.get("edges", diagram.get("links", []))
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        return None
    if len(raw_nodes) < 2 or len(raw_nodes) > 60 or len(raw_edges) > 120:
        return None
    direction = diagram.get("direction") or "TD"
    if not isinstance(direction, str) or direction.strip().upper() not in _DIRECTIONS:
        return None
    direction = direction.strip().upper()
    lookup = {s["number"]: s for s in sources}
    sentences = {key: (n, text) for n, src in lookup.items() if src.get("excerpt")
                 for key, text in evidence_sentences(src).items()}
    try:
        mapping, _, node_spans, _ = _validate_diagram_nodes(raw_nodes, lookup, sentences)
    except InvalidAnswer:
        return None

    valid, invalid_edges = [], 0
    for index, edge in enumerate(raw_edges):
        try:
            source, target, edge_label, pairs = _validate_diagram_edge(
                edge, mapping, node_spans, lookup, sentences)
        except InvalidAnswer:
            invalid_edges += 1
            continue
        valid.append((index, edge, source, target, edge_label, pairs))
    if invalid_edges == 0 or len(valid) < 2:
        return None
    # 只接受明显少数坏边；不能靠删掉大半张图来“通过”。
    if invalid_edges > max(1, len(valid) // 3):
        return None

    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    for item in valid:
        union(item[2], item[3])
    components = {}
    for item in valid:
        root = find(item[2])
        component = components.setdefault(root, {"edges": [], "nodes": set()})
        component["edges"].append(item)
        component["nodes"].update((item[2], item[3]))
    meaningful = [component for component in components.values()
                  if len(component["edges"]) >= 2 and len(component["nodes"]) >= 3]
    if not meaningful:
        return None
    best = max(meaningful, key=lambda component: (
        len(component["edges"]), len(component["nodes"]),
        -min(item[0] for item in component["edges"])))

    kept_nodes = {f"N{index}" for index, _ in enumerate(raw_nodes, 1)} & best["nodes"]
    kept_edges = {item[0] for item in best["edges"]}
    reduced_nodes = [
        dict(node, id=node.get("id", index))
        for index, node in enumerate(raw_nodes, 1)
        if f"N{index}" in kept_nodes
    ]
    reduced_edges = [edge for index, edge in enumerate(raw_edges) if index in kept_edges]
    reduced = {"direction": direction, "nodes": reduced_nodes, "edges": reduced_edges}
    try:
        code, used = _validate_diagram(reduced, lookup, sentences)
    except InvalidAnswer:
        return None
    info = {
        "invalid_edges": invalid_edges,
        "removed_edges": len(raw_edges) - len(reduced_edges),
        "removed_nodes": len(raw_nodes) - len(reduced_nodes),
        "kept_nodes": len(reduced_nodes),
        "kept_edges": len(reduced_edges),
    }
    return code, _selected(used, sources), info


def _merge_used(used, extra):
    for number, sentences in extra.items():
        current = used.setdefault(number, [])
        for sentence in sentences:
            if sentence not in current:
                current.append(sentence)


def _insert_in_basis(answer, block, mixed):
    if mixed and answer.startswith("【论文依据】"):
        boundary = answer.find("\n\n【", len("【论文依据】"))
        if boundary == -1:
            return answer.rstrip() + "\n\n" + block
        return answer[:boundary].rstrip() + "\n\n" + block + answer[boundary:]
    return answer.rstrip() + "\n\n" + block


def attach_diagram(answer, diagram_code, *, mixed=False, has_facts=True,
                   heading="研究流程图：", note=""):
    """把已经校验的 Mermaid 图附到既有回答中，保留文字与分节位置。"""
    block = heading + "\n"
    if note:
        block += note.strip() + "\n\n"
    block += "```mermaid\n" + diagram_code + "\n```"
    if not has_facts:
        intro = "已根据本轮原文生成流程图，节点和连线均标注了对应引用。"
        if mixed and answer.startswith("【论文依据】\n"):
            boundary = answer.find("\n\n【", len("【论文依据】"))
            tail = "" if boundary == -1 else answer[boundary:]
            answer = "【论文依据】\n" + intro + tail
        else:
            answer = intro
    return _insert_in_basis(answer, block, mixed)


def validate_diagram_only(raw, sources):
    """只校验构图重试的 diagram，不依赖重试回复里的文字是否完整。"""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise InvalidAnswer("回答格式无法核验。") from exc
    if not isinstance(obj, dict):
        raise InvalidAnswer("回答格式无法核验。")
    raw_diagram = obj.get("diagram")
    if raw_diagram is None or raw_diagram == "":
        return None, [], "模型未返回 diagram 字段。"
    lookup = {s["number"]: s for s in sources}
    sentences = {key: (n, text) for n, src in lookup.items() if src.get("excerpt")
                 for key, text in evidence_sentences(src).items()}
    code, used = _validate_diagram(raw_diagram, lookup, sentences)
    return code, _selected(used, sources), None


def diagram_note(raw):
    """取模型对缺少哪段证据的简短说明；只作为提示文字，不作为文献依据。"""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return ""
    if not isinstance(obj, dict) or not isinstance(obj.get("diagram_note"), str):
        return ""
    note = re.sub(r"```+", "", obj["diagram_note"])
    note = re.sub(r"\s+", " ", note).strip()
    return neutralize_section_markers(note)[:300].strip()


def merge_sources(first, extra, sources):
    """合并文字与流程图分别使用过的原句，按本轮 evidence 顺序输出来源。"""
    used = {}
    for group in (first, extra):
        for source in group:
            snippets = used.setdefault(source["number"], [])
            for sentence in source.get("excerpt", "").split("\n…\n"):
                if sentence and sentence not in snippets:
                    snippets.append(sentence)
    return _selected(used, sources)


def validate_with_diagram(raw, sources, *, mixed=False, missing=REFUSAL, single_paragraph=False):
    """在既有文字校验之外核验可选 diagram 字段，并把它放到【论文依据】中。"""
    obj, answer, used, has_facts, only_basis, _ = _validate_items(
        raw, sources, mixed=mixed, missing=missing, single_paragraph=single_paragraph)
    lookup = {s["number"]: s for s in sources}
    sentences = {key: (n, text) for n, src in lookup.items() if src.get("excerpt")
                 for key, text in evidence_sentences(src).items()}
    diagram_code, diagram_error = None, None
    raw_diagram = obj.get("diagram")
    if raw_diagram is not None and raw_diagram != "":
        try:
            diagram_code, diagram_used = _validate_diagram(raw_diagram, lookup, sentences)
        except InvalidAnswer as exc:
            diagram_error = str(exc) or "流程图格式不符。"
        else:
            _merge_used(used, diagram_used)
    if only_basis and not diagram_code:
        raise InvalidAnswer("本轮没有可核实的结论或分析。")
    if diagram_code:
        answer = attach_diagram(answer, diagram_code, mixed=mixed, has_facts=has_facts)
    return answer, _selected(used, sources), diagram_code, diagram_error
