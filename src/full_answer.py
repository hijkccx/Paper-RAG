"""校验模型一次性返回的完整答案、正文引用组及可选流程图。

本模块只读取并校验模型结果；无论成功或失败都不会改写 ``answer``。
"""
import json
import re

from src import citation
from src.citation import InvalidAnswer


_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*【(论文依据|专业背景|模型分析与建议)】[^\S\r\n]*\r?$"
)
_SECTION_NAMES = ("论文依据", "专业背景", "模型分析与建议")
_CITATION_RE = re.compile(
    r"\[\s*[1-9][0-9]*(?:\s*[,，、]\s*[1-9][0-9]*)*\s*\]"
)
_BRACKET_RE = re.compile(r"\[[^\[\]]*\]")
_BLANK_PARAGRAPH_RE = re.compile(r"(?:\r?\n)[^\S\r\n]*(?:\r?\n)+")
_INTEGER_RE = re.compile(r"[+-]?[0-9]+")
_GROUPED_INTEGER_RE = re.compile(r"(?<!\d)[0-9]{1,3}(?:,[0-9]{3})+(?!\d)")
_DATE_RE = re.compile(
    r"(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})(?!\d)"
)
_POST_GROUP_CHARS = frozenset(
    " \t\r\n\v\f。！？.!?；;\"'”’）)】》」』|*_~:-"
)
_ASCII_UNIT_RE = re.compile(
    r"(?:ms|s|min|h|Hz|kHz|MHz|GHz|mV|V|mA|A|mAh|Wh|kWh|W|kW|"
    r"nm|mm|cm|km|mg|g|kg|K|KB|MB|GB|TB|bits?|bytes?|samples?|points?|"
    r"cycles?|layers?|dims?)(?![A-Za-z0-9_])"
)


def _only_post_group_suffix(value):
    """引用之后只允许句末标点、收尾引号/括号与空白，不允许新陈述。"""
    return all(char in _POST_GROUP_CHARS for char in value)


def _wrapped_as_number_or_reference(text, start, end):
    """排除 [1]、（1）等引文/编号，以及紧跟其后的句点列表编号。"""
    pairs = {"[": "]", "（": "）", "(": ")", "【": "】"}
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    if before in pairs:
        close = text.find(pairs[before], end)
        if close >= 0 and not text[end:close].strip():
            return True
    # ``1. ``、``1、``、``1) ``均视为列表/章节编号，而不是待核数量。
    if re.match(r"(?:\.\s|\s*、|\s*[)）](?:\s|$))", text[end:]):
        return True
    return False


def _quantities(text):
    """提取独立整数/数量，同时避开型号、变量、编号、日期和其他既有规则。"""
    found = set()
    date_spans = [match.span() for match in _DATE_RE.finditer(text)]
    grouped_spans = [match.span() for match in _GROUPED_INTEGER_RE.finditer(text)]
    for match in _INTEGER_RE.finditer(text):
        start, end = match.span()
        token = match.group()
        before = text[start - 1] if start else ""
        after = text[end] if end < len(text) else ""
        if any(date_start <= start and end <= date_end for date_start, date_end in date_spans):
            continue
        if any(group_start <= start and end <= group_end for group_start, group_end in grouped_spans):
            continue

        # 小数、百分比、科学计数法由旧 _numbers 处理，矩阵维度由 _shapes 处理。
        if before == "." or after == ".":
            continue
        if re.match(r"\s*(?:%|percent(?![A-Za-z0-9])|per\s+cent(?![A-Za-z0-9]))",
                    text[end:], re.I):
            continue
        if re.match(r"\s*[×xX*]\s*[0-9]", text[end:]) or re.search(
                r"[0-9]\s*[×xX*]\s*$", text[:start]):
            continue

        # X1、S2、2D、X_1、X-1 等变量/型号不是数量；常见 ASCII 单位仍允许核验。
        if before and (before.isascii() and (before.isalpha() or before == "_")):
            continue
        if after and (after.isascii() and (after.isalpha() or after == "_")):
            if not _ASCII_UNIT_RE.match(text, end):
                continue
        if before == "_" or after == "_":
            continue
        if start >= 2 and text[start - 1] in "-–—" and text[start - 2].isalpha():
            continue
        if end + 1 < len(text) and text[end] in "-–—" and text[end + 1].isalpha():
            continue

        # 不把数值区间或常见日期片段拆成若干独立数量。
        if ((after in "-–—" and end + 1 < len(text) and text[end + 1].isdigit())
                or (before in "-–—" and start >= 2 and text[start - 2].isdigit())):
            continue
        if re.match(r"\s*年(?![0-9])", text[end:]) and len(token.lstrip("+-")) == 4:
            continue
        if _wrapped_as_number_or_reference(text, start, end):
            continue
        # 图1、表2、式3、第4节等编号；真正的“40个/8层/16维”等数量不受影响。
        if (before and before in "图表式第") or re.match(r"\s*[章节号](?![0-9])", text[end:]):
            continue
        found.add(str(int(token)))
    # 千分位写法等价于去掉逗号的整数（如 1,000 与 1000）。
    for match in _GROUPED_INTEGER_RE.finditer(text):
        found.add(str(int(match.group().replace(",", ""))))
    return found


def _mask_range(chars, start, end):
    """等长遮罩，保留换行，确保后续正则的偏移仍对应原答案。"""
    for index in range(start, end):
        if chars[index] not in "\r\n":
            chars[index] = " "


def _mask_code(value):
    """遮罩围栏代码块和反引号 inline code，不改变任何字符位置。"""
    chars = list(value)

    # 围栏必须位于行首（允许至多三个前导空格）。未闭合围栏遮罩到文末。
    position = 0
    fence = None
    fence_start = None
    while position < len(value):
        line_end = value.find("\n", position)
        if line_end < 0:
            line_end = len(value)
            next_line = line_end
        else:
            next_line = line_end + 1
        line = value[position:next_line]
        if fence is None:
            opening = re.match(r"^[ ]{0,3}(`{3,}|~{3,})", line)
            if opening:
                fence = (opening[1][0], len(opening[1]))
                fence_start = position
        else:
            delimiter, length = fence
            closing = re.match(
                rf"^[ ]{{0,3}}{re.escape(delimiter)}{{{length},}}[ \t]*(?:\r?\n|$)",
                line,
            )
            if closing:
                _mask_range(chars, fence_start, next_line)
                fence = None
                fence_start = None
        position = next_line
    if fence is not None:
        _mask_range(chars, fence_start, len(value))

    # CommonMark 风格：inline code 的结束反引号串长度须与开始串相同。
    index = 0
    while index < len(value):
        if value[index] != "`" or chars[index] != "`":
            index += 1
            continue
        run_end = index + 1
        while run_end < len(value) and value[run_end] == "`":
            run_end += 1
        length = run_end - index
        delimiter = "`" * length
        search = run_end
        closing = None
        while True:
            candidate = value.find(delimiter, search)
            if candidate < 0:
                break
            after = candidate + length
            # 更长反引号串不能充当此代码段的结束符。
            if ((candidate == 0 or value[candidate - 1] != "`")
                    and (after == len(value) or value[after] != "`")
                    and chars[candidate] == "`"):
                closing = candidate
                break
            search = candidate + 1
        if closing is None:
            index = run_end
            continue
        _mask_range(chars, index, closing + length)
        index = closing + length
    return "".join(chars)


def _citation_groups(masked):
    """按正文顺序返回合法引用组；数字方括号格式错误时明确拒绝。"""
    for match in _BRACKET_RE.finditer(masked):
        token = match.group()
        if any(char.isdigit() for char in token) and not _CITATION_RE.fullmatch(token):
            raise InvalidAnswer(
                "answer 中含数字的引用标记格式错误；仅支持 [1]、[1,2]、"
                "[1，2]、[1、2] 等正整数列表，不支持区间或尾随分隔符。"
            )
    groups = []
    for match in _CITATION_RE.finditer(masked):
        refs = [int(number) for number in re.findall(r"[1-9][0-9]*", match.group())]
        groups.append({"start": match.start(), "end": match.end(), "refs": refs})
    return groups


def _sections(masked):
    return [
        {"label": match.group(1), "start": match.start(), "end": match.end()}
        for match in _SECTION_RE.finditer(masked)
    ]


def _mixed_layout(answer, masked, allow_plain):
    """返回各分栏的原文边界；无证据时允许完全不分栏的独立分析。"""
    markers = _sections(masked)
    if not markers and allow_plain:
        return None
    if not markers or markers[0]["label"] != "论文依据" or answer[:markers[0]["start"]].strip():
        raise InvalidAnswer(
            "mixed 答案的首个非空白行必须是独立行【论文依据】，标记之外不得有未标记文字。"
        )
    labels = [marker["label"] for marker in markers]
    if any(labels.count(label) != 1 for label in ("论文依据", "模型分析与建议")):
        raise InvalidAnswer("mixed 答案必须且只能包含一次【论文依据】和【模型分析与建议】分栏。")
    if labels.count("专业背景") > 1:
        raise InvalidAnswer("mixed 答案中的【专业背景】分栏重复。")

    regions = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1]["start"] if index + 1 < len(markers) else len(answer)
        regions[marker["label"]] = (marker["end"], end)
    if not answer[slice(*regions["论文依据"])].strip():
        raise InvalidAnswer("【论文依据】区域必须包含非空内容。")
    if not answer[slice(*regions["模型分析与建议"])].strip():
        raise InvalidAnswer("【模型分析与建议】区域必须包含非空内容。")
    return regions


def _check_segment_facts(segment, pairs, lookup, group_index):
    """只使用当前引用组的 spans 原句核验当前组前的原文片段。"""
    evidence = " ".join(quote for _, quote in pairs)
    absolute = citation._cycle_counts(
        segment, citation._ABSOLUTE_ZH, citation._ABSOLUTE_EN
    )
    relative_evidence = citation._cycle_counts(
        evidence, citation._RELATIVE_ZH, citation._RELATIVE_EN
    )
    absolute_evidence = citation._cycle_counts(
        evidence, citation._ABSOLUTE_ZH, citation._ABSOLUTE_EN
    )
    if (absolute & relative_evidence) - absolute_evidence:
        raise InvalidAnswer(
            f"第 {group_index} 个引用组的引文只支持相对循环提前量或滞后量，"
            "不能写成绝对循环编号。"
        )

    missing_shapes = citation._shapes(segment) - citation._shapes(evidence)
    if missing_shapes:
        detail = "、".join(sorted(f"{a}×{b}" for a, b in missing_shapes))
        raise InvalidAnswer(
            f"第 {group_index} 个引用组前的矩阵维度与所引原文不匹配（{detail}），"
            "请核对维度或更换证据。"
        )
    missing_quantities = _quantities(segment) - _quantities(evidence)
    if missing_quantities:
        detail = "、".join(sorted(missing_quantities, key=str))
        raise InvalidAnswer(
            f"第 {group_index} 个引用组前的独立整数或数量缺少所引原文依据（{detail}），"
            "请核对数量或更换对应该段的证据。"
        )
    missing = citation._numbers(segment) - citation._numbers(evidence)
    if missing and all(value.endswith("%") for value in missing):
        missing -= citation._table_percentages(segment, pairs, lookup)
    if missing:
        kind = "百分比" if all(value.endswith("%") for value in missing) else "数值或百分比"
        detail = "、".join(sorted(missing))
        raise InvalidAnswer(
            f"第 {group_index} 个引用组前的{kind}缺少所引原文依据（{detail}），"
            "请核对数值、百分比或更换对应该段的证据。"
        )


def _check_citation(group, item, lookup, sentences, group_index):
    refs = group["refs"]
    if any(number not in lookup for number in refs):
        raise InvalidAnswer(f"第 {group_index} 个正文引用组含有本轮 sources 中不存在的引用编号。")
    if not isinstance(item, dict):
        raise InvalidAnswer(f"第 {group_index} 个 citation 项必须是对象。")

    if "refs" in item:
        item_refs = item["refs"]
        if (not isinstance(item_refs, list)
                or any(type(number) is not int or number <= 0 for number in item_refs)):
            raise InvalidAnswer(f"第 {group_index} 个 citation 的可选 refs 必须是正整数 list。")
        if any(number not in lookup for number in item_refs):
            raise InvalidAnswer(f"第 {group_index} 个 citation 的 refs 含本轮 sources 中不存在的编号。")
        if set(item_refs) != set(refs):
            raise InvalidAnswer(
                f"第 {group_index} 个 citation 的 refs 与正文引用组编号集合不一致。"
            )

    spans = item.get("spans")
    if not isinstance(spans, list) or not spans:
        raise InvalidAnswer(f"第 {group_index} 个 citation 的 spans 必须是非空 list。")
    if any(not isinstance(span, str) or span not in sentences for span in spans):
        raise InvalidAnswer(
            f"第 {group_index} 个 citation 的 spans 含本轮 evidence 中不存在的 S{{number}}-{{i}} 原句编号。"
        )
    pairs = [sentences[span] for span in spans]
    if any(number not in refs for number, _ in pairs):
        raise InvalidAnswer(
            f"第 {group_index} 个 citation 的 span 所属来源不在正文 group refs 中，"
            "可能存在假引用或张冠李戴。"
        )
    covered = {number for number, _ in pairs}
    if set(refs) - covered:
        raise InvalidAnswer(
            f"第 {group_index} 个正文引用组中的每个编号都必须至少有一条对应来源的 span，"
            "不能用其他来源代替。"
        )
    return {"refs": list(refs), "spans": list(spans)}, pairs


def _validate_basis(answer, start, end, groups, items, lookup, sentences,
                    used, *, by_paragraph):
    """校验一片论文依据，返回与正文组顺序完全一致的映射。"""
    if len(items) != len(groups):
        raise InvalidAnswer(
            f"引用组数量不一致，可能漏标或多标：正文有 {len(groups)} 组，"
            f"citations 有 {len(items)} 项。"
        )
    if not groups:
        raise InvalidAnswer("有证据时【论文依据】/answer 至少需要一个引用组，可能漏标引用。")

    # 先建立每组自己的证据映射，绝不合并其他组的 spans。
    checked = []
    for index, (group, item) in enumerate(zip(groups, items), 1):
        output, pairs = _check_citation(group, item, lookup, sentences, index)
        checked.append((group, output, pairs, index))

    if by_paragraph:
        ranges = []
        cursor = start
        # 在完整原文上查找空行，避免 str.split 丢失偏移或重写换行。
        # 调用方通过 answer 传入；此处使用切片 match 后加回全局偏移。
        body = answer[start:end]
        for separator in _BLANK_PARAGRAPH_RE.finditer(body):
            ranges.append((cursor, start + separator.start()))
            cursor = start + separator.end()
        ranges.append((cursor, end))
    else:
        ranges = [(start, end)]

    group_cursor = 0
    for range_start, range_end in ranges:
        paragraph_groups = []
        while (group_cursor < len(checked)
               and range_start <= checked[group_cursor][0]["start"] < range_end):
            paragraph_groups.append(checked[group_cursor])
            group_cursor += 1
        if by_paragraph and answer[range_start:range_end].strip() and not paragraph_groups:
            raise InvalidAnswer("论文依据的每个非空正文段落都必须由自己的引用组覆盖，可能漏标引用。")
        if not paragraph_groups:
            continue

        segment_start = range_start
        for group, _, pairs, group_index in paragraph_groups:
            segment = answer[segment_start:group["start"]]
            if _only_post_group_suffix(segment):
                raise InvalidAnswer(
                    "引用组前的正文 segment 不能为空，不能把多个引用组无文字堆在一起。"
                )
            _check_segment_facts(segment, pairs, lookup, group_index)
            segment_start = group["end"]
        if not _only_post_group_suffix(answer[segment_start:range_end]):
            raise InvalidAnswer("引用组之后只允许句末标点和空白；其他文字未被引用覆盖，可能漏标引用。")

    if group_cursor != len(checked):
        raise InvalidAnswer("引用组与论文依据段落的边界不一致，请重新标注引用。")
    output = []
    for _, mapped, pairs, _ in checked:
        output.append(mapped)
        citation._record(used, pairs)
    return output


def _groups_inside(groups, start, end):
    return [group for group in groups if start <= group["start"] < end]


def _validate_no_evidence(answer, groups, items, regions):
    if items:
        raise InvalidAnswer("sources 为空时 citations 必须为空 list，不能提供来源映射。")
    if groups:
        raise InvalidAnswer("sources 为空时 answer 不得出现任何正文引用标记。")
    if regions is not None:
        # _mixed_layout 已保证分栏边界和必要内容；无证据时允许各区域为独立分析文字。
        return []
    return []


def validate_full_answer(raw, sources, *, mixed=False) -> dict:
    """严格校验完整 answer 与 citations，并原样返回答案及独立流程图附件。

    :raises InvalidAnswer: 文字、引用或 schema 校验失败；流程图失败仅记入
        ``diagram_error``，不会导致合法文字答案被抛错或删改。
    """
    if not isinstance(raw, str):
        raise InvalidAnswer("回答格式无法核验：raw 必须是 JSON 字符串。")
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise InvalidAnswer("回答格式无法核验：raw 不是有效 JSON。") from exc
    if not isinstance(obj, dict):
        raise InvalidAnswer("回答格式无法核验：JSON 顶层必须是对象。")
    if "answer" not in obj:
        raise InvalidAnswer("缺少非空 answer；旧 items/narrative 不能代替完整 answer。")
    answer = obj["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidAnswer("answer 必须是非空字符串，且不能使用旧 items/narrative 代替。")
    items = obj.get("citations")
    if not isinstance(items, list):
        raise InvalidAnswer("citations 必须是 list，并与正文引用组一一对应。")

    lookup = {source["number"]: source for source in sources}
    sentences = {
        key: (number, text)
        for number, source in lookup.items()
        if source.get("excerpt")
        for key, text in citation.evidence_sentences(source).items()
    }
    masked = _mask_code(answer)
    groups = _citation_groups(masked)

    if not mixed and any(name in masked for name in (f"【{name}】" for name in _SECTION_NAMES)):
        raise InvalidAnswer("非 mixed 答案不得出现【论文依据】、【专业背景】或【模型分析与建议】分栏标记。")

    regions = _mixed_layout(answer, masked, allow_plain=not sources) if mixed else None
    used = {}
    if not sources:
        checked = _validate_no_evidence(answer, groups, items, regions)
    else:
        if mixed:
            # regions 为 None 只会出现在无证据的 plain mixed 分支。
            basis_start, basis_end = regions["论文依据"]
            for label in ("专业背景", "模型分析与建议"):
                if label in regions and _groups_inside(groups, *regions[label]):
                    raise InvalidAnswer(f"【{label}】区域不允许出现引用标记，引用只能用于【论文依据】。")
            basis_groups = _groups_inside(groups, basis_start, basis_end)
            if len(basis_groups) != len(groups):
                raise InvalidAnswer("引用标记只能出现在【论文依据】区域，分栏之外不得引用。")
            checked = _validate_basis(
                answer, basis_start, basis_end, basis_groups, items,
                lookup, sentences, used, by_paragraph=True,
            )
        else:
            checked = _validate_basis(
                answer, 0, len(answer), groups, items,
                lookup, sentences, used, by_paragraph=True,
            )

    diagram_code, diagram_error = None, None
    raw_diagram = obj.get("diagram")
    if raw_diagram is not None and raw_diagram != "":
        try:
            diagram_code, diagram_used = citation._validate_diagram(
                raw_diagram, lookup, sentences
            )
        except InvalidAnswer as exc:
            diagram_error = str(exc) or "流程图格式不符。"
        else:
            citation._merge_used(used, diagram_used)

    return {
        "answer": answer,
        "citations": checked,
        "sources": citation._selected(used, sources),
        "diagram": diagram_code,
        "diagram_error": diagram_error,
    }


__all__ = ["validate_full_answer"]
