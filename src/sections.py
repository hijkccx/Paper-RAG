"""从已经入库的中英文片段识别论文结构，不依赖固定题名、页码或学科。"""
import re
from collections import defaultdict


CONTRIBUTION = re.compile(
    r"创新点|创新之处|创新性|创新在|(?:哪些|什么|有何|做了|主要|的)创新|"
    r"(?:主要|核心|的|哪些|什么|有何)贡献|贡献(?:是|有|在|呢)|亮点|新意|新颖性|"
    r"\b(?:contributions?|innovations?|novelty|what(?:'s| is) (?:new|novel))\b", re.I)
OVERVIEW = re.compile(
    r"(?:主要|核心|总体|整体)(?:内容|研究|工作|结论|发现|思路|流程|框架)|"
    r"研究(?:内容|思路|问题|目的|目标)|(?:解决|回答)(?:了|的)?(?:什么|哪些|哪类)问题|"
    r"(?:论文|文章|文献|全文).{0,8}(?:讲了什么|做了什么|说了什么|总结|概述|摘要|结论)|"
    r"(?:总结|概括|概述|介绍|梳理).{0,12}(?:论文|文章|文献|全文)|"
    r"\b(?:summari[sz]e|overview|summary|(?:main|key|central) (?:findings|idea|aim|conclusions?)|"
    r"research (?:question|objective)s?|what problem (?:does|did))\b", re.I)
REFERENCES = re.compile(r"参考文献|参考资料|引文列表|\b(?:bibliography|references)\b", re.I)

_BIB = re.compile(r"(?:^|\n)\s*(?:参考文献|references|bibliography)\s*[:：]?(?:\s|$)", re.I)
_ABSTRACT = re.compile(r"(?:^|\n)\s*(?:摘\s*要|abstract)\s*[:：—\-]?", re.I)
_CONCLUSION = re.compile(r"(?:^|\n)\s*(?:[\d.IVX]+[.、]?\s*)?(?:结\s*论|总\s*结|conclusions?\b)", re.I)
_PROPOSAL = re.compile(r"(?:本文|本研究|本工作|我们)(?:中)?(?:提出|开发|设计|构建|实现|引入)|"
                       r"\b(?:we|this (?:paper|study|work)) (?:propos|introduc|present|develop)", re.I)
_LEAD = re.compile(
    r"(?:主要|核心|本文的?|本研究的?)?(?:贡献|创新点|创新之处)(?:主要)?(?:如下|包括|为|在于|有以下)|"
    r"\b(?:our (?:main |key )?contributions?|(?:main |key |following )contributions? (?:are|of)|"
    r"we make (?:the following|\w+) contributions)\b", re.I)
_ITEM = re.compile(r"(?:^|\n)\s*(?:[(（]\d{1,2}[)）]|\d{1,2}[、)]|[•●])\s*")


def overview_kind(question):
    if CONTRIBUTION.search(question):
        return "contribution"
    return "overview" if OVERVIEW.search(question) else ""


def overview_translation(question, kind):
    if re.search(r"[\u3400-\u9fff]", question):
        return ("What are the main contributions of this paper?" if kind == "contribution"
                else "Summary of this research, methods, results and conclusions")
    return "论文的主要贡献和创新点" if kind == "contribution" else "总结这篇论文的研究问题、方法和主要结论"


def _position(row):
    suffix = row["chunk_id"].rsplit(":", 1)[-1]
    return row["page"], int(suffix) if suffix.isdigit() else 0


def body_candidates(rows, question, kind):
    """先去掉跨页重复的短页眉等噪声，再识别跨片段、跨页的贡献列表。"""
    by_paper = defaultdict(list)
    for row in rows:
        by_paper[row["paper_id"]].append(row)
    with_refs = bool(REFERENCES.search(question))
    for paper in by_paper.values():
        pages = defaultdict(set)
        for row in paper:
            pages[row["excerpt"].strip()].add(row["page"])
        in_bib = False
        previous_list_page = None
        seen = set()
        for row in sorted(paper, key=_position):
            text = row["excerpt"].strip()
            if not text or text in seen:
                continue
            seen.add(text)
            if len(text) <= 65 and (len(pages[text]) >= 2 or re.search(
                    r"\bvol\.\s*\d+.*\bno\.\s*\d+|^(?:page\s*)?\d{1,4}$", text, re.I)):
                continue
            if not with_refs:
                if re.match(r"^(附录|appendix|supplementary material)", text, re.I):
                    in_bib = False
                bib = _BIB.search(text)
                if bib:
                    in_bib = True
                    text = text[:bib.start()].strip()
                    if not text:
                        continue
                    row = dict(row, excerpt=text)
                elif in_bib or len(re.findall(r"\[(?:J|C|M|D)\]", text, re.I)) >= 2:
                    continue
            if not kind:
                yield row, 0
                continue
            lead = _LEAD.search(text)
            conclusion = _CONCLUSION.search(text)
            continuation = (previous_list_page is not None and row["page"] <= previous_list_page + 1
                            and _ITEM.search(text))
            previous_list_page = row["page"] if lead or continuation else None
            if conclusion:
                start = conclusion.start()
                if start and len(text) - start > 80 and (not lead or lead.start() > start):
                    # 不把结论前一大段实验表格误当作贡献。
                    row = dict(row, excerpt=text[start:].strip())
            if lead or continuation:
                row = dict(row, contribution_list=True)
            if lead:
                priority = 6
            elif continuation:
                priority = 5
            elif _ABSTRACT.search(text):
                priority = 6 if kind == "overview" else 4
            elif conclusion:
                priority = 4
            elif _PROPOSAL.search(text):
                priority = 3
            else:
                priority = 0
            yield row, priority


def grouping_table(rows, question):
    """分组问题中，按所问组数核对同页表格的行数，并保留表注及跨块续行。"""
    sizes = {int(n) for n in re.findall(
        r"(?<!\d)(\d{1,4})\s*(?:个|种|类|组|档|groups?|classes?|experts?|conditions?)", question, re.I)}
    if not sizes:
        return []
    rows = sorted(rows, key=_position)
    for i, row in enumerate(rows):
        header = re.search(r"(?:表|Table)\s*(\d+)\s+(\d+)\s*(?:种|组|类|个|档|\w+)", row["excerpt"], re.I)
        if not header or int(header[2]) not in sizes:
            continue
        table, labels = [], set()
        for piece in rows[i:]:
            if piece["page"] != row["page"]:
                break
            # 数字表格续块常在边界重复同一行。行标去重只用于确认组数，引用保留原文。
            keys = re.findall(r"(?m)^([+−-]?\d+(?:\.\d+)?%?)\s+(?=[+−-]?\d)", piece["excerpt"])
            if not keys:
                break
            labels.update(keys)
            table.append(piece)
            if len(labels) >= int(header[2]):
                break
        if len(labels) != int(header[2]):
            continue
        if i and rows[i-1]["page"] == row["page"] and re.search(
                rf"(?:表|Table)\s*{header[1]}(?!\d)", rows[i-1]["excerpt"], re.I):
            table.insert(0, rows[i-1])
        return table
    return []


def listed_contributions(hits):
    """只摘录作者明确引出的分项列表。每项取原文第一句，保留来源编号。"""
    if len({h["paper_id"] for h in hits}) != 1:
        return []
    points = []
    started = False
    for hit in sorted(hits, key=_position):
        text = hit["excerpt"]
        lead = _LEAD.search(text)
        if lead:
            started = True
            text = text[lead.end():]
        elif not started or not hit.get("contribution_list"):
            started = False
            continue
        items = _ITEM.split(text)[1:]
        if not items and not lead:
            break
        for item in items:
            first = re.match(r".+?(?:[。！？]|[.!?](?=\s|$))", item, re.S)
            if first and len(first[0]) <= 320:
                points.append((hit, first[0].strip()))
    return points
