"""显式允许发送短论文全文时，按页重建完整、有序的证据，并严格执行字符预算。

只读取本地索引里已经入库的文本块：不打开 PDF、不联网、不修改论文库或索引。
同一页的文本块按入库顺序拼接并去掉相邻块的重叠，得到每页完整文本；总字符不超过
预算时整篇发送，否则按论文公平、按页分散地选择能完整放下的页面——绝不截断单页，
也不把部分页面冒充全文。页面级证据的 chunk_id 形如 ``fulltext:<paper_id>:<page>``，
便于界面与普通检索片段区分。
"""
from contextlib import nullcontext

DEFAULT_FULLTEXT_BUDGET = 24000
# 切块器的重叠按词元计（默认 50 词元），折算成字符远小于下面的上限；上限只用于限制搜索范围。
MAX_OVERLAP_CHARS = 4000
# 短于该值的“重叠”更可能是巧合（例如硬切分点两侧恰好出现重复字符），不合并以免误删原文。
MIN_OVERLAP_CHARS = 10
_READ_BATCH = 256  # 与 vector_store.scan 相同的分页读取大小
_ID_BATCH = 64     # where $in 每批处理的论文数
_OPENERS = "(\"'“‘[【（"
_CLOSERS = ")]}\"'”’】）"


def _is_cjk(ch):
    code = ord(ch)
    return (0x3000 <= code <= 0x303F or 0x3400 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF)


def _gap(previous, text):
    """没有重叠时两块的衔接方式：中文直接相连；英文在词句边界补回切块时去掉的空白。"""
    head, tail = previous[-1], text[0]
    if _is_cjk(head) or _is_cjk(tail):
        return ""
    if (head.isascii() and tail.isascii()
            and (head.isalnum() or head in _CLOSERS or head in ".,;:!?")
            and (tail.isalnum() or tail in _OPENERS)):
        return " "
    return ""


def merge_overlap(previous, text, *, max_overlap=MAX_OVERLAP_CHARS, min_overlap=MIN_OVERLAP_CHARS):
    """拼接同一页相邻的两个文本块，去掉上一块结尾与下一块开头重复的重叠部分。

    取最长的“上一块后缀 == 下一块前缀”作为重叠；找不到可靠重叠时直接衔接。
    任何情况下都不截断文本。
    """
    if not previous:
        return text
    if not text:
        return previous
    limit = min(len(previous), len(text), max(int(max_overlap), 0))
    position = previous.find(text[0], max(0, len(previous) - limit))
    last = len(previous) - max(int(min_overlap), 1)
    while position != -1 and position <= last:
        if text.startswith(previous[position:]):
            return previous + text[len(previous) - position:]
        position = previous.find(text[0], position + 1)
    return previous + _gap(previous, text) + text


def spread_order(count):
    """按页分散的选取顺序：首页、末页、中点、四分点……直到覆盖全部页面。"""
    if count <= 0:
        return []
    order, seen = [0], {0}
    if count > 1:
        order.append(count - 1)
        seen.add(count - 1)
    denominator = 2
    while len(order) < count and denominator <= 4 * count:
        for numerator in range(1, denominator, 2):
            index = numerator * count // denominator
            if index not in seen:
                seen.add(index)
                order.append(index)
                if len(order) == count:
                    break
        denominator *= 2
    order.extend(index for index in range(count) if index not in seen)
    return order


def _budget(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError("全文预算必须是整数。") from None
    if value < 0:
        raise ValueError("全文预算不能为负数。")
    return value


def _get(col, where, offset):
    try:
        return col.get(where=where, offset=offset, limit=_READ_BATCH,
                       include=["documents", "metadatas"]) or {}
    except TypeError:
        # 兼容不接受分页参数的假索引：不分页，一次取回。
        return col.get(where=where, include=["documents", "metadatas"]) or {}


def _fetch_chunks(col, ids):
    """按 paper_id 分批读取文本块；以 chunk id 去重，避免重复分页造成重复文本。"""
    records = {}
    for start in range(0, len(ids), _ID_BATCH):
        where = {"paper_id": {"$in": list(ids[start:start + _ID_BATCH])}}
        offset = 0
        while True:
            batch = _get(col, where, offset)
            found = list(batch.get("ids") or [])
            if not found:
                break
            documents = batch.get("documents") or []
            metadatas = batch.get("metadatas") or []
            added = 0
            for index, cid in enumerate(found):
                if cid in records:
                    continue
                meta = metadatas[index] if index < len(metadatas) and isinstance(metadatas[index], dict) else {}
                text = documents[index] if index < len(documents) and documents[index] else ""
                records[cid] = (dict(meta), str(text))
                added += 1
            offset += len(found)
            # 记录数不足一页说明已读完；没有新记录说明索引忽略了分页参数。
            if added == 0 or len(found) < _READ_BATCH:
                break
    return records


def _page_number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0 if value is None else value


def _page_key(page):
    return (0, page, "") if isinstance(page, int) else (1, 0, str(page))


def _chunk_position(cid, meta, fallback):
    for key in ("chunk_index", "index", "seq"):
        value = meta.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    suffix = str(cid).rsplit(":", 1)[-1]
    return int(suffix) if suffix.isdigit() else fallback


def _rebuild_pages(rows):
    """把同一篇论文的文本块按页码、块顺序重建成完整页面；返回 ([页面], 文件名)。"""
    pages, filename = {}, None
    for position, (cid, meta, text) in enumerate(rows):
        if not text.strip():
            continue
        if filename is None:
            filename = meta.get("filename")
        page = _page_number(meta.get("page"))
        pages.setdefault(_page_key(page), []).append(
            (_chunk_position(cid, meta, position), position, page, cid, text))
    rebuilt = []
    for key in sorted(pages):
        excerpt, page, first = "", None, None
        for _, _, number, cid, text in sorted(pages[key]):
            excerpt = merge_overlap(excerpt, text)
            if first is None:
                page, first = number, cid
        rebuilt.append({"page": page, "first_chunk_id": first, "excerpt": excerpt, "chars": len(excerpt)})
    return rebuilt, filename


def _select_pages(papers, budget):
    """超预算时按论文公平、按页分散地选择能完整放下的页面。

    papers: [(paper_id, pages)]，pages 已按页码排序。返回 (选中的 {(paper_id, 页下标)}, 已用字符)。
    """
    sizes = {pid: [page["chars"] for page in pages] for pid, pages in papers}
    # 余量只会减少，单个就超过预算的页面永远放不下，直接视为遗漏。
    queues = {pid: [i for i in spread_order(len(pages)) if sizes[pid][i] <= budget]
              for pid, pages in papers}
    chosen, used = set(), 0

    def take(pid, index):
        nonlocal used
        chosen.add((pid, index))
        used += sizes[pid][index]
        queues[pid].remove(index)

    # 第一轮：每篇先取最小的一页；最小页越小的论文越先处理，尽量让每篇都有代表。
    for pid in sorted((pid for pid, _ in papers if queues[pid]),
                      key=lambda pid: min(sizes[pid][i] for i in queues[pid])):
        index = min(queues[pid], key=lambda i: sizes[pid][i])
        if sizes[pid][index] <= budget - used:
            take(pid, index)
    # 之后每篇轮流再取；每轮的起始论文轮换，避免排在前面的论文总先用掉余量。
    order = [pid for pid, _ in papers]
    round_index = 0
    while True:
        added = False
        for shift in range(len(order)):
            pid = order[(shift + round_index) % len(order)]
            queue = queues[pid]
            while queue:
                index = queue[0]
                if sizes[pid][index] <= budget - used:
                    take(pid, index)
                    added = True
                    break
                queue.pop(0)  # 现在放不下的页以后也放不下。
        round_index += 1
        if not added:
            break
    return chosen, used


def _summary(pid, filename, pages, included, omitted, used, status):
    return {"paper_id": pid, "filename": filename, "pages": len(pages),
            "included_pages": included, "omitted_pages": omitted,
            "chars": sum(page["chars"] for page in pages), "used_chars": used,
            "status": status}


def build_fulltext_bundle(library, ids, *, budget=DEFAULT_FULLTEXT_BUDGET):
    """读取所选论文的全部页面文本，在字符预算内生成按页编号的证据。

    返回字典：
    - sources: 按选中论文顺序、页码顺序排列的页面级证据，每项含 number（从 1 连续）、
      paper_id、filename、page、chunk_id（``fulltext:<paper_id>:<page>``）、excerpt（整页
      完整重建文本，不截断）、score（1.0）、chars 以及 first_chunk_id（该页首个真实块 id）。
    - complete: 是否所有选中论文的所有页面都在预算内完整发送。
    - used_chars: 实际发送的 excerpt 字符总数，严格 <= budget。
    - available_chars: 选中论文全部重建文本的字符数。
    - omitted_pages: 未纳入的页面数。
    - papers: 每篇论文的摘要（paper_id、filename、included_pages、omitted_pages、status 等）。
    - budget、reason（未完整发送的原因）、warnings（不含内部细节的提示）。
    """
    budget = _budget(budget)
    selected = list(dict.fromkeys(str(pid) for pid in (ids or []) if pid))
    bundle = {"sources": [], "complete": False, "used_chars": 0, "available_chars": 0,
              "omitted_pages": 0, "papers": [], "budget": budget, "reason": None, "warnings": []}
    if not selected:
        bundle["reason"] = "empty_selection"
        return bundle
    try:
        lock = getattr(library, "lock", None)
        with lock if lock is not None else nullcontext():
            store = library.store
            col = getattr(store, "col", None)
            records = _fetch_chunks(store if col is None else col, selected)
    except Exception as exc:
        # 不向上抛出内部异常信息；调用方据此改用检索片段。
        bundle["reason"] = "read_failed"
        bundle["warnings"].append(f"索引读取失败（{type(exc).__name__}），未发送全文。")
        bundle["papers"] = [_summary(pid, None, [], 0, 0, 0, "read_failed") for pid in selected]
        return bundle
    groups = {pid: [] for pid in selected}
    for cid, (meta, text) in records.items():
        pid = str(meta.get("paper_id") or str(cid).rsplit(":", 1)[0])
        groups.setdefault(pid, []).append((cid, meta, text))
    papers = []
    for pid in selected:
        pages, filename = _rebuild_pages(groups.get(pid, []))
        papers.append((pid, filename or pid, pages))
    available = sum(page["chars"] for _, _, pages in papers for page in pages)
    bundle["available_chars"] = available
    complete = available <= budget
    chosen = None
    if not complete:
        chosen, _ = _select_pages([(pid, pages) for pid, _, pages in papers], budget)
    number, omitted_total, missing = 0, 0, False
    for pid, filename, pages in papers:
        included = omitted = used = 0
        for index, page in enumerate(pages):
            if chosen is not None and (pid, index) not in chosen:
                omitted += 1
                continue
            number += 1
            included += 1
            used += page["chars"]
            bundle["sources"].append({
                "number": number, "paper_id": pid, "filename": filename, "page": page["page"],
                "chunk_id": f"fulltext:{pid}:{page['page']}", "first_chunk_id": page["first_chunk_id"],
                "excerpt": page["excerpt"], "score": 1.0, "chars": page["chars"]})
        if not pages:
            missing, status = True, "no_chunks"
            bundle["warnings"].append(f"论文 {pid[:8]} 没有可用的文本块，未纳入全文。")
        elif omitted:
            status = "partial"
        else:
            status = "complete"
        omitted_total += omitted
        bundle["papers"].append(_summary(pid, filename, pages, included, omitted, used, status))
    bundle["omitted_pages"] = omitted_total
    bundle["used_chars"] = sum(len(source["excerpt"]) for source in bundle["sources"])
    if missing:
        complete, bundle["reason"] = False, "no_chunks"
    elif omitted_total:
        complete, bundle["reason"] = False, "over_budget"
    bundle["complete"] = bool(complete and bundle["sources"])
    return bundle
