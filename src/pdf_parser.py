"""按 PDF 物理页提取文字。页面编号从 1 开始，空白页也保留编号。"""
import re
import pymupdf


def _rows(lines):
    """合并同一栏、同一基线的公式片段和表格单元格。"""
    rows = []
    for x0, y0, x1, y1, text in sorted(lines, key=lambda line: line[3]):
        if not rows or abs(y1 - rows[-1][0]) > 0.35 * (y1 - y0):
            rows.append((y1, []))
        rows[-1][1].append((x0, text))
    return "\n".join(" ".join(s for _, s in sorted(row)) for _, row in rows)


def _reading_order(page):
    # 全页按纵坐标排序会把两栏正文拼成同一行。只在中缝两侧都存在
    # 多行正文且纵向重叠时分栏，保留通栏摘要、标题和单栏页的顺序。
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((*line["bbox"], text))
    width, mid = page.cropbox.width, page.cropbox.width / 2
    # 个别 PDF 的标点、英文单词或字形框伸入栏间空白。只容许明显
    # 属于一栏的长行略过中线，短居中标题仍作为两栏间的分界。
    def column(line):
        x0, _, x1, _, _ = line
        if x1 <= mid or (x0 < width * .25 and x1 <= mid + width * .015):
            return 0
        if x0 >= mid or (x1 > width * .75 and x0 >= mid - width * .015):
            return 1
        return None

    body = [l for l in lines if l[2] - l[0] >= width * .22]
    left = [l[1] for l in body if column(l) == 0]
    right = [l[1] for l in body if column(l) == 1]
    if (min(len(left), len(right)) < 3 or
            min(max(left), max(right)) <= max(min(left), min(right))):
        return page.get_text("text", sort=True)

    # 首页摘要有时独占右侧宽栏。把左侧收稿信息等排到摘要之前，避免插入句中。
    inset = [l for l in lines if width * .27 <= l[0] <= width * .42 and l[2] > width * .82]
    sidebar, top = set(), 0
    if page.number == 0 and len(inset) >= 3:
        top, bottom = min(l[1] for l in inset), max(l[3] for l in inset)
        edge = min(l[0] for l in inset)
        sidebar = {l for l in lines if top <= l[1] <= bottom and l[2] < edge}
    parts, columns = [], [[], []]
    header, footer = [], []
    for line in sorted(lines, key=lambda l: (top - .1 if l in sidebar else l[1], l[0])):
        if line[3] < page.cropbox.height * .07:
            header.append(line)
        elif line[1] > page.cropbox.height * .94:
            footer.append(line)
        elif column(line) is None:
            parts.extend(_rows(col) for col in columns if col)
            columns = [[], []]
            parts.append(line[4])
        else:
            columns[column(line)].append(line)
    parts.extend(_rows(col) for col in columns if col)
    return "\n\n".join(filter(None, (_rows(header), "\n".join(parts), _rows(footer))))


def extract_pages(raw: bytes) -> list[str]:
    if not raw or len(raw) > 50 * 1024 * 1024:
        raise ValueError("请选择非空且不超过 50 MB 的 PDF。")
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("文件已加密，请先在本地解锁 PDF。")
            if not doc.is_pdf or not 0 < len(doc) <= 1500:
                raise ValueError("仅支持 1 至 1500 页的 PDF。")
            pages = []
            for page in doc:
                text = _reading_order(page).replace("\x00", "")
                text = re.sub(r"(?<=[a-z])[-‐\u00ad][ \t]*\n[ \t]*(?=[a-z])", "", text)
                text = re.sub(r"(?<=[\u3400-\u9fff，、；（])[ \t]*\n[ \t]*(?=[\u3400-\u9fffA-Za-z])", "", text)
                text = re.sub(r"[ \t]+", " ", text)
                pages.append(re.sub(r"\n{3,}", "\n\n", text).strip())
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("无法解析这份 PDF，请检查文件是否损坏。") from exc
    if not any(pages):
        raise ValueError("未找到文本层。扫描版论文请先做 OCR，再上传。")
    return pages
