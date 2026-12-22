"""Mermaid 流程图的提取、安全清洗和受控源码生成。

普通对话的 Mermaid 代码在浏览器端由固定版本、本地打包的 Mermaid 以
strict 安全级别渲染；论文模式不直接把模型给的 Mermaid 字符串交给浏览器，
而是先核验节点和连线引用的 spans，再由本模块生成受限的 flowchart 源码。
"""
import re

MAX_SOURCE_CHARS = 12_000
MAX_LABEL_CHARS = 500

_HEADER = re.compile(r"^(?:flowchart|graph)\b", re.I)
_HTML = re.compile(r"<\s*/?\s*[A-Za-z][^>]*>|<!--|<!\[CDATA\[|<\?|<!DOCTYPE", re.I)
_PROTOCOL = re.compile(r"(?i)\b(?:javascript|vbscript|file|ftp|https?|mailto|tel)\s*:")
_DATA_URL = re.compile(r"(?i)\bdata\s*:\s*(?:image|text|application|font|audio|video|multipart)/")
_MARKDOWN_LINK = re.compile(r"\]\s*\(")
_CSS_RESOURCE = re.compile(
    r"(?i)(?:\burl\s*\(|@import\b|\bexpression\s*\(|-moz-binding\b|\bbehavior\s*:|"
    r"\b(?:-webkit-)?image-set\s*\()")
_NETWORK_SHAPE = re.compile(
    r"(?i)(?:[\"']?\b(?:img|icon)\b[\"']?\s*:|\bshape\s*:\s*[\"']?(?:image|img|icon)\b)")
_EXTENDED_SHAPE = re.compile(r"@\s*\{")
_EVENT_HANDLER = re.compile(r"(?i)\bon[a-z]{3,}\s*=|\b(?:href|xlink:href)\s*=")
_CLICK = re.compile(
    r"(?im)(?:^|[;\n])\s*(?:click|call|href)\b|"
    r"\bclick\s+[A-Za-z_][\w-]*\s+(?:href|call|callback)\b")
_JS_CALL = re.compile(r"(?i)\b(?:fetch|XMLHttpRequest|importScripts|eval|Function)\s*\(")
_ENTITY = re.compile(r"(?i)&\s*(?:#x?[0-9a-f]+|colon|lt|gt|quot|apos)\s*;")
_CONFIG_LINE = re.compile(r"(?im)^\s*(?:config|securityLevel)\s*:")
_DIRECTIVE = re.compile(r"%%\s*\{")
_FRONTMATTER = re.compile(r"(?m)^\s*---\s*$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_VALID_LANGUAGE = re.compile(r"[\w+#.-]{0,24}")


def _first_meaningful_line(source):
    for line in source.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        return stripped
    return ""


def is_flowchart(source):
    """只把以 flowchart/graph 开头的 Mermaid 当作流程图。"""
    return isinstance(source, str) and bool(_HEADER.match(_first_meaningful_line(source)))


def diagram_requested(question):
    """识别明确要求绘制流程图的中英文请求（不是仅提到“流程图”）。"""
    if not isinstance(question, str):
        return False
    return bool(re.search(
        r"(?:画|绘|绘制|画出|画成|画一下|可视化|生成|制作).{0,24}"
        r"(?:流程图|流程圖|flow\s*charts?|flowcharts?|workflow\s+(?:diagram|chart|graph)|"
        r"process\s+(?:diagram|flow\s*chart)|diagram|示意图|框架图|图)|"
        r"\b(?:draw|sketch|create|generate|make|produce|visuali[sz]e|render)\b.{0,40}"
        r"\b(?:flow\s*charts?|flowcharts?|workflow\s+(?:diagram|chart|graph)|"
        r"process\s+(?:diagram|flow\s*chart)|diagram|chart|graph)\b|"
        r"(?:把|将).{0,60}(?:画成|绘成|画为|转为|变成).{0,20}(?:流程图|图)",
        question, re.I))


def sanitize_source(source):
    """返回 (可渲染源码, 拒绝原因)。

    只放行 flowchart/graph 纯文本语法。Mermaid 自己仍以 strict 级别渲染，
    这里是服务端的第一道限制，避免配置指令、HTML、点击回调和外部资源进入
    不可信的浏览器渲染环境。被拒绝的原文由调用方原样、可复制地展示。
    """
    if not isinstance(source, str):
        return None, "Mermaid 源码格式无效。"
    code = source.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "").strip()
    if not code:
        return None, "Mermaid 源码为空。"
    if len(code) > MAX_SOURCE_CHARS:
        return None, f"Mermaid 源码超过 {MAX_SOURCE_CHARS} 个字符，已停止渲染。"
    if _CONTROL.search(code):
        return None, "Mermaid 源码包含不可见控制字符。"
    if not is_flowchart(code):
        return None, "目前只支持 Mermaid flowchart / graph 流程图。"
    if _DIRECTIVE.search(code) or _CONFIG_LINE.search(code) or _FRONTMATTER.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 配置指令。"
    if _HTML.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的 HTML 标签或注释。"
    if _PROTOCOL.search(code) or _DATA_URL.search(code) or _MARKDOWN_LINK.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的外部链接或外部资源。"
    if _EXTENDED_SHAPE.search(code) and _NETWORK_SHAPE.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的外部图片或图标资源。"
    if _CSS_RESOURCE.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的外部资源或样式加载。"
    if _EVENT_HANDLER.search(code) or _CLICK.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的点击事件或回调。"
    if _JS_CALL.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的脚本调用。"
    if _ENTITY.search(code):
        return None, "出于安全考虑，已拦截 Mermaid 中的实体编码。"
    return code, None


def mermaid_fence(language, code):
    """判断一个 fenced code block 是否应交给 Mermaid 流程图渲染/报错。"""
    lang = (language or "").strip().lower()
    if lang in {"mermaid", "mmd"}:
        return True
    return lang == "" and is_flowchart(code)


def _escape_label(text):
    # Mermaid 的实体码可避免引号、竖线和尖括号改变流程图语法；先转义 # 和 &。
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = text.replace("#", "#35;").replace("&", "#38;")
    for old, new in (('"', "#34;"), ("|", "#124;"), ("<", "#60;"), (">", "#62;"), ("`", "#96;")):
        text = text.replace(old, new)
    return text


def build_evidence_mermaid(direction, nodes, edges):
    """由已校验的节点/连线生成受限 Mermaid。nodes 与 edges 均为展示文本。"""
    direction = str(direction).upper()
    if direction not in {"TD", "TB", "LR", "RL", "BT"}:
        raise ValueError("不支持的流程图方向。")
    lines = [f"flowchart {direction}"]
    for node_id, label in nodes:
        if not re.fullmatch(r"N\d+", node_id):
            raise ValueError("流程图节点编号无效。")
        label = _escape_label(label)
        if not label:
            raise ValueError("流程图节点标签为空。")
        lines.append(f'  {node_id}["{label}"]')
    for source, target, label in edges:
        if not (re.fullmatch(r"N\d+", source) and re.fullmatch(r"N\d+", target)):
            raise ValueError("流程图连线编号无效。")
        label = _escape_label(label)
        if label:
            lines.append(f'  {source} -->|"{label}"| {target}')
        else:
            lines.append(f"  {source} --> {target}")
    return "\n".join(lines)
