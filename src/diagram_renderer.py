"""安全的本地 Mermaid 流程图渲染（Streamlit iframe 隔离）。

设计要点
--------
- 固定版本 Mermaid 11.12.0 的浏览器 IIFE bundle 已 vendored 到
  ``static/mermaid/mermaid-11.12.0.min.js``（MIT，见同目录 LICENSE 与
  THIRD_PARTY_NOTICES.md）。运行时不访问任何 CDN / 网络。
- 输入是**已由后端清洗**的 flowchart/graph Mermaid 源码（纯文本）。本模块不做
  二次清洗，但做纵深防御：源码经 JSON 编码（``<`` ``>`` ``&`` U+2028/U+2029
  转义为 ``\\u003c`` 等）后放入 ``<script type="application/json">`` 数据块，
  前端用 ``JSON.parse(el.textContent)`` 读取；源码绝不拼接进 JS/HTML，
  展示源码只用 ``textarea.value`` / ``textContent``，绝不用 innerHTML 插源码。
- bundle 内联进每个组件 iframe（自包含、无需额外静态服务）。内联前防御性地把
  ``</script`` 替换为 ``<\\/script``；已核实该固定 bundle 中 ``</script`` 与
  ``<script`` 计数均为 0（见 THIRD_PARTY_NOTICES.md）。
- ``mermaid.initialize({startOnLoad:false, securityLevel:'strict',
  suppressErrorRendering:true, flowchart:{htmlLabels:false, useMaxWidth:false,
  wrappingWidth:220}})``；只调用 ``mermaid.parse`` / ``mermaid.render``，
  不调用 ``bindFunctions``（禁用 click/href 回调），无 eval / new Function /
  内联事件属性。渲染产物 SVG 仅用 DOMParser 插入；解析失败直接显示错误与
  可复制源码，绝不使用 innerHTML。
- iframe ``<head>`` 内置严格 CSP meta：``default-src 'none'``，仅放行内联
  脚本/样式（``script-src 'unsafe-inline'``、``style-src 'unsafe-inline'``），
  img/font/media/connect/frame/object/base-uri/form-action 全部 ``'none'``，
  阻断任何外部请求；本地内联 bundle 与样式不受影响。
- 语法错误 / bundle 加载失败 / 渲染异常：iframe 内显示友好中文提示，并展示
  可复制的只读源码 textarea；页面其余消息不受影响（单图单 iframe 隔离）。
- 高度：渲染后通过 Streamlit 组件标准协议 ``streamlit:setFrameHeight``
  postMessage 自适应（顶层 ``height`` 字段，钳制 160–1000px）；``render()``
  默认用 ``estimate_height()`` 按节点数/方向估计初始高度（同样钳制
  160–1000px）；若宿主不响应该消息，则回退为该初始高度 + iframe 内部滚动。

API
---
- ``render_html(source, *, element_id="mermaid-diagram") -> str``：
  返回完整自包含 HTML（供测试或 ``st.components.v1.html`` 使用）。
- ``estimate_height(source, *, default=480) -> int``：
  纯 Python 高度估计（按 Mermaid 源码节点数/方向，钳制 160–1000px）。
- ``render(source, *, key=None, height=None) -> None``：
  调用 ``streamlit.components.v1.html`` 渲染单张图。``key`` 仅用于派生
  element_id（components.html 本身没有 key 参数）。``height`` 为 None 时
  使用 ``estimate_height(source)``；显式传入时尊重并钳制到上限 1000px。

调用示例::

    from src.diagram_renderer import render
    render(safe_source, key=f"{msg_key}-diagram-0")
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path
from string import Template

__all__ = [
    "MERMAID_VERSION",
    "BUNDLE_PATH",
    "LICENSE_PATH",
    "NOTICES_PATH",
    "render_html",
    "estimate_height",
    "render",
    "bundle_sha256",
]

MERMAID_VERSION = "11.12.0"

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static" / "mermaid"
BUNDLE_PATH = _STATIC_DIR / f"mermaid-{MERMAID_VERSION}.min.js"
LICENSE_PATH = _STATIC_DIR / "LICENSE"
NOTICES_PATH = _STATIC_DIR / "THIRD_PARTY_NOTICES.md"

_DEFAULT_ELEMENT_ID = "mermaid-diagram"
_ELEMENT_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SCRIPT_CLOSE_RE = re.compile(r"</script", re.IGNORECASE)

# 高度估计（纯 Python，不依赖浏览器测量；与 iframe 内 fitHeight 同一钳制区间）
_HEIGHT_MIN = 160
_HEIGHT_MAX = 1000
_HEIGHT_CHROME = 140   # 工具栏 + 内边距 + 边框等固定开销（px）
_TD_PER_NODE = 100     # 纵向（TD/TB/BT）每节点约一档高度 + 边间距（px）
_LR_PER_NODE = 50      # 横向（LR/RL）高度主要由分支行数决定，系数取小

_COMMENT_RE = re.compile(r"%%[^\n]*")
_QUOTED_RE = re.compile(r'"[^"]*"')
_EDGE_LABEL_RE = re.compile(r"\|[^|\n]*\|")
_SHAPE_RES = (
    re.compile(r"\[[^\[\]]*\]"),
    re.compile(r"\([^()]*\)"),
    re.compile(r"\{[^{}]*\}"),
)
_DIRECTION_RE = re.compile(
    r"\b(?:graph|flowchart)\s+(TD|TB|BT|LR|RL)\b", re.IGNORECASE
)
# 非节点行（声明/样式/子图边界等），不参与节点计数
_SKIP_LINE_RE = re.compile(
    r"^\s*(?:graph\b|flowchart\b|subgraph\b|end\b|style\b|classDef\b|"
    r"class\b|linkStyle\b|click\b|direction\b)",
    re.IGNORECASE,
)
# 边箭头（-->、---、-.->、==>、<-->、--x/--o 等）与 &/; 分隔
_ARROW_SPLIT_RE = re.compile(r"<[-=.]{2,}>|[-=.]{2,}[>xo]?|[;&]")
_NODE_ID_RE = re.compile(r"\s*([A-Za-z0-9_\u00c0-\uffff]+)")

# 注意：模板正文（CSS/JS）中不得出现裸 ``$``（string.Template 占位符语法）；
# bundle 与 JSON 数据作为*替换值*注入，不会被再次扫描。
_HTML_TEMPLATE = Template(
    r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'none'; font-src 'none'; media-src 'none'; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mermaid 图表</title>
<style>
html, body { margin: 0; padding: 0; }
body {
  background: #ffffff;
  color: #163935;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  font-size: 14px;
}
[hidden] { display: none !important; }
.mmd-root { padding: 8px 6px; box-sizing: border-box; }
.mmd-toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.mmd-btn {
  font: inherit; font-size: 12px; line-height: 1.4;
  padding: 3px 12px; border: 1px solid #dce7e1; border-radius: 6px;
  background: #f3f8f4; color: #163935; cursor: pointer;
}
.mmd-btn:hover { background: #e7f1ea; }
.mmd-btn:focus-visible { outline: 2px solid #116958; outline-offset: 1px; }
.mmd-status { font-size: 12px; color: #52706a; }
.mmd-error {
  white-space: pre-wrap; word-break: break-word;
  background: #fff8f0; border: 1px solid #f0c36d; border-radius: 6px;
  padding: 8px 10px; margin-bottom: 6px; font-size: 13px; color: #7a4f01;
}
.mmd-diagram {
  overflow-x: auto; overflow-y: hidden; padding: 8px;
  border: 1px solid #dce7e1; border-radius: 8px; background: #ffffff;
}
.mmd-diagram svg { max-width: none; height: auto; }
.mmd-source textarea {
  display: block; width: 100%; box-sizing: border-box;
  min-height: 120px; resize: vertical;
  font-family: Consolas, "Courier New", monospace; font-size: 12px; line-height: 1.5;
  border: 1px solid #dce7e1; border-radius: 6px; padding: 8px;
  background: #f3f8f4; color: #163935; white-space: pre; overflow: auto;
}
</style>
</head>
<body>
<div id="$eid" class="mmd-root">
  <div class="mmd-toolbar">
    <button type="button" class="mmd-btn" data-mmd-action="toggle" aria-expanded="false">查看源码</button>
    <button type="button" class="mmd-btn" data-mmd-action="copy">复制源码</button>
    <span class="mmd-status" role="status" aria-live="polite"></span>
  </div>
  <div class="mmd-error" hidden></div>
  <div class="mmd-diagram" role="img" aria-label="Mermaid 流程图"></div>
  <div class="mmd-source" hidden>
    <textarea readonly spellcheck="false" aria-label="Mermaid 源码（只读）"></textarea>
  </div>
</div>
<script type="application/json" id="$data_id">$payload_json</script>
<script>
/* Mermaid $version (MIT) — vendored local bundle, unmodified except defensive <\/script escaping. */
$bundle_js
</script>
<script>
(function () {
  "use strict";
  var root = document.getElementById("$eid");
  if (!root) { return; }
  var dataEl = document.getElementById("$data_id");
  var toggleBtn = root.querySelector('[data-mmd-action="toggle"]');
  var copyBtn = root.querySelector('[data-mmd-action="copy"]');
  var statusEl = root.querySelector(".mmd-status");
  var errorEl = root.querySelector(".mmd-error");
  var diagramEl = root.querySelector(".mmd-diagram");
  var sourcePanel = root.querySelector(".mmd-source");
  var sourceTa = sourcePanel.querySelector("textarea");

  var source = "";
  try {
    var payload = JSON.parse(dataEl.textContent);
    if (payload && typeof payload.source === "string") { source = payload.source; }
  } catch (e) { /* 数据块损坏时按空源码处理，下方会给出错误提示 */ }
  sourceTa.value = source;

  function fitHeight() {
    try {
      var h = Math.ceil(document.body.getBoundingClientRect().height) + 10;
      h = Math.max(160, Math.min(h, 1000));
      /* Streamlit 组件协议：setFrameHeight 读取顶层 height 字段；
         args 仅作旧版兼容保留，不能只发 args。 */
      window.parent.postMessage(
        { isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: h, args: h }, "*"
      );
    } catch (e) { /* 宿主不支持时回退为固定高度 + 内部滚动 */ }
  }

  function setSourceVisible(visible) {
    sourcePanel.hidden = !visible;
    toggleBtn.textContent = visible ? "收起源码" : "查看源码";
    toggleBtn.setAttribute("aria-expanded", visible ? "true" : "false");
    fitHeight();
  }

  function showError(title, detail) {
    var msg = title;
    if (detail) {
      detail = String(detail);
      if (detail.length > 400) { detail = detail.slice(0, 400) + "…"; }
      msg += "\n" + detail;
    }
    errorEl.textContent = msg;
    errorEl.hidden = false;
    diagramEl.hidden = true;
    setSourceVisible(true);
  }

  function copyFallback(text) {
    var ok = false;
    var ta = null;
    try {
      ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      ta.style.top = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      ta.setSelectionRange(0, text.length);
      ok = document.execCommand("copy");
    } catch (e) { ok = false; }
    if (ta && ta.parentNode) { ta.parentNode.removeChild(ta); }
    return ok;
  }

  function reportCopy(ok) {
    statusEl.textContent = ok ? "已复制到剪贴板" : "复制失败，请在源码框中手动选择复制";
    window.setTimeout(function () { statusEl.textContent = ""; }, 4000);
    if (!ok) { setSourceVisible(true); sourceTa.focus(); sourceTa.select(); }
  }

  function copySource() {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(source).then(
        function () { reportCopy(true); },
        function () { reportCopy(copyFallback(source)); }
      );
    } else {
      reportCopy(copyFallback(source));
    }
  }

  toggleBtn.addEventListener("click", function () {
    setSourceVisible(sourcePanel.hidden);
  });
  copyBtn.addEventListener("click", copySource);

  function insertSvg(svgText) {
    try {
      var parsed = new DOMParser().parseFromString(svgText, "image/svg+xml");
      var docEl = parsed.documentElement;
      if (docEl && docEl.nodeName.toLowerCase() === "svg" &&
          parsed.getElementsByTagName("parsererror").length === 0) {
        diagramEl.appendChild(document.importNode(docEl, true));
        var svg = diagramEl.querySelector("svg");
        if (svg) { svg.style.maxWidth = "none"; }
        return true;
      }
    } catch (e) { /* 下方按失败处理 */ }
    return false;
  }

  function errText(e) {
    if (e && typeof e.message === "string" && e.message) { return e.message; }
    return String(e);
  }

  async function main() {
    var mmd = window.mermaid;
    if (!mmd || typeof mmd.render !== "function" || typeof mmd.parse !== "function") {
      showError("图表组件加载失败：本地 Mermaid 资源未能初始化。",
        "可复制下方源码，在外部 Mermaid 工具中查看。");
      fitHeight();
      return;
    }
    try {
      mmd.initialize({
        startOnLoad: false,
        securityLevel: "strict",
        suppressErrorRendering: true,
        theme: "neutral",
        fontFamily: '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif',
        flowchart: { htmlLabels: false, useMaxWidth: false, wrappingWidth: 220, curve: "basis" }
      });
    } catch (e) {
      showError("图表组件初始化失败。", errText(e));
      fitHeight();
      return;
    }
    if (!source.trim()) {
      showError("没有可渲染的图表源码。");
      fitHeight();
      return;
    }
    try {
      await mmd.parse(source);
    } catch (e) {
      showError("图表语法有误，无法渲染。请检查 Mermaid 源码（可复制后在外部工具中调试）。", errText(e));
      fitHeight();
      return;
    }
    try {
      var renderId = "mmd-" + Math.random().toString(36).slice(2, 10);
      var out = await mmd.render(renderId, source);
      var svgText = out && typeof out.svg === "string" ? out.svg : "";
      if (!svgText) { throw new Error("empty svg output"); }
      if (!insertSvg(svgText)) { throw new Error("SVG parse failed (DOMParser)"); }
      /* 不调用 out.bindFunctions：strict 模式下禁用 click/href 交互。 */
    } catch (e) {
      showError("图表渲染失败。可复制下方源码，在外部 Mermaid 工具中查看。", errText(e));
    }
    fitHeight();
    window.setTimeout(fitHeight, 120);
  }

  main().catch(function (e) {
    showError("图表渲染发生未知错误。", errText(e));
    fitHeight();
  });
})();
</script>
</body>
</html>
"""
)


def _clean_element_id(element_id: object) -> str:
    """把任意输入收敛为安全的 HTML id 字符集 [A-Za-z0-9_-]，最长 64。"""
    cleaned = _ELEMENT_ID_RE.sub("-", str(element_id or "")).strip("-")[:64]
    return cleaned or _DEFAULT_ELEMENT_ID


def _json_for_script(payload: dict) -> str:
    """JSON 编码并转义 <、>、&、U+2028/U+2029，确保无法跳出 script 数据块。"""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


@functools.lru_cache(maxsize=1)
def _bundle_js() -> str:
    """读取并缓存本地 bundle；内联前防御性转义 ``</script``。"""
    js = BUNDLE_PATH.read_text(encoding="utf-8")
    if f'version:"{MERMAID_VERSION}"' not in js:
        raise RuntimeError(
            f"本地 Mermaid bundle 版本标记缺失（期望 {MERMAID_VERSION}）：{BUNDLE_PATH}"
        )
    return _SCRIPT_CLOSE_RE.sub("<\\/script", js)


@functools.lru_cache(maxsize=1)
def bundle_sha256() -> str:
    """本地 bundle 的 SHA256（小写十六进制），供审计/测试。"""
    return hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()


def render_html(source: str, *, element_id: str = _DEFAULT_ELEMENT_ID) -> str:
    """返回自包含的隔离 HTML：本地 bundle 内联 + JSON 数据块 + 安全渲染脚本。

    ``source`` 应为已由后端清洗的 Mermaid 源码；本函数不做二次清洗，
    仅做 JSON 安全编码。``element_id`` 会被收敛为安全 id 字符集。
    """
    if not isinstance(source, str):
        raise TypeError("source 必须是 str（已清洗的 Mermaid 源码）")
    eid = _clean_element_id(element_id)
    return _HTML_TEMPLATE.substitute(
        eid=eid,
        data_id=eid + "-data",
        payload_json=_json_for_script({"source": source, "elementId": eid}),
        bundle_js=_bundle_js(),
        version=MERMAID_VERSION,
    )


def _count_nodes(source: str) -> int:
    """粗略统计 flowchart/graph 源码中的去重节点 id 数（纯正则，不执行源码）。

    依次移除注释、引号字符串、边标签 ``|...|``、形状标签 ``[..](..){..}``，
    跳过声明/样式行，再按边箭头与 ``&``/``;`` 切分，取各片段的前导标识符。
    对不可信源码只做文本分析，计数误差由高度钳制兜底，无注入面。
    """
    text = _COMMENT_RE.sub(" ", source)
    text = _QUOTED_RE.sub(" ", text)
    text = _EDGE_LABEL_RE.sub(" ", text)
    for _ in range(4):  # 处理 ((..))、{{..}} 等嵌套形状
        stripped = text
        for rx in _SHAPE_RES:
            stripped = rx.sub(" ", stripped)
        if stripped == text:
            break
        text = stripped
    ids: set[str] = set()
    for line in text.splitlines():
        if _SKIP_LINE_RE.match(line):
            continue
        for frag in _ARROW_SPLIT_RE.split(line):
            m = _NODE_ID_RE.match(frag)
            if m:
                ids.add(m.group(1))
    return len(ids)


def estimate_height(source: str, *, default: int = 480) -> int:
    """按 Mermaid 源码节点数/方向估计 iframe 初始高度（px，钳制 160–1000）。

    - 纵向（TD/TB/BT，含未写方向的默认值）：``140 + 100 * 节点数``，
      5 节点链约 640px，足以完整显示约 498px 的 SVG 与工具栏/内边距；
    - 横向（LR/RL）：``140 + 50 * 节点数``（高度主要由分支行数决定，
      链长主要增加宽度，系数取小以免异常过高）；
    - 空源码/无法识别节点时返回 ``default``（同样钳制）。
    纯文本启发式，不依赖外部库或浏览器测量。
    """
    fallback = max(_HEIGHT_MIN, min(int(default), _HEIGHT_MAX))
    if not isinstance(source, str) or not source.strip():
        return fallback
    m = _DIRECTION_RE.search(_COMMENT_RE.sub(" ", source))
    direction = m.group(1).upper() if m else "TD"
    n = _count_nodes(source)
    if n <= 0:
        return fallback
    per_node = _LR_PER_NODE if direction in ("LR", "RL") else _TD_PER_NODE
    return max(_HEIGHT_MIN, min(_HEIGHT_CHROME + per_node * n, _HEIGHT_MAX))


def render(source: str, *, key: str | None = None, height: int | None = None) -> None:
    """在 Streamlit 中渲染单张 Mermaid 图（单图单 iframe，隔离页面其余消息）。

    仅调用 ``streamlit.components.v1.html``。``key`` 用于派生 element_id
    （components.html 没有 key 参数；元素顺序由 Streamlit 自身保证稳定）。
    ``height`` 为 None 时用 ``estimate_height(source)`` 估计初始高度；
    显式传入时尊重并钳制到上限 1000px。iframe 内渲染成功后会通过 Streamlit
    标准 ``streamlit:setFrameHeight``（顶层 ``height`` 字段）消息尝试自适应。
    """
    import streamlit.components.v1 as components

    element_id = _clean_element_id(key) if key is not None else _DEFAULT_ELEMENT_ID
    html_text = render_html(source, element_id=element_id)
    if height is None:
        height = estimate_height(source)
    else:
        height = min(int(height), _HEIGHT_MAX)
    components.html(html_text, height=height, scrolling=True)
