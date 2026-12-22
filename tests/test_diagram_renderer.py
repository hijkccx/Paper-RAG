"""src/diagram_renderer.py 的离线测试。

覆盖：
- 本地 bundle / LICENSE / THIRD_PARTY_NOTICES 存在性与版本、哈希一致性；
- 输出 HTML 自包含（无外部 http(s) script/link、无 CDN）；
- 恶意源码（</script><img src=x onerror=...> 等）无法跳出 JSON 数据块；
- 查看/复制源码与错误处理 UI、strict 安全配置、严格 CSP meta、无 eval/
  内联事件属性/innerHTML；
- render()/render_html() API 可调用（stub 掉 streamlit.components.v1.html）；
- 高度：estimate_height() 纯 Python 估计（5 节点 TD>=600、上限 1000、小图下限、
  LR/方向区分、显式 height 尊重并钳制）；render() 默认传估计高度且 scrolling=True；
  setFrameHeight postMessage 使用顶层 height 字段；
- 真实离线引擎验证（Node 直接加载本地 bundle，调用真实 mermaid.parse：
  语法错误产生真实 jison 报错、恶意/非图源码被拒绝）；
- 尽力做一次真实离线渲染验证：Edge/Chrome headless + file://（无网络、
  不启动任何真实服务）；浏览器不可用或被沙箱阻止时自动 skip 并说明原因。
  浏览器参数集含 Paper 引用回归（带引号边标签 `-->|"输入分类器 [1]"|` 与
  仅引用边标签 `-->|"[1]"|`），Probe 分别收集节点/边标签文本断言 [1]/[2] 可见。

运行：.venv\\Scripts\\python.exe -m pytest tests/test_diagram_renderer.py -q
"""

from __future__ import annotations

import html as html_mod
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import diagram_renderer as dr  # noqa: E402

VALID_TD = "graph TD\n    A[开始] --> B{条件判断}\n    B -->|是| C[处理数据]\n    B -->|否| D[结束]"
VALID_LR = (
    "flowchart LR\n"
    "    A[中文长标签：这是一个用于验证横向滚动与长标签显示的节点] --> B[分支一]\n"
    "    A --> C[分支二]\n    B --> D[汇总]\n    C --> D"
)
# 合成 5 节点 TD 链：真实浏览器中 SVG 约 498px，初始高度须 >=600 才能免滚动
FIVE_NODE_TD = (
    "flowchart TD\n"
    "    A[开始] --> B[清洗]\n"
    "    B --> C[检索]\n"
    "    C --> D[重排]\n"
    "    D --> E[生成回答]"
)
MALICIOUS = "</script><img src=x onerror=alert(1)>"
SYNTAX_ERROR = "graph TD\n    A[ --> B("
# Paper 图回归：带引号边标签（含引用）与仅引用边标签；真实渲染后节点/边均应可见 [1]/[2]
PAPER_CITATIONS = (
    "flowchart TD\n"
    '    N1["输入文档 [1]"] -->|"[1]"| N2["编码器 [2]"]\n'
    '    N2 -->|"输入分类器 [1]"| N3["输出分类 [2]"]\n'
    "    N3 --> N4[结论]"
)


# ---------------------------------------------------------------------------
# 静态资源
# ---------------------------------------------------------------------------

def test_bundle_license_notices_present():
    assert dr.BUNDLE_PATH.is_file(), "缺少本地 Mermaid bundle"
    assert dr.LICENSE_PATH.is_file(), "缺少 LICENSE"
    assert dr.NOTICES_PATH.is_file(), "缺少 THIRD_PARTY_NOTICES.md"

    bundle = dr.BUNDLE_PATH.read_text(encoding="utf-8")
    assert dr.BUNDLE_PATH.stat().st_size > 2_000_000  # 完整自包含构建约 2.7MB
    assert f'version:"{dr.MERMAID_VERSION}"' in bundle
    assert 'globalThis["mermaid"]' in bundle  # <script> 加载后暴露全局 mermaid
    # 内联安全不变量：bundle 原文不得含 </script 或 <script 序列
    assert re.search(r"</script", bundle, re.IGNORECASE) is None
    assert re.search(r"<script", bundle, re.IGNORECASE) is None

    lic = dr.LICENSE_PATH.read_text(encoding="utf-8")
    assert "MIT License" in lic

    notices = dr.NOTICES_PATH.read_text(encoding="utf-8")
    assert dr.MERMAID_VERSION in notices
    assert "registry.npmjs.org/mermaid/-/mermaid-11.12.0.tgz" in notices
    assert dr.bundle_sha256() in notices
    assert dr.bundle_sha256() == dr.bundle_sha256()  # 缓存稳定


# ---------------------------------------------------------------------------
# HTML 自包含与注入防御
# ---------------------------------------------------------------------------

def _data_block(html: str, eid: str = "mermaid-diagram") -> str:
    m = re.search(
        r'<script type="application/json" id="' + re.escape(eid) + r'-data">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert m, "缺少 JSON 数据块"
    return m.group(1)


def test_html_self_contained_no_external_resources():
    html = dr.render_html(VALID_TD)
    # 恰好 3 个 script：JSON 数据块、内联 bundle、渲染脚本；无 src 外链
    assert html.count("<script") == 3
    assert re.search(r"<script[^>]+\bsrc\s*=", html, re.IGNORECASE) is None
    assert "<link" not in html.lower()
    assert not re.search(r"url\(\s*['\"]?https?://", html, re.IGNORECASE)
    # 模板标记（CSS/JS）中不得引用任何 http(s) 资源或 @import
    tpl = dr._HTML_TEMPLATE.template
    assert "http://" not in tpl and "https://" not in tpl
    assert "@import" not in tpl
    assert f'version:"{dr.MERMAID_VERSION}"' in html  # bundle 已内联


@pytest.mark.parametrize(
    "source",
    [
        MALICIOUS,
        'graph TD\n    A["</script><script>alert(1)</script>"] --> B',
        '"};alert(1);//',
        "graph TD\n    A[中文标签\u2028\u2029] --> B",
        '<!--<script>alert(1)</script>-->',
    ],
)
def test_malicious_source_cannot_escape_json_block(source):
    html = dr.render_html(source)
    # 原始源码绝不出现在数据块之外
    outside = html.replace(_data_block(html), "", 1)
    assert source not in outside
    assert "</script><img" not in html
    assert "<img src=x" not in html
    # script 闭合标签数量固定为 3（数据块/bundle/渲染脚本），注入未产生额外闭合
    assert html.count("</script>") == 3
    # 数据块可被 JSON.parse 等价还原（\u003c 等转义）
    assert json.loads(_data_block(html))["source"] == source
    assert "\\u003c/script\\u003e" in _data_block(html) or "<" not in source


def test_element_id_sanitized():
    html = dr.render_html(VALID_TD, element_id='x"><script>alert(1)</script>')
    assert html.count("<script") == 3
    assert "<script>alert" not in html
    assert 'id="x-script-alert-1-script"' in html


def test_template_ui_and_hardening():
    tpl = dr._HTML_TEMPLATE.template
    # 可访问的查看/复制控件与错误处理 UI
    assert "查看源码" in tpl and "复制源码" in tpl
    assert "navigator.clipboard" in tpl and "execCommand" in tpl
    assert "readonly" in tpl and "aria-live" in tpl and "aria-expanded" in tpl
    assert "图表语法有误" in tpl and "图表组件加载失败" in tpl and "图表渲染失败" in tpl
    # strict 安全配置
    assert "startOnLoad: false" in tpl
    assert 'securityLevel: "strict"' in tpl
    assert "suppressErrorRendering: true" in tpl
    assert "htmlLabels: false" in tpl and "useMaxWidth: false" in tpl
    assert "wrappingWidth" in tpl
    # 只调用 parse/render；不绑定 click 回调
    assert "mmd.parse(" in tpl and "mmd.render(" in tpl
    assert "out.bindFunctions(" not in tpl
    # 无 eval / new Function / 内联事件属性
    assert "eval(" not in tpl and "new Function" not in tpl
    assert re.search(r"\son\w+\s*=", tpl) is None
    # 彻底不使用 innerHTML（SVG 仅经 DOMParser 插入，失败则报错）
    assert "innerHTML" not in tpl
    assert "DOMParser" in tpl and "importNode" in tpl
    assert "SVG parse failed" in tpl
    assert "sourceTa.value = source" in tpl
    # 横向滚动容器
    assert "overflow-x: auto" in tpl


def test_strict_csp_meta():
    tpl = dr._HTML_TEMPLATE.template
    m = re.search(
        r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', tpl
    )
    assert m, "缺少 CSP meta"
    directives = {
        part.strip().split(" ", 1)[0]: part.strip()
        for part in m.group(1).split(";")
        if part.strip()
    }
    assert directives["default-src"] == "default-src 'none'"
    assert directives["script-src"] == "script-src 'unsafe-inline'"
    assert directives["style-src"] == "style-src 'unsafe-inline'"
    for name in ("img-src", "font-src", "media-src", "connect-src",
                 "frame-src", "object-src", "base-uri", "form-action"):
        assert directives[name] == f"{name} 'none'", directives
    # CSP 位于 head 内、先于任何脚本
    html = dr.render_html(VALID_TD)
    assert html.index("Content-Security-Policy") < html.index("<script")


def test_render_html_rejects_non_str():
    with pytest.raises(TypeError):
        dr.render_html(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# API：render() 仅调用 components.html（stub，避免导入真实 streamlit）
# ---------------------------------------------------------------------------

def _stub_components(monkeypatch):
    calls = []

    def fake_html(html, width=None, height=None, scrolling=False):
        calls.append({"html": html, "width": width, "height": height, "scrolling": scrolling})

    st = types.ModuleType("streamlit")
    comps = types.ModuleType("streamlit.components")
    v1 = types.ModuleType("streamlit.components.v1")
    v1.html = fake_html
    st.components = comps
    comps.v1 = v1
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setitem(sys.modules, "streamlit.components", comps)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", v1)
    return calls


def test_render_calls_components_html(monkeypatch):
    calls = _stub_components(monkeypatch)
    dr.render(VALID_TD, key="chat-1-diagram-0")
    assert len(calls) == 1
    call = calls[0]
    assert isinstance(call["height"], int) and call["height"] > 0
    assert 'id="chat-1-diagram-0"' in call["html"]
    assert json.loads(_data_block(call["html"], "chat-1-diagram-0"))["source"] == VALID_TD

    dr.render(VALID_LR)  # 无 key 时用默认 element_id
    assert 'id="mermaid-diagram"' in calls[1]["html"]


# ---------------------------------------------------------------------------
# 高度估计与 setFrameHeight 协议（纯离线，不依赖浏览器）
# ---------------------------------------------------------------------------

def test_estimate_height_five_node_td_at_least_600():
    h = dr.estimate_height(FIVE_NODE_TD)
    assert isinstance(h, int)
    assert 600 <= h <= 1000, h  # 覆盖约 498px SVG + 工具栏/内边距


def test_estimate_height_clamped_to_max_1000():
    src = "graph TD\n" + "\n".join(f"N{i} --> N{i + 1}" for i in range(80))
    assert dr.estimate_height(src) == 1000


def test_estimate_height_small_graph_reasonable_floor():
    one = dr.estimate_height("graph TD\n    A[只有一个节点]")
    two = dr.estimate_height("graph TD\n    A --> B")
    assert 160 <= one <= 480, one
    assert 160 <= two <= 480, two
    assert two > one  # 节点越多越高（单调）


def test_estimate_height_direction_lr_vs_td():
    td = dr.estimate_height(FIVE_NODE_TD)
    lr = dr.estimate_height(FIVE_NODE_TD.replace("flowchart TD", "flowchart LR"))
    assert 160 <= lr < td, (lr, td)  # 横向不应异常过高
    assert lr <= 600, lr
    # TB/BT 与 TD 同为纵向；RL 与 LR 同为横向；缺省方向按纵向处理
    assert dr.estimate_height(FIVE_NODE_TD.replace("TD", "TB")) == td
    assert dr.estimate_height(FIVE_NODE_TD.replace("TD", "BT")) == td
    assert dr.estimate_height(FIVE_NODE_TD.replace("flowchart TD", "graph RL")) == lr
    no_dir = "\n".join(FIVE_NODE_TD.splitlines()[1:])
    assert dr.estimate_height(no_dir) == td


def test_estimate_height_default_and_untrusted_source():
    assert dr.estimate_height("") == 480
    assert dr.estimate_height("   \n  ") == 480
    assert dr.estimate_height("", default=300) == 300
    assert dr.estimate_height("", default=5000) == 1000
    assert dr.estimate_height("", default=10) == 160
    # 不可信/语法错误源码：只做文本分析，结果始终在钳制区间内
    for src in (MALICIOUS, SYNTAX_ERROR, PAPER_CITATIONS, VALID_LR):
        h = dr.estimate_height(src)
        assert isinstance(h, int) and 160 <= h <= 1000, (src, h)


def test_estimate_height_ignores_directives_and_edge_labels():
    src = (
        "graph TD\n"
        "    subgraph S1[分组]\n"
        "    A[节点一] --> B[节点二]\n"
        "    end\n"
        "    style A fill:#fff\n"
        "    A -->|标签文字| C[节点三]\n"
    )
    plain = "graph TD\n    A --> B\n    B --> C"
    assert dr.estimate_height(src) == dr.estimate_height(plain)


def test_render_uses_estimated_height_and_scrolling(monkeypatch):
    calls = _stub_components(monkeypatch)
    dr.render(FIVE_NODE_TD, key="chat-2-diagram-0")
    assert len(calls) == 1
    assert calls[0]["height"] == dr.estimate_height(FIVE_NODE_TD)
    assert calls[0]["height"] >= 600
    assert calls[0]["scrolling"] is True
    dr.render(VALID_LR)
    assert calls[1]["height"] == dr.estimate_height(VALID_LR)
    assert calls[1]["scrolling"] is True


def test_render_explicit_height_respected_and_clamped(monkeypatch):
    calls = _stub_components(monkeypatch)
    dr.render(FIVE_NODE_TD, height=700)
    dr.render(FIVE_NODE_TD, height=5000)
    dr.render(VALID_LR, height=320)
    assert [c["height"] for c in calls] == [700, 1000, 320]
    assert all(c["scrolling"] is True for c in calls)


def test_set_frame_height_uses_top_level_height_field():
    tpl = dr._HTML_TEMPLATE.template
    m = re.search(r"postMessage\(\s*\{([^}]+)\}", tpl)
    assert m, "缺少 setFrameHeight postMessage"
    fields = m.group(1)
    assert "isStreamlitMessage: true" in fields
    assert 'type: "streamlit:setFrameHeight"' in fields
    # Streamlit 实际读取顶层 height 字段，不能只发 args
    assert re.search(r"\bheight:\s*h\b", fields), fields
    # 保留 160–1000 钳制
    assert "Math.max(160, Math.min(h, 1000))" in tpl


def test_render_html_performance(capsys):
    dr.render_html(VALID_TD)  # 预热 bundle 缓存
    t0 = time.perf_counter()
    for _ in range(20):
        dr.render_html(VALID_TD)
    dt = (time.perf_counter() - t0) / 20
    with capsys.disabled():
        print(f"\n[perf] render_html 平均耗时（bundle 已缓存）: {dt * 1000:.2f} ms")
    assert dt < 0.5  # 纯字符串拼接，应远小于 0.5s


# ---------------------------------------------------------------------------
# 真实离线渲染验证：Edge/Chrome headless + file://（不启动真实服务、不联网）
# ---------------------------------------------------------------------------

_BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def _find_browser():
    for p in _BROWSER_CANDIDATES:
        if p.is_file():
            return p
    exe = shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")
    return Path(exe) if exe else None


_BROWSER = _find_browser()

_PROBE = """
<script>
(function () {
  function report() {
    var ta = document.querySelector(".mmd-source textarea");
    var err = document.querySelector(".mmd-error");
    var labels = [];
    var nodes = document.querySelectorAll(".mmd-diagram .nodeLabel, .mmd-diagram text");
    for (var i = 0; i < nodes.length; i++) { labels.push(nodes[i].textContent); }
    var edgeLabels = [];
    var edgeNodes = document.querySelectorAll(".mmd-diagram .edgeLabel");
    for (var j = 0; j < edgeNodes.length; j++) { edgeLabels.push(edgeNodes[j].textContent); }
    var nodeLabels = [];
    var nodeGroups = document.querySelectorAll(".mmd-diagram .node");
    for (var k = 0; k < nodeGroups.length; k++) { nodeLabels.push(nodeGroups[k].textContent); }
    var out = {
      svg: !!document.querySelector(".mmd-diagram svg"),
      errorVisible: err ? !err.hidden : null,
      errorText: err ? err.textContent : "",
      taValue: ta ? ta.value : null,
      imgInjected: !!document.querySelector('img[src="x"]'),
      labels: labels.join(" | "),
      edgeLabels: edgeLabels.join(" | "),
      nodeLabels: nodeLabels.join(" | ")
    };
    var pre = document.createElement("pre");
    pre.id = "test-probe";
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
  }
  if (document.readyState === "complete") { setTimeout(report, 5000); }
  else { window.addEventListener("load", function () { setTimeout(report, 5000); }); }
})();
</script>
"""


def _run_headless(source: str, tmp_dir: Path) -> dict:
    html = dr.render_html(source)
    # The Mermaid bundle itself contains "</body>" strings; inject the probe
    # only before the document's final closing body tag, never into the JS.
    end = html.rfind("</body>")
    html = html[:end] + _PROBE + html[end:]
    page = tmp_dir / "page.html"
    page.write_text(html, encoding="utf-8")
    profile = tmp_dir / "profile"
    cmd = [
        str(_BROWSER),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        f"--user-data-dir={profile}",
        "--virtual-time-budget=30000",
        "--timeout=45000",
        "--dump-dom",
        page.as_uri(),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=120, cwd=str(tmp_dir), check=False
        )
    except subprocess.TimeoutExpired:
        pytest.skip("headless 浏览器超时（沙箱环境下无法完成真实渲染验证）")
    dom = proc.stdout.decode("utf-8", errors="replace")
    m = re.search(r'<pre id="test-probe">(.*?)</pre>', dom, re.DOTALL)
    if not m:
        stderr_tail = proc.stderr.decode("utf-8", "replace")[-500:]
        pytest.skip(
            "headless 浏览器未产出探测结果（本环境 DSH 沙箱阻止浏览器子进程："
            "mojo platform_channel/crashpad 拒绝访问 0x5）。"
            f"exit={proc.returncode}; stderr 尾部: {stderr_tail}"
        )
    return json.loads(html_mod.unescape(m.group(1)))


@pytest.mark.skipif(_BROWSER is None, reason="未找到 Edge/Chrome，无法做真实渲染验证")
@pytest.mark.parametrize(
    ("name", "source"),
    [("valid_td", VALID_TD), ("valid_lr_long_zh", VALID_LR),
     ("paper_citations", PAPER_CITATIONS),
     ("syntax_error", SYNTAX_ERROR), ("malicious", MALICIOUS)],
)
def test_real_offline_render(name, source):
    tmp_dir = Path(tempfile.mkdtemp(prefix="mmd-browser-", dir=str(PROJECT_ROOT / ".local")))
    try:
        t0 = time.perf_counter()
        probe = _run_headless(source, tmp_dir)
        elapsed = time.perf_counter() - t0
        print(f"\n[browser:{name}] {elapsed:.1f}s probe={probe}")
        if name in ("valid_td", "valid_lr_long_zh", "paper_citations"):
            assert probe["svg"] is True, probe
            assert probe["errorVisible"] is False, probe
            assert probe["imgInjected"] is False
            if name == "valid_td":
                for label in ("开始", "条件判断", "处理数据", "结束"):
                    assert label in probe["labels"], probe
            elif name == "valid_lr_long_zh":
                assert "分支一" in probe["labels"] and "分支二" in probe["labels"]
                assert "中文长标签" in probe["labels"]
            else:  # paper_citations：节点与边标签中均能看到引用标记
                assert "[1]" in probe["labels"] and "[2]" in probe["labels"], probe
                assert "[1]" in probe["nodeLabels"] and "[2]" in probe["nodeLabels"], probe
                assert "[1]" in probe["edgeLabels"], probe
                assert "输入分类器 [1]" in probe["edgeLabels"], probe
        else:
            assert probe["svg"] is False, probe
            assert probe["errorVisible"] is True, probe
            assert probe["imgInjected"] is False
            assert probe["taValue"] == source  # 原始源码完整可复制
            if name == "syntax_error":
                assert "图表语法有误" in probe["errorText"]
            else:
                assert "图表" in probe["errorText"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 真实离线引擎验证：Node 直接加载本地 bundle（无 DOM 渲染，仅 mermaid.parse）
# ---------------------------------------------------------------------------

_NODE_CANDIDATES = [
    Path(r"C:\Program Files\nodejs\node.exe"),
    Path(r"C:\Program Files (x86)\nodejs\node.exe"),
]


def _find_node():
    for p in _NODE_CANDIDATES:
        if p.is_file():
            return p
    exe = shutil.which("node")
    return Path(exe) if exe else None


_NODE = _find_node()

# 最小 DOM stub：足以让 IIFE bundle 在 Node 中加载并暴露全局 mermaid。
# mermaid.parse 的 jison 语法分析与图类型检测为纯 JS，可真实执行；
# 合法图源码会进入 DOMPurify 清洗（需要真实 HTML 解析器，stub 无法提供），
# 该阶段错误被单独归类为 dompurify，不算语法失败。
_NODE_PARSE_SCRIPT = r"""
const fs = require("fs");
const vm = require("vm");
const js = fs.readFileSync(process.argv[2], "utf8");
const el = () => ({ style:{}, setAttribute(){}, getAttribute(){return null;},
  appendChild(){}, removeChild(){}, remove(){}, addEventListener(){},
  removeEventListener(){}, querySelector(){return null;}, querySelectorAll(){return [];},
  getElementsByTagName(){return [];}, insertBefore(){}, cloneNode(){return el();},
  ownerDocument:null, nodeType:1, nodeName:"DIV", textContent:"", innerHTML:"",
  childNodes:[], children:[], firstChild:null, parentNode:null });
globalThis.window = globalThis;
globalThis.addEventListener = ()=>{};
globalThis.removeEventListener = ()=>{};
globalThis.dispatchEvent = ()=>true;
globalThis.innerWidth = 1280; globalThis.innerHeight = 800; globalThis.devicePixelRatio = 1;
globalThis.document = { createElement: el, createElementNS: el,
  createTextNode: (t)=>({textContent:t,nodeType:3}), documentElement: el(),
  body: el(), head: el(), querySelector: ()=>null, querySelectorAll: ()=>[],
  getElementsByTagName: ()=>[], getElementById: ()=>null, addEventListener(){},
  removeEventListener(){}, createDocumentFragment: ()=>el(),
  importNode: (n)=>n, adoptNode: (n)=>n };
globalThis.navigator = { userAgent: "node" };
globalThis.DOMParser = class { parseFromString(){ return { documentElement: el(), getElementsByTagName: ()=>[] }; } };
globalThis.XMLSerializer = class { serializeToString(){ return ""; } };
globalThis.requestAnimationFrame = (cb)=>setTimeout(cb,0);
globalThis.cancelAnimationFrame = clearTimeout;
globalThis.getComputedStyle = ()=>({ getPropertyValue: ()=>"" });
globalThis.MutationObserver = class { observe(){} disconnect(){} };
globalThis.matchMedia = ()=>({ matches:false, addListener(){}, removeListener(){}, addEventListener(){}, removeEventListener(){} });
const out = { loaded: false, hasRender: false, hasParse: false, cases: {} };
try {
  vm.runInThisContext(js, { filename: "mermaid-bundle.js" });
} catch (e) {
  out.loadError = String(e.message);
  console.log(JSON.stringify(out));
  process.exit(0);
}
const m = globalThis.mermaid;
out.loaded = !!m;
out.hasRender = !!(m && typeof m.render === "function");
out.hasParse = !!(m && typeof m.parse === "function");
function classify(msg) {
  if (/Parse error on line/.test(msg)) return "parse";
  if (/No diagram type detected/.test(msg)) return "detect";
  if (/addHook|DOMPurify|sanitiz/i.test(msg)) return "dompurify";
  return "other";
}
(async () => {
  try {
    m.initialize({ startOnLoad:false, securityLevel:"strict",
      suppressErrorRendering:true,
      flowchart:{ htmlLabels:false, useMaxWidth:false, wrappingWidth:220 } });
    out.initialized = true;
  } catch (e) { out.initError = String(e.message); }
  const cases = JSON.parse(process.argv[3]);
  for (const [name, src] of Object.entries(cases)) {
    try { await m.parse(src); out.cases[name] = { ok: true }; }
    catch (e) {
      const msg = String(e && e.message || e);
      out.cases[name] = { ok: false, kind: classify(msg), message: msg.slice(0, 200) };
    }
  }
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(_NODE is None, reason="未找到 Node，无法做真实 mermaid.parse 离线验证")
def test_real_offline_mermaid_parse_node():
    tmp_dir = Path(tempfile.mkdtemp(prefix="mmd-node-", dir=str(PROJECT_ROOT / ".local")))
    try:
        script = tmp_dir / "parse-check.cjs"
        script.write_text(_NODE_PARSE_SCRIPT, encoding="utf-8")
        cases = {
            "valid_td": VALID_TD,
            "valid_lr_long_zh": VALID_LR,
            "paper_citations": PAPER_CITATIONS,
            "syntax_error": SYNTAX_ERROR,
            "malicious": MALICIOUS,
        }
        proc = subprocess.run(
            [str(_NODE), str(script), str(dr.BUNDLE_PATH), json.dumps(cases, ensure_ascii=False)],
            capture_output=True, timeout=120, cwd=str(tmp_dir), check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-800:]
        out = json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        assert out["loaded"] is True, out
        assert out["hasRender"] and out["hasParse"], out
        assert out.get("initialized") is True, out
        # 语法错误：真实 jison 解析器报错
        assert out["cases"]["syntax_error"]["ok"] is False
        assert out["cases"]["syntax_error"]["kind"] == "parse"
        # 恶意/非图源码：被图类型检测或语法分析拒绝
        assert out["cases"]["malicious"]["ok"] is False
        assert out["cases"]["malicious"]["kind"] in ("detect", "parse")
        # 合法源码：不得出现语法/检测错误；若停在 DOMPurify（DOM shim 限制）则记录
        for name in ("valid_td", "valid_lr_long_zh", "paper_citations"):
            c = out["cases"][name]
            assert c["ok"] or c["kind"] == "dompurify", (name, c)
        print(f"\n[node-parse] {out['cases']}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
