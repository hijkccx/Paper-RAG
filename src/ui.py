"""界面样式和静态插图。动态论文内容由 Streamlit 以纯文本展示。"""
import re

import streamlit as st

from src.mermaid import mermaid_fence, sanitize_source
from src.prompts import one_paragraph

LOGO = """
<svg width="35" height="35" viewBox="0 0 36 36" fill="none" aria-hidden="true">
<rect width="36" height="36" rx="10" fill="#116958"/>
<path d="M8 9.5l10 3.3 10-3.3v16L18 29 8 25.5z" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/>
<path d="M18 13v15M11 6l7 2.5L25 6" stroke="#e1eab0" stroke-width="1.8" stroke-linecap="round"/>
</svg>"""

STYLE = """
<style>
:root {--ink:#163935;--pine:#116958;--mute:#657c75;--line:#dce7e1}
.stApp, .stApp p, .stApp input, .stApp button, .stApp textarea, .stApp h1,.stApp h2,.stApp h3 {
 font-family:Inter,"Segoe UI","Microsoft YaHei UI","Microsoft YaHei",sans-serif}
/* 侧栏展开按钮也在工具栏里，只隐藏无关操作。 */
[data-testid="stAppDeployButton"],[data-testid="stDecoration"],#MainMenu,footer {display:none}
[data-testid="stHeader"]{background:transparent;height:2.8rem}
[data-testid="stExpandSidebarButton"]{width:auto;height:36px;gap:3px;padding:0 10px 0 5px;
 border:1px solid #cbded4;border-radius:10px;background:#f3f8f4;color:var(--pine)}
[data-testid="stExpandSidebarButton"]::after{content:"展开侧栏";font-size:.82rem;white-space:nowrap}
[data-testid="stExpandSidebarButton"]:hover{background:#e1efe7}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarCollapseButton"]{visibility:visible}
[data-testid="stMainBlockContainer"]{max-width:1030px;padding:2.6rem 3rem 3.2rem}
[data-testid="stSidebar"]{border-right:1px solid var(--line)}
[data-testid="stSidebarUserContent"]{padding:.2rem .5rem 1.2rem}
[data-testid="stSidebar"] .stButton button {justify-content:flex-start}
[data-testid="stSidebar"] button p{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:194px}
[data-testid="stSidebar"] .stButton button[kind="tertiary"]{padding:.38rem .75rem}
[data-testid="stSidebar"] .stButton button[kind="secondary"]{border:1px solid #d4e0d9;background:#fff}
.st-key-chat_history [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:minmax(0,1fr) 36px;gap:4px}
.st-key-chat_history [data-testid="stColumn"]{min-width:0;width:100%}
.st-key-chat_history .stButton button [data-testid="stMarkdownContainer"]{min-width:0;overflow:hidden}
[data-testid="stSidebar"] .st-key-chat_history button p{max-width:100%}
[data-testid="stSidebar"] .st-key-chat_history .stButton button{padding:.35rem .45rem}
[data-testid="stSidebar"] .st-key-chat_history [data-testid="stColumn"]:last-child button{
 justify-content:center;padding:0;min-height:36px;color:var(--mute)}
.st-key-chat_history [data-testid="stColumn"]:last-child button:hover{
 background:#fae8e5;color:#a83225}
/* 为读屏保留删除按钮的文字，侧栏中只显示垃圾桶。 */
.st-key-chat_history [data-testid="stColumn"]:last-child button [data-testid="stMarkdownContainer"]{
 position:absolute;width:1px;height:1px;clip-path:inset(50%)}
.stButton button,.stDownloadButton button {border-radius:10px;min-height:2.55rem}
button[kind="primary"]{box-shadow:0 2px 3px #11695814}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:15px}
[data-testid="stChatMessage"]{padding:1rem 1.1rem;border-radius:16px}
[data-testid="stChatMessage"] [data-testid="stText"]{white-space:pre-wrap;font-family:inherit;font-size:.98rem;line-height:1.8;overflow-wrap:anywhere}
[data-testid="stBottomBlockContainer"]{max-width:1030px;padding-left:3rem;padding-right:3rem}
[data-testid="stChatInput"]{border:1px solid #c5d8cf;border-radius:16px;background:#fff;box-shadow:0 5px 18px #16393509}
[data-testid="stChatInput"] textarea{background:#fff}
[data-baseweb="tag"]{background:#dfeee7;color:#1c5449}
.paper-brand{display:flex;align-items:center;gap:.7rem;margin:0 0 1.3rem;font-size:1.15rem;font-weight:700;letter-spacing:.01em}
.paper-brand small{font-size:10px;color:#618076;letter-spacing:.07em;margin-left:.4rem}
.paper-kicker{font-size:.72rem;color:var(--pine);font-weight:650;letter-spacing:.13em;margin:6px 0}
.paper-section{font-weight:600;font-size:.82rem;color:var(--mute);margin:.8rem 0 .1rem}
.paper-title{font-weight:700;letter-spacing:-.03em;font-size:1.86rem;color:var(--ink);margin-bottom:6px}
.paper-help{font-size:.95rem;color:#527169;line-height:1.75}
.paper-hero{overflow:hidden;position:relative;border:1px solid #cbe0d6;
 background:linear-gradient(110deg,#e6f2eb,#f3f5df);padding:2.3rem;border-radius:20px;margin:.65rem 0 .5rem}
.paper-hero .paper-title{font-size:1.75rem;line-height:1.48;margin:12px 0}
.paper-hero .paper-help{max-width:62%}
.paper-hero svg{position:absolute;right:2%;width:33%;height:90%;top:5%}
.paper-tag{font-size:.76rem;background:#e3f1e7;color:#206455;display:inline-block;padding:.42rem .85rem;border-radius:2rem}
@media(max-width:780px){
 [data-testid="stMainBlockContainer"]{padding:3rem 1rem 2rem}
 [data-testid="stBottomBlockContainer"]{padding:0 1rem 1rem}
 .paper-hero{padding:1.3rem}.paper-hero svg{display:none}.paper-hero .paper-help{max-width:100%}
 .paper-hero .paper-title,.paper-title{font-size:1.38rem}
}
</style>"""

HERO = """
<section class="paper-hero">
 <div class="paper-kicker">PAPER RAG　 /　 双语文献检索</div>
 <div class="paper-title">聊研究，也能核对论文原文</div>
 <div class="paper-help">启用大模型即可直接提问，无需先上传论文。<br>也可以先用两份双语示例体验本地检索。</div>
 <svg viewBox="0 0 280 200" fill="none" aria-hidden="true">
  <circle cx="148" cy="102" r="88" fill="#dfebd3"/>
  <g transform="rotate(12 160 94)">
    <rect x="97" y="24" width="115" height="148" rx="9" fill="#afcbbd" stroke="#609886"/>
    <rect x="91" y="19" width="115" height="148" rx="9" fill="#f9fbf2" stroke="#52907d" stroke-width="1.5"/>
  </g>
  <g transform="rotate(-10 112 98)">
    <rect x="54" y="22" width="118" height="150" rx="9" fill="#fff" stroke="#297260" stroke-width="1.8"/>
    <path d="M71 43h34m-34 13h77M71 67h50m-50 9h78" stroke="#81a99b" stroke-width="4" stroke-linecap="round"/>
    <path d="M72 43h36" stroke="#115749" stroke-width="6" stroke-linecap="round"/>
    <path d="M71 96v45h76" stroke="#a3beb4" stroke-width="2"/>
    <path d="M73 128l10-14 16 6 18-22 10 8 21-19" stroke="#25836a" stroke-width="3" stroke-linejoin="round"/>
  </g>
  <circle cx="167" cy="116" r="33" fill="#eff8de" fill-opacity=".9" stroke="#115749" stroke-width="7"/>
  <path d="M192 142l29 29" stroke="#115749" stroke-width="12" stroke-linecap="round"/>
  <path d="M150 118l11 10 20-24" stroke="#6f9959" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
 </svg>
</section>"""


def brand():
    st.markdown(f'<div class="paper-brand">{LOGO}<span>研读<small>PAPER RAG</small></span></div>',
                unsafe_allow_html=True)


def header(title, text):
    st.markdown(f'<div class="paper-title">{title}</div><div class="paper-help">{text}</div>',
                unsafe_allow_html=True)


def section(label):
    st.markdown(f'<div class="paper-section">{label}</div>', unsafe_allow_html=True)


def render_diagram(source, *, key=None, section_name=None):
    """隔离渲染单张流程图；不安全或失败的图退回可复制源码，不影响其他消息。"""
    safe, error = sanitize_source(source)
    if error:
        st.warning(f"该 Mermaid 图未渲染：{error}")
        st.caption("可复制原始源码到本地 Mermaid 编辑器检查；其他内容不受影响。")
        st.code(source.rstrip(), language="mermaid")
        return
    if section_name in {"专业背景", "模型分析与建议"}:
        st.caption(f"此图位于“{section_name}”部分，属于模型分析或一般示意，不是论文原文依据。")
    try:
        from src.diagram_renderer import render
        render(safe, key=key)
    except Exception as exc:
        st.warning(f"流程图渲染组件暂不可用（{type(exc).__name__}）。可复制源码到本地 Mermaid 编辑器查看。")
        st.code(source.rstrip(), language="mermaid")


def paper_prose(content, question, mode):
    """仅在显示时合并旧版逐句引文，保留代码、图和分析分区。"""
    if not ("原文核实" in mode or "综合分析" in mode) or not one_paragraph(question):
        return content
    boundary = re.search(r"```|^【(?:专业背景|模型分析与建议)】", content, re.M)
    end = boundary.start() if boundary else len(content)
    facts = re.sub(r"(?<=\])\n\n(?=[^\n]+ \[\d+\](?:\n|$))", " ", content[:end])
    return facts + content[end:]


def answer(content, *, key=None):
    """分开显示文字、代码和本地 Mermaid 图，不把回答当作可信 HTML。"""
    current_section = None
    diagram_index = 0
    for i, part in enumerate(content.split("```")):
        if not part.strip():
            continue
        if i % 2:
            lang, sep, code = part.partition("\n")
            language = lang.strip()
            if sep and re.fullmatch(r"[\w+#.-]{0,24}", language):
                body = code.rstrip()
                if mermaid_fence(language, body):
                    diagram_index += 1
                    render_diagram(body, key=f"{key or 'answer'}-diagram-{diagram_index}",
                                   section_name=current_section)
                else:
                    st.code(body, language=language or None)
            else:
                st.code(part, language=None)
        else:
            parts = re.split(r"^【(论文依据|专业背景|模型分析与建议)】\s*$", part, flags=re.M)
            for j, text in enumerate(parts):
                if j % 2:
                    current_section = text
                    section(text)
                elif text.strip():
                    # 原样展示正文：保留连续空行、特殊空白与标点，不做任何改写。
                    st.text(text)


_MERMAID_ATTACHMENT = re.compile(
    r"\s*```[ \t]*(?:mermaid|mmd)[ \t]*\r?\n(.*?)```\s*\Z", re.S | re.I)


def diagram_attachment(diagram, *, key):
    """渲染独立持久化的流程图附件，不与正文拼接、不改写正文。

    只接受已校验的 ```mermaid 代码块字符串；解析出源码后复用 render_diagram
    的清洗与隔离渲染路径。空附件不渲染；非 mermaid/畸形输入仅提示，不执行。
    """
    if not diagram:
        return
    if not isinstance(diagram, str):
        st.warning("流程图附件无效：应为 Mermaid 代码块字符串，未渲染。")
        return
    match = _MERMAID_ATTACHMENT.match(diagram)
    if not match:
        st.warning("流程图附件无效：仅支持 mermaid 代码块，未渲染。")
        return
    st.caption("流程图附件")
    render_diagram(match.group(1), key=key)


_TRACE_ICONS = {"ok": "✔", "warn": "⚠", "error": "✖", "skip": "↷"}


def _trace_text(value, limit):
    # 只接受字符串，避免把原始调试对象倾倒进界面；压平空白并截断。
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def trace(steps):
    """折叠展示简短研读步骤。纯文本渲染，过滤无效项并截断摘要，不含思维链或调试数据。"""
    if not isinstance(steps, (list, tuple)):
        return
    lines = []
    for step in steps[:12]:
        if not isinstance(step, dict):
            continue
        label = _trace_text(step.get("label"), 40) or _trace_text(step.get("stage"), 40)
        summary = _trace_text(step.get("summary"), 160)
        if not label and not summary:
            continue
        status = step.get("status")
        icon = _TRACE_ICONS.get(status.lower(), "·") if isinstance(status, str) else "·"
        lines.append(f"{icon} {label}　{summary}".rstrip("　 "))
    if not lines:
        return
    with st.expander("研读过程", expanded=False):
        st.caption("仅展示简短执行步骤，不包含模型内部推理或原始调试数据。")
        for line in lines:
            st.text(line)
