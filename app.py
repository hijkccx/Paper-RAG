"""Streamlit 入口。运行方式见 README.md。"""
from dataclasses import replace

import streamlit as st
from config import Settings
from src import ui
from src.database import Database
from src.demo import demo_papers

st.set_page_config(page_title="研读 · Paper RAG", page_icon="📖", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(ui.STYLE, unsafe_allow_html=True)
state = st.session_state
try:
    config = Settings.load()
except (ValueError, TypeError) as exc:
    st.error(f"请检查 .env 中的设置。{exc}")
    st.stop()
db = Database(config.data)


@st.cache_resource(show_spinner=False)
def resources(data, model, batch, threads, chunk_size, overlap):
    # 缓存参数仅包含本地索引配置，不包含 API 密钥或用户聊天内容。
    from src.library import Library
    cfg = Settings(data=data, embedding=model, batch=batch, threads=threads,
                   chunk_size=chunk_size, overlap=overlap)
    return Library(cfg, Database(data))


def library():
    return resources(config.data, config.embedding, config.batch, config.threads,
                     config.chunk_size, config.overlap)


def reset_fulltext_authorization():
    # 切换对话、新对话或重新选择文献后，全文授权必须重新显式开启。
    state.fulltext_epoch = int(state.get("fulltext_epoch", 0)) + 1


def notify(message):
    state.notice = message
    st.rerun()


def import_files(files):
    saved, duplicates, failures = [], 0, []
    bar = st.progress(0.0, "正在准备本地模型，首次加载需要一些时间…")
    for name, raw in files:
        try:
            def progress(value):
                bar.progress(value, f"建立索引 · {name} · {value:.0%}")
            pid, changed = library().ingest(name, raw, progress)
            saved.append(pid)
            duplicates += int(not changed)
        except (ValueError, FileNotFoundError) as e:
            failures.append(f"{name} · {e}")
        except Exception as e:
            failures.append(f"{name} · 导入失败（{type(e).__name__}），请检查本地模型和文件。")
    bar.empty()
    if saved:
        current = list(dict.fromkeys(db.selection(sid) + saved))
        db.set_selection(sid, current)
        reset_fulltext_authorization()
        state.pop(f"papers_{sid}", None)
        state.upload_version = state.get("upload_version", 0) + 1
        state.notice = f"新增 {len(saved)-duplicates} 篇，复用已有论文 {duplicates} 篇。已加入当前对话。"
        state.page = "library" if failures else "chat"
    state.errors = failures
    st.rerun()


@st.dialog("删除对话")
def confirm_chat(target):
    st.text(target["title"])
    st.write("将永久删除这条对话的全部消息和引用，论文库会保留。")
    cancel, confirm = st.columns(2)
    if cancel.button("取消", width="stretch"):
        st.rerun()
    if confirm.button("确认删除对话", key=f"confirm_chat_{target['id']}",
                      type="primary", width="stretch"):
        db.delete_session(target["id"])
        if state.sid == target["id"]:
            state.pop("sid")
            reset_fulltext_authorization()
        st.rerun()


@st.dialog("移除论文")
def confirm_paper(paper):
    st.text(paper["name"])
    st.write("这份 PDF 和索引将从本地论文库移除。历史消息中引用的原文快照会保留。")
    if st.button("确认移除", type="primary", width="stretch"):
        with st.spinner("清理本地索引…"):
            library().remove(paper["id"])
        reset_fulltext_authorization()
        state.pop(f"papers_{sid}", None)
        notify("已移除论文和对应的向量索引。")


papers = db.papers()
legacy = [p for p in papers if config.needs_layout_upgrade(p["index_name"])]
if legacy and not state.get("layout_upgrade_attempted"):
    state.layout_upgrade_attempted = True
    for i, paper in enumerate(legacy, 1):
        with st.spinner(f"正在用本地 PDF 更新分栏索引（{i}/{len(legacy)}），仅首次需要…"):
            try:
                library().upgrade_layout(paper)
            except Exception as exc:
                st.warning(f"{paper['name']} 更新失败（{type(exc).__name__}），已保留旧索引。可到论文库重建。")
    papers = db.papers()
ready = {p["id"]: p["name"] for p in papers if p["index_name"] == config.index_name}
sessions = db.sessions()
if not sessions:
    db.new_session(ready)
    sessions = db.sessions()
if state.get("sid") not in {s["id"] for s in sessions}:
    state.sid = sessions[0]["id"]
sid = state.sid
state.setdefault("page", "chat")
state.setdefault("fulltext_epoch", 0)
delete_target = None


def open_session(target_sid):
    state.sid = target_sid
    state.page = "chat"
    reset_fulltext_authorization()


def new_chat():
    state.sid = db.new_session(ready)
    state.page = "chat"
    reset_fulltext_authorization()


def open_library():
    state.page = "library"


def open_chat():
    state.page = "chat"


def selection_changed():
    reset_fulltext_authorization()


with st.sidebar:
    ui.brand()
    st.button("新对话", type="primary", icon=":material/add:", width="stretch",
              on_click=new_chat)
    st.button(f"论文库　{len(papers)}", icon=":material/library_books:", width="stretch",
              on_click=open_library)
    ui.section("历史对话")
    with st.container(key="chat_history", height=235, border=False):
        for row in sessions:
            active = sid == row["id"] and state.page == "chat"
            title, remove = st.columns([5, 1], vertical_alignment="center")
            title.button(row["title"], icon=":material/chat_bubble_outline:",
                         key=f"s_{row['id']}", type="secondary" if active else "tertiary",
                         width="stretch", help=row["title"],
                         on_click=open_session, args=(row["id"],))
            if remove.button("删除对话", key=f"delete_chat_{row['id']}", type="tertiary",
                             icon=":material/delete_outline:", width="stretch",
                             help=f"删除对话 · {row['title']}"):
                delete_target = row
    st.divider()
    ui.section("回答方式")
    with st.expander("配置在线模型"):
        st.caption(f"当前接口 {config.base_url}")
        st.caption("已读取本地配置。填写临时密钥可覆盖本次连接，清空后恢复。" if config.api_key else
                   "可在项目 .env 保存密钥，或仅在本次网页连接中输入。")
        temporary_key = st.text_input("API Key", type="password", key="session_api_key")
    key = temporary_key.strip() or config.api_key
    online = st.toggle("启用大模型生成", disabled=not key, value=False) and bool(key)
    strict = False
    agentic, allow_fulltext = False, False
    if online:
        strict = st.toggle("仅依据论文回答", value=False,
                           help="打开后，除简单寒暄外，所有问题都只根据选中论文回答。")
        agentic = st.toggle("智能研读流程", value=True, key="agentic_mode",
                            help="按定范围、检索、评估、补查、作答的研读流程组织回答，每轮最多 5 次模型调用，费用高于单轮回答。关闭则沿用原有单轮问答。")
        fulltext_key = f"fulltext_mode_{state.fulltext_epoch}_{sid}"
        allow_fulltext = st.toggle("允许发送短论文全文", value=False, key=fulltext_key,
                                   disabled=not agentic,
                                   help="仅在在线且启用智能研读时生效。开启会把所选论文全文发送给模型服务，可能增加费用。") and agentic
        st.caption(f"{config.model} · {config.base_url}")
        st.caption("问题和相关对话会发送给上述服务。查阅论文时还会发送检索到的片段。")
        if agentic:
            st.caption("智能研读每轮最多 5 次模型调用，费用高于普通回答；“研读过程”仅展示简短步骤，不含模型内部推理。")
            st.caption("已开启全文发送：所选论文全文（最多约 24,000 字符，超限自动改为分散检索）会发送给模型服务，可能增加费用。"
                       if allow_fulltext else
                       "当前只发送检索片段与相关历史。开启“允许发送短论文全文”后，短论文全文会发送给模型服务，可能增加费用。")
        else:
            st.caption("已关闭智能研读，沿用原有单轮问答；只发送检索片段与相关历史。")
    else:
        st.caption("当前为本地模式。启用大模型后可自由对话、写代码和分析论文。")
    with st.expander("检索设置"):
        st.caption("CPU · " + config.embedding)
        expand = st.toggle("中英文术语扩展", value=True,
                           help="同时检索原问题和对照术语，优先展示覆盖更多关键概念的片段。")
        k = st.slider("召回数量 Top-K", 1, 20, config.top_k, key="k")
        threshold = st.slider("最低余弦相似度", -1.0, 1.0, config.min_score, 0.01, key="score")
        st.caption("提高阈值会减少结果。如漏掉相关段落，可适当降低。")

if delete_target is not None:
    confirm_chat(delete_target)
if state.get("notice"):
    st.success(state.pop("notice"))
for failure in state.pop("errors", []):
    st.error(failure)

if state.page == "library":
    ui.header("论文库", "导入可提取文字的 PDF。原文件与索引保存在这台电脑上。")
    uploads = st.file_uploader("选择中英文文献", type=["pdf"], accept_multiple_files=True,
                               key=f"up_{state.get('upload_version', 0)}",
                               help="每份不超过 50 MB。扫描件请先做 OCR。")
    a, b = st.columns(2)
    if a.button("建立索引并加入对话", type="primary", disabled=not uploads,
                icon=":material/add_circle_outline:", width="stretch"):
        import_files((f.name, f.getvalue()) for f in uploads)
    b.button("返回当前对话", icon=":material/arrow_back:", width="stretch",
             on_click=open_chat)
    st.divider()
    ui.section(f"已存文献 · {len(papers)} 篇")
    if not papers:
        st.caption("库内暂无文献。也可以返回对话页，试用内置的双语模拟材料。")
    for p in papers:
        with st.container(border=True):
            label, remove = st.columns([5, 1])
            label.text(p["name"])
            label.caption(f"{p['pages']} 页　·　{p['chunks']} 个文本块　·　{p['added'][:10]}")
            if remove.button("移除", key="rm_" + p["id"]):
                confirm_paper(p)
            if p["id"] not in ready:
                st.warning("模型或分块设置改变，需要重新建立索引。")
                if st.button("重建索引", key="ri_" + p["id"]):
                    import_files([(p["name"], library().path(p["id"]).read_bytes())])
    st.stop()

conversation = db.messages(sid)
if not papers and not conversation:
    st.markdown(ui.HERO, unsafe_allow_html=True)
    left, right = st.columns(2)
    left.button("上传自己的论文", type="primary", icon=":material/upload_file:",
                width="stretch", on_click=open_library)
    if right.button("载入双语示例", icon=":material/science:", width="stretch"):
        import_files(demo_papers())
    st.caption("支持有文本层的 PDF　·　每份 50 MB 以内　·　CPU 本地索引")
else:
    if online and not strict:
        ui.header("科研助手", "可以直接提问。涉及论文时会按智能研读流程多轮查阅所选原文，并区分文献依据与模型分析。"
                  if agentic else "可以直接提问。涉及论文时会查阅所选原文，并区分文献依据与模型分析。")
    else:
        ui.header("论文问答", "选择需要查阅的论文，回答下方可展开核对原文。")
    if len(ready) != len(papers):
        st.warning("部分论文等待重建索引，请前往论文库处理。")

selection = [i for i in db.selection(sid) if i in ready]
ids, compare = [], False
if ready:
    widget = f"papers_{sid}"
    if widget in state:
        state[widget] = [i for i in state[widget] if i in ready]
    ids = st.multiselect("本次检索范围", list(ready), format_func=ready.get,
                         default=selection, key=widget, placeholder="选择一篇或多篇论文",
                         on_change=selection_changed)
    if ids != selection:
        db.set_selection(sid, ids)
    if len(ids) >= 2:
        compare = st.toggle("逐篇对比", disabled=len(ids) > 5, key=f"compare_{sid}",
                            help="限 2~5 篇，各取 Top-K 个候选段落。") and len(ids) <= 5
    if not ids:
        st.caption("未选择论文。可直接对话，核对文献时再选择论文。" if online and not strict
                   else "选择论文后可以检索原文。")

suggestion = None
if conversation:
    st.caption(f"共 {len(conversation)//2} 轮问答　·　历史引用按当时的原文保留")
elif ids:
    with st.container(border=True):
        ui.section("可以试着问")
        questions = ["这篇论文使用了哪些输入特征？", "训练集和测试集是怎样划分的？", "论文有哪些创新点？"]
        if len(ids) > 1:
            questions[0] = "这些论文分别使用了什么方法预测电池健康状态？" if any(
                "示例 A" in ready[i] for i in ids) else "这些论文的研究方法和输入特征有何区别？"
        for i, q in enumerate(questions):
            if st.button(q, icon=":material/arrow_outward:", type="tertiary", key=f"example_{i}"):
                suggestion = q
        if not online:
            st.caption("当前为本地摘录。需要中文归纳时，可在侧栏配置并启用大模型。")

for m in conversation:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            st.caption(m["mode"] + "　·　" + m["created"][:16] + " UTC")
            # 历史正文原样展示，不再调用 paper_prose 改写；流程图作为独立附件渲染。
            ui.answer(m["content"], key=f"message_{m['id']}")
            if m.get("diagram"):
                ui.diagram_attachment(m["diagram"], key=f"message_{m['id']}_diagram")
            # 独立的持久化提示：绝不拼进正文，也不改写正文；旧消息默认空则不显示。
            if m.get("diagram_error"):
                st.warning("流程图未展示：" + m["diagram_error"])
            if m.get("notice"):
                st.caption(m["notice"])
            if m.get("trace"):
                ui.trace(m["trace"])
        else:
            st.text(m["content"])
        if m["sources"]:
            with st.expander(f"查看原文与页码 · {len(m['sources'])} 条"):
                for ref in m["sources"]:
                    st.text(f"[{ref['number']}] {ref['filename']} · 第 {ref['page']} 页")
                    if str(ref.get("chunk_id", "")).startswith("fulltext:"):
                        st.caption("全文页")
                    else:
                        st.caption(f"检索最高余弦相似度 {ref['score']:.3f}")
                    st.text(ref["excerpt"])
                    st.divider()

last_mode = conversation[-1]["mode"] if conversation else ""
if (ids and len(conversation) >= 2 and conversation[-2]["role"] == "user"
        and (any(tag in last_mode for tag in ("证据不足", "回答未完成", "自检未通过"))
             or (online and "本地摘录" in last_mode))):
    if st.button("用当前所选论文重新回答" if online else "重新查找本地原文", icon=":material/refresh:",
                 help="用当前的检索范围和回答方式重新提问，保留旧回答。"):
        suggestion = conversation[-2]["content"]

placeholder = "问概念、写代码，或结合论文讨论研究思路" if online and not strict else "输入问题，按 Enter 发送"
question = st.chat_input(placeholder, max_chars=1200)
if question or suggestion:
    with st.spinner("正在处理问题…" if online else "正在本地处理…"):
        from src.rag_pipeline import ask
        try:
            settings = replace(config, top_k=k, min_score=threshold, api_key=key)
            ask(library(), sid, question or suggestion, ids, settings,
                online=online, compare=compare, expand=expand, strict=strict,
                agentic=agentic, allow_fulltext=allow_fulltext)
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
        else:
            st.rerun()
