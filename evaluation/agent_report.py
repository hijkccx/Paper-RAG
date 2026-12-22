"""从本轮隔离库的正式答卷和评分生成可本地阅读的中文报告。"""
from collections import Counter
from html import escape
import re
import sqlite3

from evaluation.agent_run import BASE, MAX_REQUESTS, read


def load(name):
    return read(BASE / (name + ".json"))


def index(name):
    return {r["id"]: r for r in load(name)}


def clean(value):
    return escape(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", " ", str(value)))


LABELS = {"pass": "通过", "partial": "部分通过", "fail": "未通过"}


def badge(grade):
    return f'<span class="{grade}">{LABELS[grade]}</span>'


def card(title, rows):
    c = Counter(r["grade"] for r in rows)
    assert not c.keys() - LABELS.keys()
    return (f'<section>{title}<strong>{c["pass"]} / {len(rows)}</strong>'
            f'完全通过 · 部分通过 {c["partial"]} · 未通过 {c["fail"]}</section>')


def render_answer(title, run, grade):
    row = load(run + "/" + grade["id"])
    assert row["online"] and not row.get("error") and row["id"] == grade["id"]
    refs = "".join(f'<blockquote>[{s["number"]}] {clean(s["filename"])} · PDF 第 {s["page"]} 页'
                   f'<p>{clean(s["excerpt"])}</p></blockquote>' for s in row["sources"])
    notes = "".join(f'<p>{clean(grade[k])}</p>' for k in ("reason", "issue", "suggestion")
                    if grade.get(k) and grade[k] != "无")
    if refs:
        refs = f'<details><summary>核对引用原句和页码</summary>{refs}</details>'
    return (f'<section><b>{title}</b> {badge(grade["grade"])}<div>{notes}</div>'
            f'<details><summary>查看回答与引用</summary><p>{clean(row["answer"])}</p>{refs}'
            f'</details></section>')


STYLE = """
*{box-sizing:border-box}body{max-width:1060px;margin:40px auto;padding:0 20px 64px;background:#f4f6f3;
color:#172f35;font:15px/1.7 "Microsoft YaHei",sans-serif}h1{font-size:30px;margin:10px 0}h2{font-size:20px}
p{white-space:pre-wrap;margin:8px 0;overflow-wrap:anywhere}article,section,aside{padding:16px 20px;
border:1px solid #d9e1db;border-radius:12px;background:white;margin:10px 0}article section{background:#fafbf9}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}
strong{display:block;font-size:32px;color:#006a58}summary{font-weight:600;cursor:pointer;padding:6px 0}
section summary,small{color:#126254}span{display:inline-block;margin:0 5px;padding:1px 8px;
font-size:13px;font-weight:500;border-radius:6px}.pass{background:#d5f2e7;color:#095a43}
.partial{background:#fff0cc;color:#784800}.fail{background:#ffdfd9;color:#932d1f}
blockquote{margin:12px 0;border-left:3px solid #6f9f93;padding-left:16px;color:#415a59}
nav{padding:12px 0}a{color:#07594c}aside{border-left:5px solid #0a6759}
"""


def main():
    before, after, blind, extra = [index("grade_" + n) for n in ("baseline", "retest", "holdout", "targeted")]
    coverage = index("coverage")
    common = [r for r in coverage.values() if r["before"]]
    questions = load("questions") + load("sealed")
    rubric = index("rubric") | index("rubric_sealed")
    assert set(before) == set(after) and len(before) == 15 and len(blind) == 5
    assert set(after) | set(blind) == {q["id"] for q in questions} == set(rubric)
    assert len(extra) == 3 and len(common) == 14
    with sqlite3.connect((BASE / "requests.db").as_uri() + "?mode=ro", uri=True) as db:
        counts = dict(db.execute("SELECT run,count(*) FROM requests GROUP BY run"))
    used = sum(counts.values())
    assert used <= MAX_REQUESTS
    full = lambda rows, field: sum(r[field] == "pass" for r in rows)
    model = clean(load("retest/Q01")["mode"].split(" · ")[-1])
    parts = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>研读 · 论文问答评测</title><style>{STYLE}</style>
<small>研读 / PAPER RAG　·　{model}</small>
<h1>论文问答评测</h1>
<p>两篇论文，15 道原题，5 道封存新题。含中文问题、英文问题、连续追问、跨论文比较、错误前提和普通编程。</p>
<div class="grid">{card("修改前 · 原题", list(before.values()))}
{card("修改后 · 同题复测", list(after.values()))}{card("首次盲测 · 新题", list(blind.values()))}</div>
<aside><b>检索能否提供足够证据</b>
<p>14 道需查论文的原题中，覆盖全部必要信息的从 {full(common, "before")} 道增至 {full(common, "after")} 道。5 道新题有 {full([r for r in coverage.values() if not r["before"]], "after")} 道覆盖全部要点。编程题无需查论文。上方成绩按实际显示的答案和引用评定。</p>
<p>本轮用研究目标、摘要、方法和结论补全回答流程。追问优先检索当前动作，保留上文主题。分组题可同时检索表注与续表，跨页句子保留分别引用的页码。</p></aside>
<h2>如何理解结果</h2>
<p>提问智能体先确定题目，评估智能体根据 PDF 全文预先列出要点。回答智能体用隔离库调用应用和已配置模型。修改智能体依据原题反馈修复，代码冻结后再测新题。评估智能体独立看答案及其引用，属于智能体评审。样本仅覆盖两篇论文，含一份中文译本。</p>
<p>通过要求覆盖关键要点并有相应证据。主要方向正确但缺项、引文不全或有局部错误，计为部分通过。核心判断错误或答非所问，计为未通过。</p>
<p>共记录 {used}/{MAX_REQUESTS} 次请求，含首轮 {counts["baseline"]} 次、鉴权失败 {counts["regression"]} 次、同题复测 {counts["retest"]} 次、新题 {counts["holdout"]} 次及定向验证 {counts.get("targeted", 0)} 次。失败请求未列入回答成绩。测试使用独立会话。</p>
<p>额外复核单列于对应题内。Q04 使用已保存的模型输出重新校验表格百分比，H02、H05 在见过题目之后重新调用模型。三项均保留原评分。</p>
<nav><a href="#original">查看原题</a>　<a href="#blind">查看新题</a>　<label><input id="only" type="checkbox">只看复测或盲测未完全通过的题</label></nav>"""]
    for q in questions:
        key = q["id"]
        if key == "Q01":
            parts.append('<h2 id="original">原题复测</h2>')
        elif key == "H01":
            parts.append('<h2 id="blind">封存新题</h2>')
        old = before.get(key)
        new = (after if old else blind)[key]
        status = (badge(old["grade"]) + " → " if old else "") + badge(new["grade"])
        parts.append(f'<article class="g-{new["grade"]}"><details><summary>{key}　{clean(q["question"])}　{status}</summary>')
        if key in coverage:
            parts.append("<p><b>检索证据</b>　" + clean(coverage[key]["reason"]) + "</p>")
        parts.append('<details><summary>参考要点</summary><p>' + clean(rubric[key]["expected"]) + "</p></details>")
        if old:
            parts.append(render_answer("修改前", "baseline", old))
        parts.append(render_answer("同题复测" if old else "首次盲测", "retest" if old else "holdout", new))
        if key in extra:
            replay = key == "Q04"
            parts.append(render_answer("本地校验回放" if replay else "定向复核", "replay" if replay else "targeted", extra[key]))
        parts.append("</details></article>")
    parts.append("""<script>document.querySelector('#only').onchange=function(){
    document.querySelectorAll('.g-pass').forEach(x=>x.hidden=this.checked)}</script></html>""")
    (BASE / "评测报告.html").write_text("\n".join(parts), encoding="utf8")
    print("评测报告已生成", used, "次请求")


if __name__ == "__main__":
    main()

