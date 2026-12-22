"""先识别明确意图，不确定的请求交给在线模型决定是否需要查论文。"""
import re
from enum import Enum
from src.sections import overview_kind


class Intent(str, Enum):
    CHAT = "chat"
    FACT = "fact"
    MIXED = "mixed"
    AUTO = "auto"


def social_reply(question):
    """未联网也能处理简短寒暄。含有实际问题的句子不能在这里截断。"""
    text = re.sub(r"[\s!！?？。,，.～~👋]", "", question).lower()
    if text in {"你好", "您好", "嗨", "哈喽", "你好呀", "你好啊", "在吗", "hi", "hello", "hey",
                "早上好", "下午好", "晚上好", "早安"}:
        return "你好！你可以直接问我一个问题，或者选一篇论文，我们一起读。"
    if text in {"谢谢", "谢谢你", "多谢", "感谢", "thanks", "thankyou"}:
        return "不客气！"
    if text in {"再见", "拜拜", "bye", "goodbye"}:
        return "再见！下次可以从历史对话里继续。"
    return ""


# 明确要核实原文的表达优先于常规概念和编程问题。
DOCUMENT = re.compile(
    r"这[几一两三]?篇|那篇|论文中|论文里|文献中|文献里|文中|原文|本文|该文|该研究|"
    r"这项(?:研究|工作|论文|方法|模型|流程)|该(?:论文|研究|工作|方法|模型|流程)|"
    r"(?:论文|文献)(?:的)?(?:方法|流程|步骤|框架|研究|工作|模型|实验|设计|思路|结果|数据|内容|流程图|示意图)|"
    r"作者|文内|所选|已上传|上传的|材料中|(?:根据|对比|比较|总结|概括|结合).{0,12}(?:论文|文献)|"
    r"这些(?:论文|文献)|各篇|每篇|这份(?:文章|材料|报告)|"
    r"(?:论文|文献)的(?:结论|创新点|研究对象|数据|方法|模型|结果|实验|输入|特征|贡献)|"
    r"第\s*\d+\s*页|(?:图|表|公式)\s*\d+|\.pdf\b|"
    r"\b(?:authors?|(?:this|the|these|selected|uploaded) (?:papers?|articles?|stud(?:y|ies)|pdfs?)|"
    r"table \d+|figure \d+|page \d+)\b", re.I)
FACT = re.compile(
    r"(?:使用|采用|用)了(?:什么|哪|几|多少)|输入特征[是有]|数据集是|"
    r"(?:RMSE|R²|R2|MAE|误差|精度|样本量|准确率|学习率|参数量|训练集|测试集).{0,8}(?:多少|多大|几|达到|呢)|"
    r"文献依据|给出出处|哪一页|出自哪|第几页|"
    r"\b(?:reported|which dataset|how many samples)\b", re.I)
ANALYZE = re.compile(
    r"为什么|为何|怎么理解|解释|推导|分析|缺点|不足|局限|改进|优缺点|优劣|合理吗|创新方向|评价(?!指标)|"
    r"建议|思路|启发|假设|推测|怎么看|你认为|你觉得|能否|可否|行不行|能不能|可以.{0,16}吗|"
    r"换成|替换|换用|复现|实现|设计|写.{0,20}(?:代码|函数|脚本|程序)|优点|优化|怎么做|可行|还能|扩展|假如|如果|"
    r"画.{0,24}(?:流程图|思维导图|框架图|示意图)|画成.{0,10}图|"
    r"\b(?:why|suggest|explain|improve|limitations?|implement|critique|instead|alternatives?)\b", re.I)
GENERAL = re.compile(
    r"什么是|是什么意思|是什么原理|有何区别|有什么区别|怎么计算|公式推导|解释一下|科普|介绍一下|"
    r"^(?:请问)?[a-zA-Z0-9-]+是什么|帮我调试|代码报错|[报出]错了|帮我润色|写一篇|写一段|"
    r"写.{0,15}(?:代码|函数|程序|脚本|邮件|诗|信)|(?:python|matlab).{0,20}(?:代码|实现|编写)|"
    r"画.{0,24}(?:流程图|思维导图|框架图|示意图)|画成.{0,10}图|"
    r"(?:怎么|如何)(?:用|写|学习)|你是谁|你能做什么|你会什么|"
    r"\b(?:what is|what are|define|how to|write (?:a |some )?(?:code|function|script))\b", re.I)
FOLLOW_UP = re.compile(
    r"它|这个|这种|那个|上述|刚才|上面|该方法|该模型|^那|呢[?？]?$|^(?:为什么|为何)[?？]?$|"
    r"^(?:继续|再详细|详细讲|展开讲)|\b(?:it|its|these|this method|they|their)\b", re.I)
ONLY_SOURCE = re.compile(r"(?:只|仅|严格)(?:能|限)?(?:按照?|根据|依据|基于|结合|看|查|用|引用).{0,12}(?:原文|论文|文献)|"
                         r"不要推测|不要推断|(?:作者|文中|论文|原文).{0,8}明确(?:说明|写|提到|指出)|"
                         r"只给原文|仅摘录|only (?:use|from) the paper", re.I)


def classify(question, history, *, selected, compare=False, strict=False):
    if social_reply(question):
        return Intent.CHAT
    if strict or ONLY_SOURCE.search(question):
        return Intent.FACT
    overview = overview_kind(question)
    document = bool(DOCUMENT.search(question)) or bool(overview and re.search(r"论文|文章|文献", question))
    analytical = bool(ANALYZE.search(question))
    factual = bool(FACT.search(question))
    # “这篇论文中什么是 X”需要原文。独立的“什么是 X”不应受选中文献影响。
    if document:
        return Intent.MIXED if analytical or re.search(r"什么是|是什么意思|介绍一下", question) else Intent.FACT
    if factual:
        return Intent.MIXED if analytical else Intent.FACT
    if selected and overview and not re.search(r"什么是创新|怎么写|如何写|怎么找|如何找", question):
        return Intent.MIXED if analytical else Intent.FACT
    if GENERAL.search(question) and not FOLLOW_UP.search(question):
        return Intent.CHAT
    if not selected:
        return Intent.CHAT
    if compare:
        return Intent.MIXED
    if FOLLOW_UP.search(question):
        earlier = [m["content"] for m in history if m["role"] == "user"]
        if earlier and GENERAL.search(earlier[-1]) and not DOCUMENT.search(earlier[-1]):
            return Intent.AUTO
        if analytical:
            return Intent.MIXED
        if earlier and (DOCUMENT.search(earlier[-1]) or FACT.search(earlier[-1])):
            return Intent.FACT
    return Intent.AUTO
