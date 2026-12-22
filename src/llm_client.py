"""只在用户启用在线生成时调用兼容接口。"""
import json
from openai import OpenAI, OpenAIError
from src import prompts
from src.intent import Intent


class ModelUnavailable(Exception):
    pass


def _complete(cfg, messages, *, structured=False):
    if not cfg.api_key:
        raise ModelUnavailable("未配置 API 密钥。")
    try:
        with OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=60, max_retries=0) as client:
            options = {"response_format": {"type": "json_object"}} if structured else {}
            result = client.chat.completions.create(
                model=cfg.model, temperature=cfg.temperature, messages=messages, **options)
            content = (result.choices[0].message.content or "").strip()
            if not content:
                raise ModelUnavailable("模型未返回有效内容，请重试。")
            return content
    except (OpenAIError, IndexError, AttributeError, TypeError, ValueError) as exc:
        status = getattr(exc, "status_code", None) or "连接或响应异常"
        if status == 401:
            raise ModelUnavailable(
                "模型服务未通过身份验证（401）。请核对接口地址和密钥，可在侧栏「配置在线模型」临时更换密钥。"
            ) from None
        raise ModelUnavailable(f"模型调用失败（{status}），请检查接口、模型和密钥。") from None


def chat(cfg, question, history):
    return _complete(cfg, prompts.dialogue(question, history))


def independent_analysis(cfg, question, history):
    # 不把校验失败的答案或检索片段传入重试请求。
    return _complete(cfg, prompts.dialogue(question, history, system=prompts.INDEPENDENT))


def plan_or_answer(cfg, question, history):
    """仅在意图不明确且选有论文时调用。普通问题由这一次请求直接回答。"""
    raw = _complete(cfg, prompts.dialogue(question, history, system=prompts.PLAN), structured=True)
    try:
        obj = json.loads(raw)
        route = Intent(obj["intent"])
        if route == Intent.CHAT and obj["answer"].strip():
            return route, obj["answer"].strip()
        if route in (Intent.FACT, Intent.MIXED):
            return route, (obj.get("query") or "").strip()[:500]
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    # 格式错误时先检索，不能把原始 JSON 当作未经核实的答案展示。
    return Intent.MIXED, ""


def generate(cfg, question, history, sources, compare, *, mixed=False, feedback=""):
    return _complete(cfg, prompts.messages(question, history, sources, compare, mixed=mixed,
                                           feedback=feedback),
                     structured=True)


def generate_diagram(cfg, question, history, sources, compare, *, mixed=False,
                     previous_error=None, previous_text=None):
    """在首次缺图或图校验失败后，只针对流程图追加一次结构化请求。"""
    return _complete(
        cfg,
        prompts.diagram_retry_messages(
            question, history, sources, compare, mixed=mixed,
            previous_error=previous_error, previous_text=previous_text),
        structured=True)


def generate_full_answer(cfg, question, history, sources, compare, *, mixed=False,
                         previous_answer="", errors=None):
    """完整 answer + citations 映射 + 独立 diagram；上一稿与错误只随 user JSON 传入。"""
    return _complete(
        cfg,
        prompts.full_answer_messages(question, history, sources, compare, mixed=mixed,
                                     previous_answer=previous_answer, errors=errors),
        structured=True)


def generate_full_answer_diagram(cfg, question, history, sources, compare, *, mixed=False,
                                 previous_error=None, previous_answer=None):
    """在缺图或 diagram 校验失败后，只针对流程图追加一次结构化补图请求。"""
    return _complete(
        cfg,
        prompts.full_answer_diagram_messages(
            question, history, sources, compare, mixed=mixed,
            previous_error=previous_error, previous_answer=previous_answer),
        structured=True)
