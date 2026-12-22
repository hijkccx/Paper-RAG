"""离线替代评测。导出本地证据给回答智能体，并通过应用的引用校验回放其回答。"""
import argparse
import json

from evaluation.agent_run import BASE, read
from src import prompts
from src.citation import REFUSAL, NO_PAPER
from src.intent import classify, Intent
from src.rag_pipeline import _generate
from config import Settings


def review(holdout=False, replay=False):
    label = "_holdout" if holdout else ""
    suite = read(BASE / ("sealed.json" if holdout else "questions.json"))
    history = {}
    for case in suite:
        key = case["id"]
        name = key + ".json"
        record = read(BASE / ("offline" + label) / name)
        assert not record["online"] and record["question"] == case["question"]
        question, hits = case["question"], record["hits"]
        previous = history.setdefault(case["thread"], [])
        intent = classify(question, previous, selected=case["scope"] != "none",
                          strict=case["strict"], compare=case["compare"])
        if intent == Intent.AUTO:
            raise ValueError(f"{key} 需要额外意图识别，无法直接离线模拟。")
        mixed = intent == Intent.MIXED
        if not replay:
            messages = (prompts.dialogue(question, previous) if intent == Intent.CHAT else
                        prompts.messages(question, previous, hits, case["compare"], mixed=mixed))
            packet = {"system": messages[0]["content"],
                      "user": question if intent == Intent.CHAT else json.loads(messages[-1]["content"])}
            if previous:
                packet["previous"] = previous
            previous.append({"role": "user", "content": question})
            output = BASE / "packets"
            obj = packet
        else:
            raw = read(BASE / "drafts" / name)
            if intent == Intent.CHAT:
                result = dict(mode="普通对话 · 回答智能体", answer=raw["answer"], sources=[])
            else:
                # 严禁在混合分析校验失败时联网请求补答。
                from unittest.mock import patch
                with patch("src.llm_client.independent_analysis", return_value=""):
                    result = _generate(Settings(model="回答智能体"), question, previous, hits,
                                       case["compare"], mixed, REFUSAL if hits else NO_PAPER,
                                       lambda *a, **kw: json.dumps(raw, ensure_ascii=False))
            previous.extend([{"role": "user", "content": question},
                             {"role": "assistant", "content": result["answer"]}])
            output = BASE / ("substitute" + label)
            obj = {**record, **result, "outputs": [raw], "generated_by": "回答智能体"}
            obj["retrieval_seconds"] = obj.pop("seconds")
        output.mkdir(parents=True, exist_ok=True)
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(key, obj.get("mode", "导出完成"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--replay", action="store_true")
    review(**vars(parser.parse_args()))
