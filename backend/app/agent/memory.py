"""Exact, bounded fields derived from completed turns, independent of model prose."""

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

# Only capture short declarations, never whole messages, instructions or arbitrary tool text.
_FIELD = re.compile(
    r"(?P<key>[\w-]{1,24}?)\s*(?:更正为|修改为|调整为|改为|改成|更新为|设为|叫|为|是|[:：=]|\s+)\s*"
    r"(?P<value>(?:[01]?[0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?|[\w+.,/-]{1,64}(?:\s*[年月日元块万%])?)"
)
_PREFIX = re.compile(r"^(?:请(?:务必)?|务必|记住|记下|记录|我的|当前的?|此后的?|这次的?|最新的?|新的?)+")
_LABEL = re.compile(
    r"(?:编号|代号|代码|单号|凭证|标识|名称|简称|名字|姓名|称呼|联系人|对接人|负责人|"
    r"日期|时间|期限|预算|余额|费用|金额|总额|单价|数量|地址|地点|位置|货架|库位|格式|偏好)$"
)
_SENSITIVE = re.compile(r"密码|口令|密钥|令牌|验证码|秘钥|api[_-]?key|password|secret|token|bearer|sk-", re.I)
_SERIES = re.compile(r"^([\w-]{1,24})[ \t]+([0-9]{1,24})(?=\s|[.、。:：]|$)", re.M)
_NO_MEMORY = re.compile(r"(?:无须|无需|不用|不必|不要)(?:记忆|记住|记录|保存)")
_SKIP_REST = re.compile(_NO_MEMORY.pattern + r"(?:以下|下列|后面|接下来|这段|这条消息|本条消息)")
MAX_FIELDS = 32


def _declarations(text: str) -> Iterable[tuple[str, str]]:
    if exclusion := _SKIP_REST.search(text):
        text = text[:exclusion.start()]
    # Preserve digit grouping in values such as 68,293.50.
    for clause in re.split(r"[，、。；;！!\n]|(?<=[？?])|(?<![0-9]),|,(?![0-9])", text):
        clause = clause.strip()
        if not clause or len(clause) > 110 or _SENSITIVE.search(clause) or _NO_MEMORY.search(clause):
            continue
        # A proposed value in a confirmation question must not overwrite a declaration.
        if clause.endswith(("？", "?", "吗", "么", "呢")):
            continue
        declaration = _PREFIX.sub("", clause)
        declaration = re.sub(r"从[^从]{1,24}?(?=改为|改成|调整为)", "", declaration)
        match = _FIELD.fullmatch(declaration)
        if not match:
            continue
        key, value = match.groups()
        if value.startswith(("什么", "多少", "哪", "谁", "几", "否")):
            continue
        if key == "名字" or (key == "我" and clause.startswith("我叫")):
            key = "姓名"
        if not (_LABEL.search(key) or clause.startswith(("记住", "请记住", "记下", "请记下"))):
            continue
        if key in ("项目对接人", "项目负责人", "项目联系人"):
            key = key.removeprefix("项目")
        yield key, value

    # A long numbered list needs two exact endpoints, not one fact for each line.
    series: dict[str, tuple[str, str]] = {}
    for match in _SERIES.finditer(text):
        label, number = match.groups()
        if _SENSITIVE.search(label) or (label not in series and len(series) >= 8):
            continue
        first, _ = series.get(label, (number, number))
        series[label] = first, number
    for label, (first, last) in series.items():
        if first != last and not _NO_MEMORY.search(text[:256]):
            yield f"{label}首条编号", first
            yield f"{label}末条编号", last


def remember(previous: Mapping[str, str], items: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Newest assignment wins. Model replies and failed or unpaired tools are not sources."""
    facts = dict(previous)

    def put(key: str, value: str) -> None:
        facts.pop(key, None)
        facts[key] = value
        if len(facts) > MAX_FIELDS:
            del facts[next(iter(facts))]

    calculator_id = None
    for item in items:
        if item.get("role") == "user":
            for key, value in _declarations(item["content"]):
                put(key, value)
        elif (item.get("type") == "function_call_output" and calculator_id
              and item.get("call_id") == calculator_id):
            calculator_id = None
            try:
                output = json.loads(item["output"])
                value = output["data"]["result"]
            except (KeyError, TypeError, ValueError):
                continue
            if (output.get("success") is True and not output.get("truncated")
                    and (type(value) is int or (type(value) is float and math.isfinite(value)))):
                put("上次计算结果", str(value))
        calculator_id = (item.get("call_id") if item.get("type") == "function_call"
                         and item.get("name") == "calculator" else None)
    return facts
