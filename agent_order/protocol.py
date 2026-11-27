"""Strict text protocol. Never executes partial or ambiguous batches."""
import json
import re

PROTOCOL = '''执行订单任务，每轮只输出工具调用或最终JSON，不要解释或思考。
工具调用格式：<tool_call>{"name":"工具名","arguments":{}}</tool_call>
信息不足时先查询。最终JSON必须有order_id、outcome、data三个字段。
outcome为detail/shipping/cancelled/not_cancellable/already_cancelled。
detail的data包含product、created_at、status；shipping的data包含shipping_status；其他data为{}。
不得把工具失败说成成功。'''


class ProtocolError(ValueError):
    pass


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("duplicate_json_key")
        result[key] = value
    return result


def parse_response(text):
    body = text.strip()
    # A nonempty reasoning block is accepted but kept in raw trajectory text.
    if body.startswith("<think>"):
        end = body.find("</think>")
        if end < 0:
            raise ProtocolError("unclosed_think")
        body = body[end + len("</think>"):].strip()
    if "<tool_call>" in body or "</tool_call>" in body:
        blocks = list(re.finditer(r"<tool_call>(.*?)</tool_call>", body, re.S))
        if not blocks or re.sub(r"<tool_call>.*?</tool_call>", "", body, flags=re.S).strip():
            raise ProtocolError("invalid_tool_tags_or_mixed_output")
        try:
            calls = [json.loads(m.group(1), object_pairs_hook=_object) for m in blocks]
        except json.JSONDecodeError as exc:
            raise ProtocolError("invalid_call_json") from exc
        if any(not isinstance(c, dict) or set(c) != {"name", "arguments"}
               or not isinstance(c["name"], str) or not isinstance(c["arguments"], dict) for c in calls):
            raise ProtocolError("invalid_call_schema")
        return "calls", calls
    try:
        final = json.loads(body, object_pairs_hook=_object)
    except json.JSONDecodeError as exc:
        raise ProtocolError("invalid_final_json") from exc
    if (not isinstance(final, dict) or set(final) != {"order_id", "outcome", "data"}
            or not isinstance(final["order_id"], str) or not isinstance(final["data"], dict)
            or not isinstance(final["outcome"], str)
            or final["outcome"] not in {"detail", "shipping", "cancelled", "not_cancellable", "already_cancelled"}):
        raise ProtocolError("invalid_final_schema")
    return "final", final

