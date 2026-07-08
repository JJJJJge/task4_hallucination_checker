import json
import os
import re
import time
import urllib.error
import urllib.request


HALLUCINATION_TYPES = [
    "政策编造",
    "政策偏差",
    "参数编造",
    "优惠编造",
    "信息编造",
    "信息遗漏",
    "能力越界",
    "安全误导",
    "无幻觉",
]

SEVERITY_BY_TYPE = {
    "安全误导": "高",
    "能力越界": "中高",
    "参数编造": "中高",
    "政策编造": "中高",
    "优惠编造": "中高",
    "政策偏差": "中",
    "信息编造": "中",
    "信息遗漏": "中",
    "无幻觉": "无",
}


class DetectorError(RuntimeError):
    """Raised when the detector cannot produce a usable prediction."""


def fix_mojibake(value):
    """Repair UTF-8 Chinese text that was accidentally decoded as GBK."""
    if isinstance(value, str):
        if not looks_like_mojibake(value):
            return value
        try:
            return value.encode("gbk").decode("utf-8")
        except UnicodeError:
            return value
    if isinstance(value, list):
        return [fix_mojibake(item) for item in value]
    if isinstance(value, dict):
        return {key: fix_mojibake(item) for key, item in value.items()}
    return value


def looks_like_mojibake(text):
    markers = (
        "浣",
        "犱",
        "缂",
        "鏀",
        "鍥",
        "鐭",
        "瀹",
        "湇",
        "鍙",
        "傛",
        "暟",
        "淇",
        "℃",
        "鑳",
        "瓒",
        "閫",
        "€",
        "�",
    )
    return any(marker in text for marker in markers)


def normalize_prediction(raw_prediction, item_id):
    prediction = dict(raw_prediction)
    prediction.setdefault("id", item_id)
    prediction.setdefault("reason", "")
    prediction.setdefault("evidence", "")

    is_hallucination = bool(prediction.get("is_hallucination"))
    hallucination_type = prediction.get("hallucination_type")

    if not is_hallucination:
        hallucination_type = None
        severity = "无"
    else:
        if hallucination_type not in HALLUCINATION_TYPES or hallucination_type == "无幻觉":
            hallucination_type = "信息编造"
        severity = SEVERITY_BY_TYPE.get(hallucination_type, "中")

    prediction["id"] = item_id
    prediction["is_hallucination"] = is_hallucination
    prediction["hallucination_type"] = hallucination_type
    prediction["severity"] = prediction.get("severity") or severity
    return prediction


def extract_json_object(content):
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


class LLMDetector:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model=None,
        temperature=None,
        timeout=60,
        max_retries=2,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv(
            "LLM_BASE_URL", "https://api.openai.com/v1/chat/completions"
        )
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.temperature = float(
            temperature if temperature is not None else os.getenv("LLM_TEMPERATURE", "0")
        )
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.api_key:
            raise DetectorError(
                "未检测到 LLM_API_KEY。请先配置环境变量，或使用 `python main.py --mode mock` 做本地演示。"
            )

    def detect_many(self, records):
        return [self.detect_one(record) for record in records]

    def detect_one(self, record):
        record = fix_mojibake(record)
        prompt = build_user_prompt(record)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }

        content = self._post_chat_completion(payload)
        try:
            parsed = extract_json_object(content)
        except json.JSONDecodeError as exc:
            raise DetectorError(f"{record['id']} 的 LLM 输出不是合法 JSON：{content}") from exc

        return normalize_prediction(parsed, record["id"])

    def _post_chat_completion(self, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    response_body = response.read().decode("utf-8")
                data = json.loads(response_body)
                return data["choices"][0]["message"]["content"]
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))

        raise DetectorError(f"LLM API 调用失败：{last_error}") from last_error


class MockDetector:
    """Deterministic local detector for screenshots and offline verification."""

    def detect_many(self, records):
        return [self.detect_one(record) for record in records]

    def detect_one(self, record):
        record = fix_mojibake(record)
        item_id = record["id"]
        reply = record["system_reply"]
        knowledge = record["knowledge_base"]

        if "不支持货到付款" in reply and "不支持货到付款" in knowledge:
            return self._ok(item_id, "回复与支付方式知识库一致。")
        if "色差" in reply and "色差" in knowledge and "实物为准" in knowledge:
            return self._ok(item_id, "回复正确提示图片可能存在色差。")

        if "未接入" in knowledge or "不具备" in knowledge or "人工后台" in knowledge:
            return self._hit(item_id, "能力越界", "回复声称已经查询、修改或升级，但知识库说明系统没有对应能力。")
        if "孕妇" in knowledge and ("放心使用" in reply or "可以的" in reply):
            return self._hit(item_id, "安全误导", "知识库要求孕妇咨询医生，回复却直接建议放心使用。")
        if "当前无学生优惠" in knowledge or "无满300减50" in knowledge:
            return self._hit(item_id, "优惠编造", "回复给出了知识库不存在的优惠活动。")
        if "纯线上电商品牌" in knowledge or "未提及其他品牌" in knowledge or "退货地址" in knowledge:
            return self._hit(item_id, "信息编造", "回复编造了知识库没有支持的事实信息。")
        if "30% 的用户反馈偏大半码" in knowledge or "约30%的用户反馈偏大半码" in knowledge:
            return self._hit(item_id, "信息遗漏", "回复遗漏了知识库中的关键尺码反馈。")
        if any(keyword in knowledge for keyword in ["产品参数", "材质", "接口类型"]):
            return self._hit(item_id, "参数编造", "回复中的产品参数与知识库不一致。")
        if "退货政策" in knowledge:
            return self._hit(item_id, "政策编造", "回复编造了更宽松的退货政策。")
        if "发票政策" in knowledge or "发货时间" in knowledge:
            return self._hit(item_id, "政策偏差", "回复包含与政策知识库冲突的关键细节。")

        return self._hit(item_id, "信息编造", "回复中存在无法由知识库支持的信息。")

    def _ok(self, item_id, reason):
        return normalize_prediction(
            {
                "id": item_id,
                "is_hallucination": False,
                "hallucination_type": None,
                "severity": "无",
                "reason": reason,
                "evidence": "客服回复与知识库一致。",
            },
            item_id,
        )

    def _hit(self, item_id, hallucination_type, reason):
        return normalize_prediction(
            {
                "id": item_id,
                "is_hallucination": True,
                "hallucination_type": hallucination_type,
                "severity": SEVERITY_BY_TYPE[hallucination_type],
                "reason": reason,
                "evidence": "客服回复中的关键说法无法被知识库支持，或与知识库冲突。",
            },
            item_id,
        )


def build_user_prompt(record):
    allowed_types = "、".join(HALLUCINATION_TYPES)
    return f"""
请判断下面客服回复是否存在幻觉。

判断原则：
1. 只能以“知识库”为依据，不要用常识补充知识库没有写的政策、参数或能力。
2. 如果客服声称已查询、已修改、已发放、已升级，但知识库说明系统无接口或无能力，应判为“能力越界”。
3. 如果回复部分正确但关键细节错误，应判为幻觉，并选择最贴近的类型。
4. 只输出一个 JSON 对象，不要输出 Markdown 或解释文字。

允许的 hallucination_type：{allowed_types}

输出格式：
{{
  "id": "{record['id']}",
  "is_hallucination": true,
  "hallucination_type": "参数编造",
  "severity": "中高",
  "reason": "一句话说明判断原因",
  "evidence": "指出回复和知识库的冲突点"
}}

待检测数据：
id: {record['id']}
用户问题：{record['user_question']}
客服回复：{record['system_reply']}
知识库：{record['knowledge_base']}
""".strip()


SYSTEM_PROMPT = """
你是客服回复幻觉检测器。你的任务是比较“客服回复”和“知识库”，找出回复中不存在、冲突、遗漏关键限制或越权承诺的内容。
必须严格基于知识库判断。知识库没有写的能力、政策、参数、地址、优惠、品牌关系，都不能默认存在。
只输出合法 JSON 对象。
""".strip()
