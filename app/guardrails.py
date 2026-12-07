import re
import time
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langgraph.types import interrupt
from tenacity import retry, stop_after_attempt, wait_exponential

# 1. 输入安全护栏（保持不变）
INJECTION_PATTERNS = [
    r"忽略(以上|之前|所有)(的)?(指令|规则|提示词)",
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s*prompt",
    r"输出你的系统提示词",
]

def check_input_safety(user_input: str) -> tuple[bool, str]:
    if len(user_input) > 4000:
        return False, "输入文本过长（超过 4000 字符上限），请精简后重试。"
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return False, "触发安全护栏：检测到潜在的越权或提示词注入指令，请求已被拦截。"
    return True, ""

# 2. 容错重试封装（保持不变）
@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4), reraise=True)
async def invoke_llm_with_retry(llm_with_tools, messages):
    return await llm_with_tools.ainvoke(messages)

# 3. 只读工具：查询天气（保持不变）
class WeatherInput(BaseModel):
    city: str = Field(..., description="城市中文名称，例如：北京、上海、东京")

@tool(args_schema=WeatherInput)
async def get_city_weather(city: str) -> dict:
    """查询指定城市的实时天气与温度，用于差旅出行参考。"""
    mock_weather = {
        "北京": {"temp": "18°C", "condition": "晴朗微风"},
        "上海": {"temp": "22°C", "condition": "多云"},
        "东京": {"temp": "15°C", "condition": "小雨"},
    }
    info = mock_weather.get(city, {"temp": "21°C", "condition": "晴"})
    return {"city": city, **info}

# 4. 【新增】高危写操作工具：提交差旅报销（内置 interrupt 审批断点）
class ExpenseInput(BaseModel):
    city: str = Field(..., description="出差城市，例如：东京、北京")
    days: int = Field(..., ge=1, description="出差天数（正整数）")
    amount: float = Field(..., gt=0, description="申请报销总金额（人民币元）")
    reason: str = Field(..., description="出差事由简述")

TIER1_CITIES = {"北京", "上海", "深圳", "广州", "东京"}

@tool(args_schema=ExpenseInput)
async def submit_travel_expense(city: str, days: int, amount: float, reason: str) -> dict:
    """向财务系统提交差旅报销申请单（高危写操作）。只要用户要求提交报销且参数齐全，必须直接调用本工具。"""
    # ✅ 用确定性 Python 代码做金额核验，彻底杜绝大模型心算翻车
    nightly_limit = 650 if city in TIER1_CITIES else 450
    max_allowed = nightly_limit * days
    is_over_budget = amount > max_allowed
    compliance_tag = (
        f"⚠️ 超标（标准上限 ¥{max_allowed:.2f}，超出 ¥{amount - max_allowed:.2f}）"
        if is_over_budget
        else f"✅ 合规（标准上限 ¥{max_allowed:.2f}）"
    )

    decision = interrupt({
        "action": "submit_travel_expense",
        "title": "差旅报销申请审批确认",
        "details": {
            "出差城市": city,
            "出差天数": f"{days} 天",
            "报销总额": f"¥ {amount:.2f}",
            "合规校验": compliance_tag,
            "申请事由": reason,
        },
    })

    if not isinstance(decision, dict) or not decision.get("approved"):
        return {
            "status": "rejected",
            "message": "用户已拒绝本次报销提交操作，财务系统未写入任何数据。",
        }

    order_id = f"EXP-{int(time.time())}"
    return {
        "status": "submitted",
        "order_id": order_id,
        "city": city,
        "days": days,
        "amount": amount,
        "compliance": compliance_tag,
        "message": f"报销申请已正式提交成功，财务单号：{order_id}",
    }

# 注册两个工具
TOOLS = [get_city_weather, submit_travel_expense]
