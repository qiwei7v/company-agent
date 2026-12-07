from typing import Annotated, TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage, AIMessage, trim_messages
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from app.config import settings
from app.guardrails import check_input_safety, invoke_llm_with_retry, TOOLS
from app.rag import search_knowledge_base

# 1. 定义工作流全局状态结构
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    blocked_reason: str
    citations: list[dict]
    rag_done: bool

# 初始化聊天大模型并绑定工具
base_llm = ChatOpenAI(
    api_key=settings.LLM_API_KEY,
    base_url=settings.LLM_BASE_URL,
    model=settings.LLM_MODEL,
    temperature=0.2,
    timeout=20.0,
)
llm_with_tools = base_llm.bind_tools(TOOLS)

# 2. 安全滑动窗口裁剪：保留 SystemMessage，且绝不拆散 tool_calls 与 tool 结果配对
def get_trimmed_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    return trim_messages(
        messages,
        max_tokens=settings.MAX_HISTORY_TOKENS,
        strategy="last",
        token_counter=len,  # 轻量字符/消息计数（生产可用 tiktoken 精确计算）
        include_system=True,
        allow_partial=False,
        start_on="human",   # 确保裁剪后的首条非系统消息是用户输入，防止孤立的 tool 消息导致 API 报错
    )

# --- 工作流节点定义 ---

async def guardrail_node(state: AgentState) -> dict:
    """节点 1：前置输入安全护栏审查"""
    last_msg = state["messages"][-1].content
    is_safe, reason = check_input_safety(str(last_msg))
    if not is_safe:
        return {
            "blocked_reason": reason,
            "messages": [AIMessage(content=f"🛡️ {reason}")]
        }
    return {"blocked_reason": "", "rag_done": False, "citations": []}

async def retrieve_node(state: AgentState) -> dict:
    """节点 2：本地 ChromaDB 知识库检索"""
    user_query = str(state["messages"][-1].content)
    try:
        citations = await search_knowledge_base(user_query, top_k=3)
    except Exception as e:
        # RAG 异常降级：不中断主流程，仅记录空引用
        print(f"[RAG 降级警告] 检索失败: {e}")
        citations = []
    return {"citations": citations, "rag_done": True}

async def agent_node(state: AgentState) -> dict:
    """节点 3：核心推理节点（融合上下文记忆 + 检索证据 + 工具决策）"""
    # 组装带引用证据的系统提示词
    evidence_text = ""
    if state.get("citations"):
        formatted = "\n".join(
            [f"[{c['ref_id']}] 来源《{c['source']}》: {c['snippet']}" for c in state["citations"]]
        )
        evidence_text = (
            "\n\n以下是检索到的内部知识库参考片段，回答时请优先依据这些事实，"
            "并在句末用 [1]、[2] 标注引用来源编号：\n" + formatted
        )

        sys_prompt = SystemMessage(
        content="你是一个严谨的企业智能助手。遇到差旅规范、公司制度等问题请依据检索证据回答；"
                "遇到实时天气问题请调用天气工具；"
                "当用户要求提交差旅报销申请且已提供城市、天数、金额、事由时，请**直接调用** submit_travel_expense 工具发起人工审批，"
                "不要自己心算拒绝，合规校验和最终决定会由工具和审批人完成；"
                "若缺乏事实依据请诚实说明，严禁编造。" + evidence_text
    )



    # 执行上下文窗口裁剪
    history = get_trimmed_messages(state["messages"])
    non_sys_history = [m for m in history if not isinstance(m, SystemMessage)]
    prompt_messages = [sys_prompt] + non_sys_history

    try:
        response = await invoke_llm_with_retry(llm_with_tools, prompt_messages)
        return {"messages": [response]}
    except Exception as e:
        return {"messages": [AIMessage(content=f"⚠️ 模型服务暂时繁忙，已触发容错降级（错误详情：{str(e)}）")]}

# 工具执行节点（内置错误捕获）
tool_node = ToolNode(TOOLS, handle_tool_errors=True)

# --- 条件路由边 ---

def route_after_guardrail(state: AgentState) -> Literal["retrieve", "__end__"]:
    if state.get("blocked_reason"):
        return END
    return "retrieve"

def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# 3. 编译有向循环工作流图并挂载会话记忆 Checkpointer
workflow = StateGraph(AgentState)
workflow.add_node("guardrail", guardrail_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "guardrail")
workflow.add_conditional_edges("guardrail", route_after_guardrail)
workflow.add_edge("retrieve", "agent")
workflow.add_conditional_edges("agent", route_after_agent)
workflow.add_edge("tools", "agent")  # 工具执行完回到 agent 继续推理（形成 ReAct 闭环）

memory_saver = MemorySaver()
agent_app = workflow.compile(checkpointer=memory_saver)