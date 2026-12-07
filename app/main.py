import json
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.rag import ingest_local_docs
from app.graph import agent_app

@asynccontextmanager
async def lifespan(app: FastAPI):
    count = await ingest_local_docs()
    print(f"✅ 本地知识库初始化完成，已加载 {count} 个文本分块")
    yield

app = FastAPI(title="FastAPI + LangGraph 本地全功能 Agent（支持 HITL 审批）", lifespan=lifespan)

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1)

class ResumeRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    approved: bool

NODE_LABELS = {
    "guardrail": "🛡️ 正在执行安全护栏审查...",
    "retrieve": "📚 正在检索本地知识库...",
    "agent": "🧠 正在结合上下文进行推理...",
    "tools": "⚙️ 正在调用外部工具...",
}

async def sse_event_generator(session_id: str, graph_input):
    """统一消费 LangGraph 事件流，支持首次对话与审批恢复两种模式"""
    config = {"configurable": {"thread_id": session_id}}

    try:
        async for event in agent_app.astream_events(graph_input, config=config, version="v2"):
            if not isinstance(event, dict):
                continue

            kind = event.get("event", "")
            metadata = event.get("metadata")
            node_name = metadata.get("langgraph_node", "") if isinstance(metadata, dict) else ""

            data = event.get("data")
            output = data.get("output") if isinstance(data, dict) else None

            # 1) 推送节点进度
            if kind == "on_chain_start" and node_name in NODE_LABELS:
                payload = {"type": "status", "node": node_name, "text": NODE_LABELS[node_name]}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 2) 推送检索引用卡片
            elif kind == "on_chain_end" and node_name == "retrieve" and isinstance(output, dict):
                citations = output.get("citations", [])
                if citations:
                    payload = {"type": "citations", "items": citations}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 3) 护栏拦截提示
            elif kind == "on_chain_end" and node_name == "guardrail" and isinstance(output, dict):
                if output.get("blocked_reason"):
                    payload = {"type": "delta", "content": f"🛡️ {output['blocked_reason']}"}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 4) 大模型流式吐字
            elif kind == "on_chat_model_stream" and node_name == "agent" and isinstance(data, dict):
                chunk = data.get("chunk")
                if chunk and getattr(chunk, "content", None) and not getattr(chunk, "tool_call_chunks", None):
                    payload = {"type": "delta", "content": chunk.content}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        # 5) 【核心新增】流结束后检查当前会话是否因 interrupt() 而暂停挂起
        snapshot = await agent_app.aget_state(config)
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                for intr in task.interrupts:
                    payload = {"type": "approval_required", "payload": intr.value}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    except Exception as e:
        import traceback
        traceback.print_exc()
        err_payload = {"type": "error", "message": f"服务执行异常: {str(e)}"}
        yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"

@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    input_state = {"messages": [HumanMessage(content=req.message)]}
    return StreamingResponse(
        sse_event_generator(req.session_id, input_state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )

@app.post("/api/chat/resume")
async def resume_stream(req: ResumeRequest):
    """接收前端审批结果，通过 Command(resume=...) 唤醒被 interrupt 暂停的工作流"""
    resume_command = Command(resume={"approved": req.approved})
    return StreamingResponse(
        sse_event_generator(req.session_id, resume_command),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )

@app.post("/api/ingest")
async def reingest_docs():
    count = await ingest_local_docs()
    return {"status": "ok", "chunks_indexed": count}

# 内置前端界面：新增动态审批卡片（Generative UI）渲染与恢复流式读取
HTML_UI = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>FastAPI + LangGraph HITL Agent</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, sans-serif; background: #f1f5f9; height: 100vh; display: flex; justify-content: center; align-items: center; }
    .app { width: 100%; max-width: 820px; height: 92vh; background: #fff; border-radius: 16px; box-shadow: 0 12px 30px rgba(0,0,0,0.08); display: flex; flex-direction: column; overflow: hidden; }
    .header { padding: 16px 24px; background: #0f172a; color: #fff; display: flex; justify-content: space-between; align-items: center; }
    .header span { font-size: 12px; color: #94a3b8; }
    .chat-box { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
    .msg { max-width: 85%; display: flex; flex-direction: column; gap: 8px; }
    .msg.user { align-self: flex-end; }
    .msg.bot { align-self: flex-start; }
    .bubble { padding: 12px 16px; border-radius: 12px; font-size: 14px; line-height: 1.65; white-space: pre-wrap; }
    .bubble:empty { display: none; }
    .user .bubble { background: #2563eb; color: #fff; }
    .bot .bubble { background: #f8fafc; border: 1px solid #e2e8f0; color: #1e293b; }
    .status-bar { font-size: 12px; color: #0284c7; background: #f0f9ff; padding: 4px 10px; border-radius: 6px; width: fit-content; }
    .citations { display: flex; flex-wrap: wrap; gap: 8px; }
    .cite-card { font-size: 12px; background: #fefce8; border: 1px solid #fef08a; color: #854d0e; padding: 6px 10px; border-radius: 8px; }

    /* 动态生成的审批卡片样式 */
    .approval-card { background: #fff; border: 1.5px solid #f59e0b; border-radius: 12px; padding: 14px 16px; box-shadow: 0 4px 12px rgba(245, 158, 11, 0.12); min-width: 320px; }
    .approval-title { font-size: 14px; font-weight: 600; color: #b45309; margin-bottom: 10px; display: flex; align-items: center; gap: 6px; }
    .approval-grid { display: grid; grid-template-columns: 80px 1fr; gap: 6px 10px; font-size: 13px; color: #334155; margin-bottom: 14px; background: #fffbeb; padding: 10px; border-radius: 8px; }
    .approval-key { color: #64748b; }
    .approval-actions { display: flex; gap: 10px; }
    .btn-approve { flex: 1; padding: 8px 14px; background: #16a34a; color: #fff; border: none; border-radius: 8px; font-size: 13px; font-weight: 500; cursor: pointer; }
    .btn-approve:hover { background: #15803d; }
    .btn-reject { flex: 1; padding: 8px 14px; background: #ef4444; color: #fff; border: none; border-radius: 8px; font-size: 13px; font-weight: 500; cursor: pointer; }
    .btn-reject:hover { background: #dc2626; }
    .btn-approve:disabled, .btn-reject:disabled { opacity: 0.5; cursor: not-allowed; }
    .approval-result { font-size: 12px; font-weight: 600; padding: 4px 8px; border-radius: 6px; width: fit-content; margin-top: 8px; }

    .input-bar { padding: 16px; border-top: 1px solid #e2e8f0; display: flex; gap: 10px; }
    input { flex: 1; padding: 12px; border: 1px solid #cbd5e1; border-radius: 10px; outline: none; font-size: 14px; }
    button#btn { padding: 0 22px; background: #2563eb; color: #fff; border: none; border-radius: 10px; cursor: pointer; font-weight: 500; }
    button#btn:disabled { background: #93c5fd; }
  </style>
</head>
<body>
  <div class="app">
    <div class="header">
      <div><strong>🚀 FastAPI + LangGraph HITL Agent</strong></div>
      <span>工作流 · RAG · 安全护栏 · 人工审批断点</span>
    </div>
    <div class="chat-box" id="chatBox">
      <div class="msg bot"><div class="bubble">你好！你可以直接测试人工审批断点：\n👉 输入：「帮我提交一份去东京出差 2 天的差旅报销，住宿总金额 1200 元，事由是客户技术交流」</div></div>
    </div>
    <form class="input-bar" onsubmit="send(event)">
      <input id="inp" placeholder="输入你的问题或报销请求..." autocomplete="off" />
      <button id="btn" type="submit">发送</button>
    </form>
  </div>
  <script>
    const sessionId = "sess_" + Math.random().toString(36).slice(2);
    const chatBox = document.getElementById("chatBox");
    const inp = document.getElementById("inp");
    const btn = document.getElementById("btn");

    // 通用 SSE 流消费函数（供首次对话与审批恢复共用）
    async function consumeSSE(url, payload, ui) {
      let pausedForApproval = false;

      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\\n\\n");
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6);
          if (raw === "[DONE]") {
            ui.statusEl.textContent = pausedForApproval ? "⏸️ 工作流已挂起，等待人工审批" : "✅ 执行完成";
            continue;
          }
          const evt = JSON.parse(raw);
          if (evt.type === "status") {
            ui.statusEl.textContent = evt.text;
          } else if (evt.type === "citations") {
            evt.items.forEach(c => {
              const card = document.createElement("div");
              card.className = "cite-card";
              card.textContent = `[${c.ref_id}] ${c.source} (相关度 ${c.score}): ${c.snippet.slice(0, 45)}...`;
              ui.citeEl.appendChild(card);
            });
          } else if (evt.type === "approval_required") {
            pausedForApproval = true;
            renderApprovalCard(evt.payload, ui);
          } else if (evt.type === "delta") {
            ui.bubbleEl.textContent += evt.content;
          } else if (evt.type === "error") {
            ui.bubbleEl.textContent += "\\n❌ " + evt.message;
          }
          chatBox.scrollTop = chatBox.scrollHeight;
        }
      }
    }

    // 动态渲染交互式审批卡片（Generative UI）
    function renderApprovalCard(info, ui) {
      const card = document.createElement("div");
      card.className = "approval-card";

      const title = document.createElement("div");
      title.className = "approval-title";
      title.textContent = "⚠️ " + (info.title || "高危操作审批确认");
      card.appendChild(title);

      const grid = document.createElement("div");
      grid.className = "approval-grid";
      Object.entries(info.details || {}).forEach(([k, v]) => {
        const kEl = document.createElement("div");
        kEl.className = "approval-key";
        kEl.textContent = k;
        const vEl = document.createElement("div");
        vEl.textContent = v;
        grid.append(kEl, vEl);
      });
      card.appendChild(grid);

      const actions = document.createElement("div");
      actions.className = "approval-actions";

      const approveBtn = document.createElement("button");
      approveBtn.className = "btn-approve";
      approveBtn.type = "button";
      approveBtn.textContent = "✅ 批准提交";

      const rejectBtn = document.createElement("button");
      rejectBtn.className = "btn-reject";
      rejectBtn.type = "button";
      rejectBtn.textContent = "❌ 拒绝操作";

      const submitDecision = async (approved) => {
        approveBtn.disabled = true;
        rejectBtn.disabled = true;
        const badge = document.createElement("div");
        badge.className = "approval-result";
        badge.style.background = approved ? "#dcfce7" : "#fee2e2";
        badge.style.color = approved ? "#166534" : "#991b1b";
        badge.textContent = approved ? "已批准 · 正在恢复工作流..." : "已拒绝 · 正在通知 Agent...";
        card.appendChild(badge);

        inp.disabled = true; btn.disabled = true;
        try {
          await consumeSSE("/api/chat/resume", { session_id: sessionId, approved }, ui);
        } catch (err) {
          ui.bubbleEl.textContent += "\\n❌ 恢复执行失败: " + err.message;
        } finally {
          inp.disabled = false; btn.disabled = false; inp.focus();
        }
      };

      approveBtn.onclick = () => submitDecision(true);
      rejectBtn.onclick = () => submitDecision(false);

      actions.append(approveBtn, rejectBtn);
      card.appendChild(actions);
      ui.cardSlot.appendChild(card);
    }

    async function send(e) {
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return;
      inp.value = ""; inp.disabled = true; btn.disabled = true;

      const uDiv = document.createElement("div");
      uDiv.className = "msg user";
      uDiv.innerHTML = `<div class="bubble"></div>`;
      uDiv.querySelector(".bubble").textContent = text;
      chatBox.appendChild(uDiv);

      const bDiv = document.createElement("div");
      bDiv.className = "msg bot";
      const statusEl = document.createElement("div");
      statusEl.className = "status-bar";
      statusEl.textContent = "⏳ 连接工作流中...";
      const citeEl = document.createElement("div");
      citeEl.className = "citations";
      const cardSlot = document.createElement("div");
      const bubbleEl = document.createElement("div");
      bubbleEl.className = "bubble";
      bDiv.append(statusEl, citeEl, cardSlot, bubbleEl);
      chatBox.appendChild(bDiv);
      chatBox.scrollTop = chatBox.scrollHeight;

      try {
        await consumeSSE("/api/chat", { session_id: sessionId, message: text }, { statusEl, citeEl, cardSlot, bubbleEl });
      } catch (err) {
        bubbleEl.textContent = "❌ 网络异常: " + err.message;
      } finally {
        inp.disabled = false; btn.disabled = false; inp.focus();
      }
    }
  </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_UI
