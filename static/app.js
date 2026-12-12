/* 智维 AI 前端逻辑：无框架、无 CDN，直接与 FastAPI 交互。 */
(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const chat = $("#chat");
  const welcome = $("#welcome");
  const input = $("#input");
  const composer = $("#composer");
  const sendBtn = $("#sendBtn");
  const sidebar = $("#sidebar");

  const state = {
    threadId: localStorage.getItem("zhiwei_thread_id") || uid(),
    userId: "demo-user",
    busy: false,
    llmConfigured: false,
    warnedNoKey: false,
  };
  localStorage.setItem("zhiwei_thread_id", state.threadId);

  // ============================================================
  // 工具函数
  // ============================================================
  function uid() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return `sess-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function mdToHtml(text) {
    const codeBlocks = [];
    let html = escapeHtml(text || "");
    html = html.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, _lang, code) => {
      codeBlocks.push(code.replace(/\n$/, ""));
      return `\u0000CODE${codeBlocks.length - 1}\u0000`;
    });
    html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/^###?\s+(.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^[-*]\s+(.+)$/gm, "• $1");
    html = html.replace(/\n/g, "<br />");
    html = html.replace(/\u0000CODE(\d+)\u0000/g, (_, index) => {
      return `<pre><code>${codeBlocks[Number(index)]}</code></pre>`;
    });
    return html;
  }

  function shortId(value) {
    return value.length > 12 ? `${value.slice(0, 8)}…${value.slice(-4)}` : value;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      chat.scrollTop = chat.scrollHeight;
    });
  }

  function setBusy(busy) {
    state.busy = busy;
    sendBtn.disabled = busy;
    sendBtn.textContent = busy ? "诊断中…" : "发送 ↵";
  }

  function showToast(message, isError = false) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.toggle("error", isError);
    toast.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => toast.classList.remove("show"), 4200);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }
    if (!response.ok) {
      const detail = data && data.detail ? data.detail : `请求失败（HTTP ${response.status}）`;
      throw new Error(detail);
    }
    return data;
  }

  function hideWelcome() {
    welcome.classList.add("hidden");
  }

  function showWelcome() {
    welcome.classList.remove("hidden");
  }

  function updateThreadLabel() {
    $("#threadLabel").textContent = `session · ${shortId(state.threadId)}`;
    localStorage.setItem("zhiwei_thread_id", state.threadId);
  }

  // ============================================================
  // 初始化
  // ============================================================
  async function init() {
    updateThreadLabel();
    bindEvents();
    await Promise.allSettled([loadHealth(), loadEquipment()]);
    await loadHistory();
    autoResize();
  }

  function bindEvents() {
    composer.addEventListener("submit", (event) => {
      event.preventDefault();
      sendMessage(input.value);
    });

    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage(input.value);
      }
    });
    input.addEventListener("input", autoResize);

    $$(".suggestion").forEach((button) => {
      button.addEventListener("click", () => {
        const prompt = button.dataset.prompt || "";
        input.value = prompt;
        autoResize();
        sendMessage(prompt);
      });
    });

    $("#newChat").addEventListener("click", () => {
      state.threadId = uid();
      updateThreadLabel();
      $$(".message", chat).forEach((node) => node.remove());
      showWelcome();
      input.value = "";
      autoResize();
      input.focus();
      closeSidebar();
    });

    $("#menuBtn").addEventListener("click", () => sidebar.classList.toggle("open"));
    document.addEventListener("click", (event) => {
      if (
        window.innerWidth <= 820 &&
        sidebar.classList.contains("open") &&
        !sidebar.contains(event.target) &&
        event.target !== $("#menuBtn")
      ) {
        closeSidebar();
      }
    });

    $("#uploadBtn").addEventListener("click", () => $("#uploadModal").classList.remove("hidden"));
    $("#uploadCancel").addEventListener("click", () => $("#uploadModal").classList.add("hidden"));
    $("#uploadModal").addEventListener("click", (event) => {
      if (event.target === $("#uploadModal")) $("#uploadModal").classList.add("hidden");
    });
    $("#uploadSubmit").addEventListener("click", uploadKnowledge);
  }

  function autoResize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  }

  function closeSidebar() {
    sidebar.classList.remove("open");
  }

  // ============================================================
  // 健康检查 / 设备 / 知识库
  // ============================================================
  async function loadHealth() {
    try {
      const data = await api("/api/health");
      state.llmConfigured = Boolean(data.llm && data.llm.configured);
      const dot = $("#llmDot");
      dot.className = `dot ${state.llmConfigured ? "ok" : "err"}`;
      $("#llmStatus").textContent = state.llmConfigured
        ? "模型已配置 · 服务在线"
        : "未配置 LLM_API_KEY";
      $("#modelName").textContent = `${data.llm.model} · ${data.llm.base_url || "default"}`;

      const kb = data.knowledge || {};
      $("#kbChunks").textContent = kb.chunks ?? "--";
      $("#kbDocs").textContent = kb.documents ?? "--";
      $("#kbChip").textContent = `${kb.chunks ?? 0} 个分块 · ${kb.embedding_provider || "RAG"}`;
      $("#kbBar").style.width = `${Math.min(100, Math.max(5, (kb.chunks || 0) / 60 * 100))}%`;
      $("#kbSources").textContent = (kb.sources || []).slice(0, 2).join(" · ") || "Chroma 持久化向量库";

      if (!state.llmConfigured && !state.warnedNoKey) {
        state.warnedNoKey = true;
        showToast("尚未配置 LLM_API_KEY：可浏览界面，但对话会返回 503。", true);
      }
    } catch (error) {
      $("#llmDot").className = "dot err";
      $("#llmStatus").textContent = "服务不可用";
      $("#modelName").textContent = String(error.message || error);
    }
  }

  async function loadEquipment() {
    try {
      const data = await api("/api/equipment");
      const items = data.items || [];
      $("#equipmentCount").textContent = items.length;
      const list = $("#equipmentList");
      list.innerHTML = "";
      items.forEach((item) => {
        const level = item.overall_level || "normal";
        const card = document.createElement("button");
        card.type = "button";
        card.className = `equipment-card ${level === "normal" ? "" : level}`;
        card.innerHTML = `
          <div class="eq-top">
            <span class="level-dot ${level === "normal" ? "" : level}"></span>
            <span class="eq-id">${escapeHtml(item.id)}</span>
            <span class="eq-name">${escapeHtml(item.name)}</span>
          </div>
          <div class="eq-meta">
            <span>${escapeHtml(item.status)} · ${escapeHtml(item.type)}</span>
            <strong>${item.abnormal_count || 0} 项异常</strong>
          </div>
        `;
        card.addEventListener("click", () => {
          input.value = `请诊断 ${item.id}（${item.name}）的当前状态，说明异常项、可能原因和处置建议。`;
          autoResize();
          input.focus();
          closeSidebar();
        });
        list.appendChild(card);
      });
    } catch (error) {
      $("#equipmentList").innerHTML = `<div class="equipment-card">设备数据加载失败</div>`;
      console.error(error);
    }
  }

  async function loadHistory() {
    if (!state.llmConfigured) {
      showWelcome();
      return;
    }
    try {
      const data = await api(`/api/threads/${encodeURIComponent(state.threadId)}`);
      const messages = data.messages || [];
      if (!messages.length) {
        showWelcome();
        return;
      }
      hideWelcome();
      messages.forEach((message, index) => {
        if (message.role === "user") {
          appendUser(message.content);
        } else {
          appendAssistant({
            answer: message.content,
            report: message.report || null,
            trace: [],
            status: "completed",
            fromHistory: true,
          });
        }
      });
    } catch (_) {
      // 新会话没有历史，或后端暂不可用；静默显示欢迎页即可。
      showWelcome();
    }
  }

  // ============================================================
  // 对话
  // ============================================================
  async function sendMessage(rawText) {
    const text = String(rawText || "").trim();
    if (!text || state.busy) return;

    hideWelcome();
    appendUser(text);
    input.value = "";
    autoResize();
    setBusy(true);
    const typing = appendTyping();

    try {
      const data = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          message: text,
          thread_id: state.threadId,
          user_id: state.userId,
        }),
      });
      typing.remove();
      appendAssistant(data);
    } catch (error) {
      typing.remove();
      appendError(error.message || String(error));
    } finally {
      setBusy(false);
      input.focus();
    }
  }

  async function resumeDecision(decision, message, card) {
    if (state.busy) return;
    setBusy(true);
    const count = Number(card.dataset.actionCount || "1");
    const decisions = Array.from({ length: count }, () => {
      if (decision === "approve") return { type: "approve" };
      return { type: "reject", message: message || "审批人拒绝该高风险操作" };
    });

    const buttons = $$("button, textarea", card);
    buttons.forEach((element) => { element.disabled = true; });
    const head = $(".approval-head", card);
    if (head) head.textContent = decision === "approve" ? "正在提交审批…" : "正在提交拒绝意见…";

    try {
      const data = await api("/api/chat/resume", {
        method: "POST",
        body: JSON.stringify({
          thread_id: state.threadId,
          user_id: state.userId,
          decisions,
        }),
      });
      card.innerHTML = `
        <div class="approval-head">${decision === "approve" ? "✓ 已批准，继续执行" : "✕ 已拒绝该操作"}</div>
        <p>${decision === "approve" ? "工单工具已获授权，Agent 正在继续诊断。" : "拒绝意见已反馈给 Agent，不会执行该工具。"}</p>
      `;
      appendAssistant(data);
    } catch (error) {
      buttons.forEach((element) => { element.disabled = false; });
      if (head) head.textContent = "⚠ 高风险操作待审批";
      showToast(error.message || String(error), true);
    } finally {
      setBusy(false);
    }
  }

  // ============================================================
  // 消息渲染
  // ============================================================
  function appendUser(text) {
    hideWelcome();
    const wrapper = document.createElement("div");
    wrapper.className = "message user";
    wrapper.innerHTML = `<div class="bubble">${mdToHtml(text)}</div>`;
    chat.appendChild(wrapper);
    scrollToBottom();
  }

  function appendTyping() {
    hideWelcome();
    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";
    wrapper.innerHTML = `
      <div class="avatar">智</div>
      <div class="bubble">
        <div class="typing"><i></i><i></i><i></i><span class="typing-label">正在读取遥测并检索知识库…</span></div>
      </div>
    `;
    chat.appendChild(wrapper);
    scrollToBottom();
    return wrapper;
  }

  function appendError(message) {
    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";
    wrapper.innerHTML = `
      <div class="avatar">智</div>
      <div class="bubble">
        <p><strong>本次诊断没有完成。</strong></p>
        <p class="muted">${escapeHtml(message)}</p>
        <p class="muted tiny">如果提示未配置 Key，请编辑项目根目录的 .env 并重启服务。</p>
      </div>
    `;
    chat.appendChild(wrapper);
    scrollToBottom();
  }

  function appendAssistant(data) {
    hideWelcome();
    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";
    const report = data.report ? renderReport(data.report) : "";
    const trace = data.trace && data.trace.length ? renderTrace(data.trace) : "";
    const approval = data.status === "awaiting_approval" && data.interrupt
      ? renderApproval(data.interrupt)
      : "";

    wrapper.innerHTML = `
      <div class="avatar">智</div>
      <div class="bubble">
        <div class="answer">${mdToHtml(data.answer || "")}</div>
        <div class="message-meta">
          <span class="ok">●</span>
          <span>${data.fromHistory ? "历史记录" : "已结合实时遥测与知识库"}</span>
        </div>
      </div>
    `;
    const bubble = $(".bubble", wrapper);
    if (report) bubble.insertAdjacentHTML("beforeend", report);
    if (trace) bubble.insertAdjacentHTML("beforeend", trace);
    if (approval) bubble.insertAdjacentHTML("beforeend", approval);

    chat.appendChild(wrapper);

    const approvalNode = $(".approval", wrapper);
    if (approvalNode && data.interrupt) {
      bindApproval(approvalNode, data.interrupt);
    }
    scrollToBottom();
  }

  function bindApproval(card, interrupt) {
    const actions = interrupt.actions || [];
    card.dataset.actionCount = String(Math.max(1, actions.length));
    const approve = $(".btn-approve", card);
    const reject = $(".btn-reject", card);
    const comment = $(".approval-comment", card);

    if (approve) {
      approve.addEventListener("click", () => resumeDecision("approve", "", card));
    }
    if (reject) {
      const submitReject = () => resumeDecision("reject", comment ? comment.value.trim() : "", card);
      reject.addEventListener("click", submitReject);
    }
  }

  // ============================================================
  // 结构化报告 / 审批 / trace
  // ============================================================
  function renderReport(report) {
    const risk = report.risk_level || "中";
    const causes = (report.probable_causes || []).map((cause, index) => `
      <div class="cause">
        <span class="idx">0${index + 1}</span>
        <div class="cause-main">
          <div class="cause-title">${escapeHtml(cause.cause)}</div>
          <div class="cause-why">${escapeHtml(cause.rationale)}</div>
        </div>
        <span class="tag-mini">${escapeHtml(cause.likelihood)}可能</span>
      </div>
    `).join("");

    const evidence = (report.evidence || []).map((item) => `
      <div class="evidence-item">
        <span class="src">${escapeHtml(item.source)}</span>
        ${escapeHtml(item.quote)}
      </div>
    `).join("");

    const actions = (report.recommended_actions || []).map((item) => {
      const priorityClass = { "立即": "p-now", "24小时内": "p-24h", "计划内": "p-plan" }[item.priority] || "p-plan";
      return `
      <div class="action-item">
        <span class="prio ${priorityClass}">${escapeHtml(item.priority)}</span>
        <div>
          <div class="act">${escapeHtml(item.action)}</div>
          <div class="effect">预期：${escapeHtml(item.expected_effect || "—")}</div>
        </div>
      </div>
    `;
    }).join("");

    const followups = (report.follow_up_questions || []).length
      ? `<div class="followup"><strong>需要补充：</strong><ul>${report.follow_up_questions.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul></div>`
      : "";

    const review = report.need_human_review
      ? `<div class="review-note">⚠ 该结论建议由设备工程师复核后再执行。</div>`
      : "";

    return `
      <div class="report">
        <div class="report-head">
          <span class="title">DiagnosisReport · 结构化诊断</span>
          <span class="risk ${escapeHtml(risk)}">${escapeHtml(risk)}风险</span>
        </div>
        <div class="report-body">
          <p class="report-summary">${escapeHtml(report.summary || "")}</p>
          <div class="report-section">
            <h4>可能原因</h4>
            ${causes || '<div class="muted tiny">暂无</div>'}
          </div>
          <div class="report-section">
            <h4>知识库证据</h4>
            ${evidence || '<div class="muted tiny">本轮未检索到可引用证据</div>'}
          </div>
          <div class="report-section">
            <h4>处置建议</h4>
            ${actions || '<div class="muted tiny">暂无</div>'}
          </div>
          <div class="confidence-row">
            <span>置信度</span>
            <div class="confidence-bar"><span style="width:${Math.round((report.confidence || 0) * 100)}%"></span></div>
            <span>${Math.round((report.confidence || 0) * 100)}%</span>
          </div>
          ${review}
          ${followups}
        </div>
      </div>
    `;
  }

  function renderTrace(trace) {
    const events = trace.map((item) => {
      if (item.type === "tool_call") {
        return `
          <div class="trace-event">
            <span class="tool">→ ${escapeHtml(item.name)}</span>
            <pre>${escapeHtml(JSON.stringify(item.args || {}, null, 2))}</pre>
          </div>
        `;
      }
      return `
        <div class="trace-event">
          <span class="tool-result">← ${escapeHtml(item.name)}</span>
          <span>${item.status === "success" ? "执行成功" : "执行失败"}</span>
        </div>
        <pre>${escapeHtml(item.content || "")}</pre>
      `;
    }).join("");
    return `<details class="trace"><summary>执行轨迹 · ${trace.length} 步</summary>${events}</details>`;
  }

  function renderApproval(interrupt) {
    const actions = interrupt.actions || [];
    const actionHtml = actions.map((action) => `
      <div class="approval-action">
        <div class="tool-name">${escapeHtml(action.name)}</div>
        <pre>${escapeHtml(JSON.stringify(action.args || {}, null, 2))}</pre>
      </div>
    `).join("");

    return `
      <div class="approval">
        <div class="approval-head">⚠ 高风险操作待审批</div>
        <p>Agent 准备调用会写入工单系统的工具。请核对设备、等级和处置动作后决定是否执行。</p>
        ${actionHtml}
        <textarea class="approval-comment" rows="2" placeholder="拒绝原因（可选，会反馈给 Agent）"></textarea>
        <div class="approval-actions">
          <button class="btn primary btn-approve" type="button">批准执行</button>
          <button class="btn danger btn-reject" type="button">拒绝并说明</button>
        </div>
      </div>
    `;
  }

  // ============================================================
  // 知识库上传
  // ============================================================
  async function uploadKnowledge() {
    const title = $("#uploadDocTitle").value.trim();
    const source = $("#uploadDocSource").value.trim();
    const content = $("#uploadDocContent").value.trim();
    if (title.length < 2) {
      showToast("请填写至少 2 个字符的标题", true);
      return;
    }
    if (content.length < 20) {
      showToast("正文至少 20 个字符", true);
      return;
    }

    const button = $("#uploadSubmit");
    button.disabled = true;
    button.textContent = "写入中…";
    try {
      const data = await api("/api/knowledge/upload", {
        method: "POST",
        body: JSON.stringify({ title, content, source: source || null }),
      });
      showToast(`已写入 ${data.result.chunks_added} 个分块，当前共 ${data.result.total_chunks} 个分块。`);
      $("#uploadModal").classList.add("hidden");
      $("#uploadDocTitle").value = "";
      $("#uploadDocSource").value = "";
      $("#uploadDocContent").value = "";
      await loadHealth();
    } catch (error) {
      showToast(error.message || String(error), true);
    } finally {
      button.disabled = false;
      button.textContent = "写入知识库";
    }
  }

  init();
})();
