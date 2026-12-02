(() => {
  const state = {
    locale: "zh",
    actorUserId: "U1001",
    sessionId: `web_${Date.now()}`,
    threadId: `thread_${Date.now()}`,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);
  const t = (key) => (window.ORDEROPS_I18N[state.locale] || window.ORDEROPS_I18N.zh)[key] || key;

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function applyLocale() {
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPlaceholder);
    });
    $("langToggleBtn").textContent = state.locale === "zh" ? "EN" : "中文";
    renderScenarios();
  }

  function renderScenarios() {
    const bar = $("scenarioBar");
    bar.innerHTML = "";
    const scenarios = (window.ORDEROPS_I18N[state.locale] || window.ORDEROPS_I18N.zh).scenarios;
    scenarios.forEach((sc) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = sc.label;
      btn.onclick = () => {
        $("chatInput").value = sc.text;
        $("chatInput").focus();
      };
      bar.appendChild(btn);
    });
  }

  function setStatus(mode, text) {
    const dot = $("statusDot");
    dot.className = `dot ${mode}`;
    $("nodeStatusText").textContent = text;
  }

  function appendMessage(role, initialText = "") {
    const box = document.createElement("div");
    box.className = `msg ${role}`;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = role === "user" ? state.actorUserId : "OrderOps Copilot";
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = initialText;
    box.appendChild(meta);
    box.appendChild(body);
    $("chatMessages").appendChild(box);
    $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
    return body;
  }

  function appendHitlCard(payload) {
    const approvals = payload.approvals || [];
    if (!approvals.length) return;
    const item = approvals[0];

    const card = document.createElement("div");
    card.className = "hitl-card";
    const clausesHtml = (item.clause_ids || [])
      .map((c) => `<span class="tag">${escapeHtml(c)}</span>`)
      .join("");

    card.innerHTML = `
      <div class="hitl-header">
        <span>${escapeHtml(t("hitlTitle"))} — ${escapeHtml(item.tool_name)}</span>
        <span>${clausesHtml}</span>
      </div>
      <div class="muted">${escapeHtml(item.reason || "")}</div>
      <pre class="code-box">${escapeHtml(JSON.stringify(item.diff_preview || {}, null, 2))}</pre>
      <textarea class="code-box hitl-edit-box" rows="3">${escapeHtml(JSON.stringify(item.args || {}, null, 2))}</textarea>
      <div class="hitl-actions">
        <button class="btn btn-success btn-sm" data-act="approve">${escapeHtml(t("approveBtn"))}</button>
        <button class="btn btn-primary btn-sm" data-act="edit">${escapeHtml(t("editApproveBtn"))}</button>
        <button class="btn btn-danger btn-sm" data-act="reject">${escapeHtml(t("rejectBtn"))}</button>
      </div>
    `;

    const editBox = card.querySelector(".hitl-edit-box");
    card.querySelectorAll("button").forEach((btn) => {
      btn.onclick = async () => {
        const action = btn.dataset.act;
        let editedArgs = {};
        if (action === "edit") {
          try {
            editedArgs = JSON.parse(editBox.value);
          } catch (err) {
            alert(`JSON 格式错误: ${err.message}`);
            return;
          }
        }
        card.querySelectorAll("button").forEach((b) => (b.disabled = true));
        await streamResume(action, editedArgs);
      };
    });

    $("chatMessages").appendChild(card);
    $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
  }

  function renderStateUpdate(data) {
    const grid = $("stateOverviewGrid");
    grid.innerHTML = `
      <div class="kv-box"><div class="kv-label">Intent</div><div class="kv-val">${escapeHtml(data.intent || "-")}</div></div>
      <div class="kv-box"><div class="kv-label">Route</div><div class="kv-val">${escapeHtml(data.route_target || "-")}</div></div>
      <div class="kv-box"><div class="kv-label">Switches / Compact</div><div class="kv-val">${data.intent_switch_count || 0} / ${data.compaction_count || 0}</div></div>
    `;
    $("slotsJsonBox").textContent = JSON.stringify(data.slots || {}, null, 2);
    $("summaryBox").textContent = data.conversation_summary
      ? `摘要: ${data.conversation_summary}`
      : "";

    const refsEl = $("policyRefsList");
    refsEl.innerHTML = "";
    (data.policy_refs || []).forEach((ref) => {
      const c = ref.clause || {};
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `<span class="tag">${escapeHtml(c.clause_id)}</span> <strong>${escapeHtml(c.title)}</strong> <span class="muted">(RRF ${ref.rrf_score})</span>`;
      refsEl.appendChild(div);
    });

    const guardEl = $("guardEventsList");
    guardEl.innerHTML = "";
    (data.last_guardrail_events || []).forEach((g) => {
      const cls = g.decision === "block" ? "bad" : g.decision === "escalate_required" ? "warn" : "ok";
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `<span class="tag ${cls}">${escapeHtml(g.decision)}</span> <strong>${escapeHtml(g.tool_name)}</strong> — ${escapeHtml(g.reason || "")}`;
      guardEl.appendChild(div);
    });
  }

  async function readSsePost(url, payload) {
    state.busy = true;
    $("sendBtn").disabled = true;
    setStatus("busy", `${t("statusRunning")}...`);

    const aiBody = appendMessage("assistant", "");
    let hasTokens = false;

    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let evName = "message";
          let evData = "{}";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) evName = line.slice(6).trim();
            else if (line.startsWith("data:")) evData = line.slice(5).trim();
          }
          const parsed = JSON.parse(evData);

          if (evName === "node_start") {
            setStatus("busy", `${t("statusRunning")}: ${parsed.node}`);
          } else if (evName === "token") {
            hasTokens = true;
            aiBody.textContent += parsed.text || "";
            $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
          } else if (evName === "hitl_interrupt") {
            setStatus("paused", t("statusPaused"));
            if (!hasTokens) aiBody.parentElement.remove();
            appendHitlCard(parsed);
          } else if (evName === "state_update") {
            renderStateUpdate(parsed);
          } else if (evName === "error") {
            aiBody.textContent = `错误: ${parsed.message}`;
          }
        }
      }
    } catch (err) {
      aiBody.textContent = `请求异常: ${err.message}`;
    } finally {
      state.busy = false;
      $("sendBtn").disabled = false;
      if (!$("statusDot").classList.contains("paused")) {
        setStatus("", t("statusIdle"));
      }
      await Promise.all([refreshDb(), refreshMemories(), refreshTraces()]);
    }
  }

  async function streamChat(message) {
    appendMessage("user", message);
    await readSsePost("/api/chat/stream", {
      message,
      actor_user_id: state.actorUserId,
      session_id: state.sessionId,
      thread_id: state.threadId,
      locale: state.locale,
    });
  }

  async function streamResume(action, editedArgs = {}) {
    await readSsePost("/api/chat/resume", {
      actor_user_id: state.actorUserId,
      session_id: state.sessionId,
      thread_id: state.threadId,
      action,
      edited_args: editedArgs,
      comment: action === "reject" ? "用户在工作台取消操作" : "",
    });
  }

  async function loadUsers() {
    const res = await fetch("/api/users");
    const data = await res.json();
    const sel = $("userSelect");
    sel.innerHTML = "";
    (data.users || []).forEach((u) => {
      const opt = document.createElement("option");
      opt.value = u.user_id;
      opt.textContent = `${u.user_id} ${u.name} (${u.vip_level})`;
      sel.appendChild(opt);
    });
    sel.value = state.actorUserId;
  }

  async function refreshDb() {
    const res = await fetch(`/api/db/overview?user_id=${encodeURIComponent(state.actorUserId)}`);
    const data = await res.json();
    const counts = data.table_counts || {};
    $("dbCountsBadge").textContent = `orders: ${counts.orders || 0} | tickets: ${counts.after_sales_tickets || 0} | ledger: ${counts.payment_refund_ledger || 0} | audits: ${counts.audit_logs || 0}`;

    const auditEl = $("auditLogsList");
    auditEl.innerHTML = "";
    (data.audit_logs || []).forEach((log) => {
      const div = document.createElement("div");
      div.className = "list-item item-row";
      const rolled = Number(log.rolled_back) === 1;
      div.innerHTML = `
        <div>
          <span class="tag ${rolled ? "warn" : "ok"}">${escapeHtml(log.action_type)}</span>
          <strong>${escapeHtml(log.primary_entity_id)}</strong>
          <span class="muted">${escapeHtml(log.audit_id)}</span>
        </div>
        <div>
          ${rolled
            ? `<span class="tag warn">${escapeHtml(t("rolledBackTag"))}</span>`
            : `<button class="btn btn-danger btn-sm" data-audit="${escapeHtml(log.audit_id)}">${escapeHtml(t("undoBtn"))}</button>`}
        </div>
      `;
      const btn = div.querySelector("button");
      if (btn) {
        btn.onclick = async () => {
          const rb = await fetch(`/api/db/rollback/${encodeURIComponent(log.audit_id)}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reason: "workbench_undo", actor_user_id: state.actorUserId }),
          });
          if (!rb.ok) {
            const err = await rb.json();
            alert(err.detail || "回滚失败");
          }
          await refreshDb();
        };
      }
      auditEl.appendChild(div);
    });

    const ordersHtml = `
      <table>
        <thead><tr><th>Order</th><th>Status</th><th>Total</th><th>Refunded</th><th>City/District</th></tr></thead>
        <tbody>
          ${(data.orders || []).map((o) => `
            <tr>
              <td>${escapeHtml(o.order_id)}</td>
              <td><span class="tag">${escapeHtml(o.status)}</span></td>
              <td>¥${(o.total_amount_cents / 100).toFixed(2)}</td>
              <td>¥${(o.refunded_amount_cents / 100).toFixed(2)}</td>
              <td>${escapeHtml(o.shipping_city)} ${escapeHtml(o.shipping_district)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
    $("ordersTableWrap").innerHTML = ordersHtml;

    const ticketsHtml = `
      <table>
        <thead><tr><th>Ticket</th><th>Order</th><th>Type</th><th>Status</th><th>Refund</th></tr></thead>
        <tbody>
          ${(data.after_sales_tickets || []).slice(0, 12).map((tk) => `
            <tr>
              <td>${escapeHtml(tk.ticket_id)}</td>
              <td>${escapeHtml(tk.order_id)}</td>
              <td>${escapeHtml(tk.ticket_type)}</td>
              <td><span class="tag">${escapeHtml(tk.status)}</span></td>
              <td>¥${(tk.refund_amount_cents / 100).toFixed(2)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
    $("ticketsTableWrap").innerHTML = ticketsHtml;
  }

  async function refreshMemories() {
    const res = await fetch(`/api/memories/${encodeURIComponent(state.actorUserId)}`);
    const data = await res.json();

    const activeEl = $("activeMemoriesList");
    activeEl.innerHTML = "";
    (data.active_memories || []).forEach((m) => {
      const div = document.createElement("div");
      div.className = "list-item item-row";
      div.innerHTML = `
        <div>
          <span class="tag ok">${escapeHtml(m.slot_key)}</span>
          <span>${escapeHtml(m.content)}</span>
        </div>
        <button class="btn btn-danger btn-sm">×</button>
      `;
      div.querySelector("button").onclick = async () => {
        await fetch(`/api/memories/${encodeURIComponent(m.memory_id)}/invalidate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reason: "workbench_invalidate" }),
        });
        await refreshMemories();
      };
      activeEl.appendChild(div);
    });

    const evEl = $("memoryEventsList");
    evEl.innerHTML = "";
    (data.events || []).slice(0, 15).forEach((e) => {
      const cls = e.operation === "ADD" ? "ok" : e.operation === "UPDATE" ? "warn" : "bad";
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `<span class="tag ${cls}">${escapeHtml(e.operation)}</span> ${escapeHtml(e.previous_content ? `${e.previous_content} → ` : "")}${escapeHtml(e.new_content || "(invalidated)")} <span class="muted">(${escapeHtml(e.reason)})</span>`;
      evEl.appendChild(div);
    });
  }

  async function refreshTraces() {
    const res = await fetch("/api/traces?limit=20");
    const data = await res.json();
    const s = data.summary || {};
    $("traceKpiGrid").innerHTML = `
      <div class="kpi-box"><div class="kpi-label">TTFT P50 / P95</div><div class="kpi-val">${s.ttft_p50_ms || 0} / ${s.ttft_p95_ms || 0} ms</div></div>
      <div class="kpi-box"><div class="kpi-label">KV Cache Hit</div><div class="kpi-val">${((s.avg_kv_cache_hit_rate || 0) * 100).toFixed(1)}%</div></div>
      <div class="kpi-box"><div class="kpi-label">Total Cost</div><div class="kpi-val">$${(s.total_cost_usd || 0).toFixed(5)}</div></div>
    `;

    const list = $("tracesList");
    list.innerHTML = "";
    (data.traces || []).forEach((tr) => {
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = `
        <div class="item-row">
          <span><span class="tag">${escapeHtml(tr.intent || "-")}</span> TTFT ${tr.ttft_ms}ms · Total ${tr.total_latency_ms}ms</span>
          <span class="muted">${tr.prompt_tokens}+${tr.completion_tokens} tok · $${Number(tr.estimated_cost_usd).toFixed(5)}</span>
        </div>
        <div class="muted">${escapeHtml(JSON.stringify(tr.node_timings || {}))}</div>
      `;
      list.appendChild(div);
    });
  }

  function bindEvents() {
    $("inspectorTabs").querySelectorAll(".tab").forEach((tabBtn) => {
      tabBtn.onclick = () => {
        $("inspectorTabs").querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        tabBtn.classList.add("active");
        $(`tab-${tabBtn.dataset.tab}`).classList.add("active");
      };
    });

    $("langToggleBtn").onclick = () => {
      state.locale = state.locale === "zh" ? "en" : "zh";
      applyLocale();
    };

    $("userSelect").onchange = async (e) => {
      state.actorUserId = e.target.value;
      state.sessionId = `web_${Date.now()}`;
      state.threadId = `thread_${Date.now()}`;
      $("chatMessages").innerHTML = "";
      await Promise.all([refreshDb(), refreshMemories()]);
    };

    $("newSessionBtn").onclick = () => {
      state.sessionId = `web_${Date.now()}`;
      state.threadId = `thread_${Date.now()}`;
      $("chatMessages").innerHTML = "";
      setStatus("", t("statusIdle"));
    };

    $("resetDbBtn").onclick = async () => {
      await fetch("/api/db/reset", { method: "POST" });
      await refreshDb();
    };

    $("refreshDbBtn").onclick = refreshDb;

    $("memoryEvolveBtn").onclick = async () => {
      const text = $("memoryEvolveInput").value.trim();
      if (!text) return;
      await fetch(`/api/memories/${encodeURIComponent(state.actorUserId)}/evolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, session_id: state.sessionId }),
      });
      $("memoryEvolveInput").value = "";
      await refreshMemories();
    };

    $("chatForm").onsubmit = async (e) => {
      e.preventDefault();
      if (state.busy) return;
      const text = $("chatInput").value.trim();
      if (!text) return;
      $("chatInput").value = "";
      await streamChat(text);
    };

    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("chatForm").requestSubmit();
      }
    });
  }

  async function init() {
    applyLocale();
    bindEvents();
    await loadUsers();
    await Promise.all([refreshDb(), refreshMemories(), refreshTraces()]);
  }

  init();
})();
