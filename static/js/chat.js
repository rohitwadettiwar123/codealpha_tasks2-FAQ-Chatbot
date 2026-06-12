/**
 * chat.js – FAQ Chatbot Frontend Logic
 * ======================================
 * Handles: message sending, response rendering, confidence bars,
 * feedback, dark mode, export, search history, auto-resize textarea.
 */

/* ── DOM refs ───────────────────────────────────────────────── */
const chatWindow    = document.getElementById("chat-window");
const userInput     = document.getElementById("user-input");
const sendBtn       = document.getElementById("send-btn");
const typingEl      = document.getElementById("typing-indicator");
const searchHistory = document.getElementById("search-history");
const btnExport     = document.getElementById("btn-export");
const btnClear      = document.getElementById("btn-clear");
const btnDark       = document.getElementById("btn-dark");
const btnMenu       = document.getElementById("btn-menu");
const sidebar       = document.getElementById("sidebar");
const overlay       = document.getElementById("overlay");

/* ── State ──────────────────────────────────────────────────── */
let queryCount = 0;

/* ── Helpers ────────────────────────────────────────────────── */
function now() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function scrollToBottom() {
  chatWindow.scrollTo({ top: chatWindow.scrollHeight, behavior: "smooth" });
}

/* ── Render user bubble ─────────────────────────────────────── */
function appendUserMessage(text) {
  const row = document.createElement("div");
  row.className = "msg-row user-row";
  row.innerHTML = `
    <div class="avatar user-avatar"><i class="bi bi-person-fill"></i></div>
    <div class="bubble user-bubble">
      ${escapeHtml(text)}
      <span class="ts">${now()}</span>
    </div>`;
  chatWindow.appendChild(row);
  scrollToBottom();
}

/* ── Render bot bubble ──────────────────────────────────────── */
function appendBotMessage(data, userQuery) {
  const { answer, confidence, matched_q, found } = data;
  const confFill = Math.min(100, Math.max(0, confidence));
  const confColor = confFill >= 70 ? "#22c55e" : confFill >= 40 ? "#f59e0b" : "#ef4444";

  const matchedHtml = matched_q
    ? `<div class="matched-q"><i class="bi bi-check-circle-fill"></i>${escapeHtml(matched_q)}</div>`
    : "";

  const msgId = `msg-${Date.now()}`;

  const row = document.createElement("div");
  row.className = "msg-row bot-row";
  row.id = msgId;
  row.innerHTML = `
    <div class="avatar bot-avatar"><i class="bi bi-cpu"></i></div>
    <div class="bubble bot-bubble">
      ${escapeHtml(answer)}
      ${found ? `
      <div class="confidence-bar">
        <span class="conf-label">Confidence</span>
        <div class="conf-track"><div class="conf-fill" style="width:0%;background:${confColor}"></div></div>
        <span class="conf-pct" style="color:${confColor}">${confidence}%</span>
      </div>
      ${matchedHtml}
      <div class="feedback-row">
        <button class="fb-btn" data-id="${msgId}" data-query="${escapeAttr(userQuery)}" data-rating="up" title="Helpful">👍 Helpful</button>
        <button class="fb-btn" data-id="${msgId}" data-query="${escapeAttr(userQuery)}" data-rating="down" title="Not helpful">👎 Not helpful</button>
      </div>` : ""}
      <span class="ts">${now()}</span>
    </div>`;

  chatWindow.appendChild(row);

  // Animate confidence bar fill after paint
  if (found) {
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const fill = row.querySelector(".conf-fill");
        if (fill) fill.style.width = confFill + "%";
      });
    });
  }

  // Feedback buttons
  row.querySelectorAll(".fb-btn").forEach(btn => {
    btn.addEventListener("click", handleFeedback);
  });

  scrollToBottom();
}

/* ── Feedback handler ───────────────────────────────────────── */
async function handleFeedback(e) {
  const btn   = e.currentTarget;
  const msgId = btn.dataset.id;
  const query = btn.dataset.query;
  const rating= btn.dataset.rating;

  // Optimistic UI
  const row = document.getElementById(msgId);
  row.querySelectorAll(".fb-btn").forEach(b => b.classList.remove("active-up", "active-down"));
  btn.classList.add(rating === "up" ? "active-up" : "active-down");

  await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: query, rating }),
  });
}

/* ── Send message ───────────────────────────────────────────── */
async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return;

  userInput.value = "";
  autoResize();
  sendBtn.disabled = true;

  appendUserMessage(text);
  showTyping();

  // Update search-history sidebar
  addToHistoryPanel(text);

  try {
    const res  = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();
    hideTyping();
    appendBotMessage(data, text);
  } catch (err) {
    hideTyping();
    appendBotMessage({
      answer: "⚠️ Network error – please try again.",
      confidence: 0,
      matched_q: "",
      found: false,
    }, text);
  } finally {
    sendBtn.disabled = false;
    userInput.focus();
  }
}

/* ── Typing indicator ───────────────────────────────────────── */
function showTyping() {
  typingEl.style.display = "flex";
  scrollToBottom();
}
function hideTyping() {
  typingEl.style.display = "none";
}

/* ── Search history panel ───────────────────────────────────── */
function addToHistoryPanel(query) {
  const empty = searchHistory.querySelector(".history-empty");
  if (empty) empty.remove();

  const li = document.createElement("li");
  li.textContent = query;
  li.title = query;
  li.addEventListener("click", () => {
    userInput.value = query;
    userInput.focus();
    autoResize();
  });
  searchHistory.prepend(li);

  // Keep max 15 items
  const items = searchHistory.querySelectorAll("li:not(.history-empty)");
  if (items.length > 15) items[items.length - 1].remove();
}

/* ── Dark mode ──────────────────────────────────────────────── */
btnDark.addEventListener("click", () => {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "light" : "dark");
  btnDark.innerHTML = isDark
    ? '<i class="bi bi-moon-stars"></i> Dark Mode'
    : '<i class="bi bi-sun"></i> Light Mode';
  localStorage.setItem("theme", isDark ? "light" : "dark");
});

// Restore theme preference
(function () {
  const saved = localStorage.getItem("theme");
  if (saved) {
    document.documentElement.setAttribute("data-theme", saved);
    if (saved === "dark") {
      btnDark.innerHTML = '<i class="bi bi-sun"></i> Light Mode';
    }
  }
})();

/* ── Export chat ────────────────────────────────────────────── */
btnExport.addEventListener("click", () => {
  window.location.href = "/api/export";
});

/* ── Clear chat ─────────────────────────────────────────────── */
btnClear.addEventListener("click", async () => {
  if (!confirm("Clear the conversation?")) return;
  await fetch("/api/clear", { method: "POST" });
  // Remove all messages except welcome
  const msgs = chatWindow.querySelectorAll(".msg-row:not(#welcome-msg)");
  msgs.forEach(m => m.remove());
  searchHistory.innerHTML = '<li class="history-empty">No searches yet</li>';
});

/* ── Mobile sidebar ─────────────────────────────────────────── */
btnMenu.addEventListener("click", () => {
  sidebar.classList.add("open");
  overlay.classList.add("open");
});
overlay.addEventListener("click", () => {
  sidebar.classList.remove("open");
  overlay.classList.remove("open");
});

/* ── Input events ───────────────────────────────────────────── */
sendBtn.addEventListener("click", sendMessage);

userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

userInput.addEventListener("input", autoResize);

function autoResize() {
  userInput.style.height = "auto";
  userInput.style.height = Math.min(userInput.scrollHeight, 140) + "px";
}

/* ── Escape helpers ─────────────────────────────────────────── */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
function escapeAttr(str) {
  return String(str).replace(/"/g, "&quot;");
}

/* ── Init ───────────────────────────────────────────────────── */
userInput.focus();
