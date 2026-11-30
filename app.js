const runButton = document.getElementById("runButton");
const textInput = document.getElementById("textInput");
const entityView = document.getElementById("entityView");
const tokenView = document.getElementById("tokenView");
const entityTab = document.getElementById("entityTab");
const tokenTab = document.getElementById("tokenTab");
const modelStatus = document.getElementById("modelStatus");

async function updateStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    const dot = modelStatus.querySelector(".status-dot");
    const copy = modelStatus.querySelector(".status-copy");
    dot.classList.toggle("ready", data.ready);
    copy.textContent = data.ready ? "Mô hình đã sẵn sàng" : "Checkpoint chưa tải";
  } catch {
    modelStatus.querySelector(".status-copy").textContent = "Không thể kết nối";
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderEntities(entities, latency) {
  if (!entities.length) {
    entityView.innerHTML = '<div class="empty">Không tìm thấy thực thể trong văn bản</div>';
    return;
  }

  const cards = entities.map((entity) => {
    const label = escapeHtml(entity.label);
    return `<span class="entity" data-label="${label}">
      ${escapeHtml(entity.text)}
      <span class="entity-label">${label}</span>
    </span>`;
  }).join("");
  entityView.innerHTML = `<div class="entity-list">${cards}</div><div class="chip" style="position:absolute;right:20px;bottom:20px">${latency} ms</div>`;
}

function renderTokens(tokens) {
  if (!tokens.length) {
    tokenView.innerHTML = '<div class="empty">Không có token</div>';
    return;
  }
  const rows = tokens.map((token, index) =>
    `<tr><td>${index + 1}</td><td>${escapeHtml(token.text)}</td><td class="tag">${escapeHtml(token.tag)}</td></tr>`
  ).join("");
  tokenView.innerHTML = `<table class="token-table">
    <thead><tr><th>#</th><th>Token</th><th>Nhãn</th></tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

function setActiveTab(activeTab) {
  const entitiesActive = activeTab === "entities";
  entityTab.classList.toggle("active", entitiesActive);
  tokenTab.classList.toggle("active", !entitiesActive);
  entityTab.setAttribute("aria-selected", String(entitiesActive));
  tokenTab.setAttribute("aria-selected", String(!entitiesActive));
  entityView.hidden = !entitiesActive;
  tokenView.hidden = entitiesActive;
}

entityTab.addEventListener("click", () => setActiveTab("entities"));
tokenTab.addEventListener("click", () => setActiveTab("tokens"));

runButton.addEventListener("click", async () => {
  const text = textInput.value.trim();
  if (!text) {
    entityView.innerHTML = '<div class="empty error">Nhập văn bản để chạy suy luận</div>';
    setActiveTab("entities");
    textInput.focus();
    return;
  }

  runButton.disabled = true;
  runButton.textContent = "Đang chạy";
  entityView.innerHTML = '<div class="empty">Đang xử lý văn bản...</div>';
  setActiveTab("entities");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Không thể chạy suy luận.");
    renderEntities(data.entities, data.latency_ms);
    renderTokens(data.tokens);
  } catch (error) {
    entityView.innerHTML = `<div class="empty error">${escapeHtml(error.message)}</div>`;
  } finally {
    runButton.disabled = false;
    runButton.textContent = "Chạy suy luận";
  }
});

textInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    runButton.click();
  }
});

updateStatus();
