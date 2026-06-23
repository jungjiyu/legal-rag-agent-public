let currentMode = "qa";
let debugOpen = false;

const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const responseArea = document.getElementById("responseArea");
const answerCard = document.getElementById("answerCard");
const answerLetter = document.getElementById("answerLetter");
const answerText = document.getElementById("answerText");
const answerSub = document.getElementById("answerSub");
const metaRow = document.getElementById("metaRow");
const evidenceGrid = document.getElementById("evidenceGrid");
const debugToggle = document.getElementById("debugToggle");
const debugIcon = document.getElementById("debugIcon");
const debugPanel = document.getElementById("debugPanel");
const debugStats = document.getElementById("debugStats");
const docTableBody = document.getElementById("docTableBody");

function setMode(mode) {
  currentMode = mode;

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });

  sendBtn.textContent = mode === "qa" ? "질의하기" : "검색하기";

  if (mode === "qa") {
    queryInput.placeholder = "형법·형사소송법 관련 질문을 입력하세요. 예: 정당방위가 성립하려면 어떤 요건이 필요한가요?";
  } else {
    queryInput.placeholder = "검색할 조문·절차·요건을 입력하세요. 예: 긴급체포 요건";
  }
}

function setExample(text) {
  queryInput.value = text.trim();
  queryInput.focus();
}

function setLoading(isLoading) {
  if (isLoading) {
    sendBtn.innerHTML = '<span class="spinner"></span>처리 중';
    sendBtn.classList.add("loading");
    return;
  }

  sendBtn.textContent = currentMode === "qa" ? "질의하기" : "검색하기";
  sendBtn.classList.remove("loading");
}

function showResponseArea() {
  responseArea.style.display = "block";
  responseArea.classList.add("visible");
}

function resetDebugPanel() {
  debugOpen = false;
  debugPanel.style.display = "none";
  debugIcon.classList.remove("open");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatScore(score) {
  const n = Number(score);
  if (!Number.isFinite(n)) {
    return "0.0000";
  }
  return n.toFixed(4);
}

function docTypeLabel(type) {
  if (type === "statute") {
    return "법령 조문";
  }
  if (type === "rule_card") {
    return "Rule Card";
  }
  return type || "문서";
}

function docTypeClass(type) {
  return type === "statute" ? "ev-type-statute" : "ev-type-rulecard";
}

function shortText(text, maxLen = 70) {
  const s = String(text ?? "").replace(/\s+/g, " ").trim();
  if (s.length <= maxLen) {
    return s;
  }
  return `${s.slice(0, maxLen).trim()}…`;
}

async function runQuery() {
  const q = queryInput.value.trim();
  if (!q) {
    return;
  }

  setLoading(true);

  try {
    const data = currentMode === "qa"
      ? await requestQa(q)
      : await requestSearch(q);

    renderResult(data, currentMode, q);
  } catch (error) {
    renderError(error);
  } finally {
    setLoading(false);
  }
}

async function requestQa(query) {
  const response = await fetch("/qa", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      query,
      top_k: 6,
      mode: "hybrid",
      include_debug: true,
    }),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`QA 요청 실패 (${response.status}) ${text}`);
  }

  return response.json();
}

async function requestSearch(query) {
  const params = new URLSearchParams({
    q: query,
    k: "6",
    mode: "hybrid",
    include_debug: "true",
  });

  const response = await fetch(`/search?${params.toString()}`);

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`검색 요청 실패 (${response.status}) ${text}`);
  }

  return response.json();
}

function renderResult(data, mode, originalQuery) {
  showResponseArea();
  resetDebugPanel();

  const docs = Array.isArray(data.docs) ? data.docs : [];
  const tags = Array.isArray(data.tags) ? data.tags : [];

  answerLetter.classList.remove("search", "error");

  if (mode === "qa") {
    answerLetter.textContent = "QA";
    answerText.textContent = data.answer_text || "답변을 생성하지 못했습니다.";
    answerSub.textContent = data.answer_sub || "아래 검색된 근거 문서를 확인하세요.";
    renderTags(tags.length > 0 ? tags : collectTagsFromDocs(docs));
  } else {
    answerLetter.textContent = "Search";
    answerLetter.classList.add("search");
    answerText.textContent = `검색 결과 ${docs.length}건`;
    answerSub.textContent = `"${originalQuery}"에 대해 검색된 형법·형사소송법 관련 근거 문서입니다.`;
    renderTags(collectTagsFromDocs(docs));
  }

  renderEvidence(docs);
  renderDebug(data.debug, docs, mode);
  renderDocTable(docs);

  answerCard.scrollIntoView({
    behavior: "smooth",
    block: "nearest",
  });
}

function collectTagsFromDocs(docs) {
  const out = [];
  const seen = new Set();

  docs.forEach((doc) => {
    [doc.law, doc.article].forEach((tag) => {
      if (tag && !seen.has(tag)) {
        seen.add(tag);
        out.push(tag);
      }
    });

    if (Array.isArray(doc.tags)) {
      doc.tags.forEach((tag) => {
        if (tag && !seen.has(tag)) {
          seen.add(tag);
          out.push(tag);
        }
      });
    }
  });

  return out.slice(0, 8);
}

function renderTags(tags) {
  metaRow.innerHTML = "";

  if (!tags || tags.length === 0) {
    return;
  }

  metaRow.innerHTML = tags
    .map((tag) => `<span class="meta-tag">${escapeHtml(tag)}</span>`)
    .join("");
}

function renderEvidence(docs) {
  evidenceGrid.innerHTML = "";

  if (!docs || docs.length === 0) {
    evidenceGrid.innerHTML = `
      <div class="evidence-card">
        <span class="ev-type-badge ev-type-rulecard">No Result</span>
        <div class="ev-text">검색된 근거 문서가 없습니다.</div>
      </div>
    `;
    return;
  }

  const topDocs = docs.slice(0, 4);

  evidenceGrid.innerHTML = topDocs.map((doc) => {
    const type = escapeHtml(doc.type || "");
    const law = escapeHtml(doc.law || "-");
    const article = doc.article ? ` · ${escapeHtml(doc.article)}` : "";
    const text = escapeHtml(doc.text || "");
    const score = formatScore(doc.score);

    return `
      <div class="evidence-card">
        <span class="ev-type-badge ${docTypeClass(type)}">
          ${escapeHtml(docTypeLabel(type))}
        </span>
        <div class="ev-law">${law}${article}</div>
        <div class="ev-text">${text}</div>
        <div class="ev-score">score ${score}</div>
      </div>
    `;
  }).join("");
}

function renderDebug(debug, docs, mode) {
  debugStats.innerHTML = "";

  if (!debug) {
    debugStats.innerHTML = `
      <div class="debug-row">
        <span class="debug-key">debug</span>
        <span class="debug-val warn">disabled</span>
      </div>
    `;
    return;
  }

  const rows = [];

  rows.push(["mode", mode]);
  rows.push(["전체 지연시간", `${debug.latency_ms ?? "-"}ms`]);
  rows.push(["Retrieval", `${debug.retrieve_ms ?? "-"}ms`]);

  if (mode === "qa") {
    rows.push(["LLM 호출", `${debug.llm_ms ?? "-"}ms`]);
    rows.push(["Repair", debug.repair ? "YES" : "NONE", debug.repair ? "warn" : "good"]);
    rows.push(["Context wiped", debug.context_wiped ? "YES" : "NO", debug.context_wiped ? "warn" : "good"]);
    rows.push(["법령 앵커", debug.law_anchor || "-"]);
    rows.push(["Top-1 overlap", debug.overlap_top1 == null ? "-" : `${Math.round(debug.overlap_top1 * 100)}%`]);
    rows.push(["Intent", debug.intent || "-"]);
    rows.push(["Lookup 모드", debug.lookup ? "ON" : "OFF"]);
  }

  rows.push(["Top-K", debug.top_k ?? docs.length]);
  rows.push(["문서 수", docs.length]);

  debugStats.innerHTML = rows.map(([key, value, cls]) => `
    <div class="debug-row">
      <span class="debug-key">${escapeHtml(key)}</span>
      <span class="debug-val ${cls || ""}">${escapeHtml(value)}</span>
    </div>
  `).join("");
}

function renderDocTable(docs) {
  docTableBody.innerHTML = "";

  if (!docs || docs.length === 0) {
    docTableBody.innerHTML = `
      <tr>
        <td colspan="6">검색된 문서가 없습니다.</td>
      </tr>
    `;
    return;
  }

  const maxScore = Math.max(...docs.map((doc) => Number(doc.score) || 0), 0.000001);

  docTableBody.innerHTML = docs.map((doc, index) => {
    const score = Number(doc.score) || 0;
    const width = Math.max(3, Math.round((score / maxScore) * 100));

    return `
      <tr>
        <td style="color: var(--text-tertiary);">${doc.rank ?? index + 1}</td>
        <td>
          <span class="ev-type-badge ${docTypeClass(doc.type)}">
            ${escapeHtml(doc.type === "statute" ? "조문" : "RC")}
          </span>
        </td>
        <td>${escapeHtml(doc.law || "-")}</td>
        <td style="color: var(--text-tertiary);">${escapeHtml(doc.article || "-")}</td>
        <td>
          <div class="score-bar-wrap">
            <div class="score-bar">
              <div class="score-fill" style="width:${width}%"></div>
            </div>
            <span style="font-size:11px; color: var(--text-tertiary); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; min-width:46px;">
              ${formatScore(score)}
            </span>
          </div>
        </td>
        <td style="font-size: 11px; max-width: 240px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis;">
          ${escapeHtml(shortText(doc.text, 80))}
        </td>
      </tr>
    `;
  }).join("");
}

function renderError(error) {
  showResponseArea();
  resetDebugPanel();

  answerLetter.textContent = "Error";
  answerLetter.classList.remove("search");
  answerLetter.classList.add("error");

  answerText.textContent = "요청 처리 중 오류가 발생했습니다.";
  answerSub.textContent = error instanceof Error ? error.message : String(error);
  metaRow.innerHTML = "";

  evidenceGrid.innerHTML = "";
  debugStats.innerHTML = `
    <div class="debug-row">
      <span class="debug-key">error</span>
      <span class="debug-val warn">${escapeHtml(error instanceof Error ? error.message : String(error))}</span>
    </div>
  `;
  docTableBody.innerHTML = "";
}

function toggleDebug() {
  debugOpen = !debugOpen;
  debugPanel.style.display = debugOpen ? "block" : "none";
  debugIcon.classList.toggle("open", debugOpen);
}

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    setMode(btn.dataset.mode || "qa");
  });
});

document.querySelectorAll(".example-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    setExample(btn.textContent || "");
  });
});

sendBtn.addEventListener("click", runQuery);
debugToggle.addEventListener("click", toggleDebug);

queryInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    runQuery();
  }
});