// CareerPilot Enterprise RAG Frontend Architecture

document.addEventListener("DOMContentLoaded", () => {
  // Navigation Tabs Switching (Linear segment control)
  const navItems = document.querySelectorAll(".nav-item");
  const viewPanels = document.querySelectorAll(".view-panel");

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      navItems.forEach((b) => b.classList.remove("active"));
      viewPanels.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      const targetId = btn.getAttribute("data-tab");
      const panel = document.getElementById(targetId);
      if (panel) panel.classList.add("active");

      if (targetId === "tab-knowledge") {
        fetchStatus();
      }

      if (window.lucide) {
        lucide.createIcons();
      }
    });
  });

  // Initial status fetch
  fetchStatus();

  // Setup Module Handlers
  setupResumeUpload();
  setupJobUpload();
  setupKnowledgeBase();
  setupSkillGap();
  setupChat();
  setupInterviewPrep();

  // Initialize Theme Toggle (Light / Dark)
  initThemeToggle();

  if (window.lucide) {
    lucide.createIcons();
  }
});

// ---------------------------------------------------------------------------
// 0. Theme Manager (Human-Crafted Light & Dark Modes)
// ---------------------------------------------------------------------------
function initThemeToggle() {
  const toggleBtn = document.getElementById("theme-toggle-btn");
  const toggleIcon = document.getElementById("theme-toggle-icon");
  const savedTheme = localStorage.getItem("careerpilot-theme") || "light";

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("careerpilot-theme", theme);
    if (toggleIcon) {
      toggleIcon.setAttribute("data-lucide", theme === "dark" ? "sun" : "moon");
      if (window.lucide) {
        lucide.createIcons();
      }
    }
  }

  applyTheme(savedTheme);

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      applyTheme(next);
    });
  }
}

// ---------------------------------------------------------------------------
// 1. Status & Header Metrics
// ---------------------------------------------------------------------------
async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    const chunkCounter = document.getElementById("chunks-stat");
    if (chunkCounter) chunkCounter.innerText = data.total_chunks || 0;

    const statusText = document.getElementById("system-status-text");
    if (statusText && data.status === "online") {
      statusText.innerText = data.llm_ready ? `Engine Ready (${data.provider || 'AI Active'})` : "Engine Ready (Vector Retrieval)";
    }

    renderSourcesTable(data.sources || []);
  } catch (err) {
    console.error("Status fetch failure:", err);
    const statusText = document.getElementById("system-status-text");
    if (statusText) statusText.innerText = "Offline";
  }
}

function renderSourcesTable(sources) {
  const tbody = document.getElementById("sources-table-body");
  if (!tbody) return;

  if (!sources || sources.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="table-empty">No document partitions indexed. Use the intake tab to load resumes and job specs.</td></tr>`;
    return;
  }

  tbody.innerHTML = sources
    .map((s) => {
      let badgeClass = "badge-resume";
      let typeLabel = "Candidate Resume";

      if (s.type === "job_description") {
        badgeClass = "badge-job";
        typeLabel = "Job Specification";
      } else if (s.type === "interview_guide") {
        badgeClass = "badge-interview";
        typeLabel = "Interview Guide";
      } else if (s.type === "learning_resource") {
        badgeClass = "badge-guide";
        typeLabel = "Technical Reference";
      }

      return `
      <tr>
        <td><span class="mono-tag">${escapeHtml(s.source)}</span></td>
        <td><span class="badge-pill ${badgeClass}">${typeLabel}</span></td>
        <td><span class="mono-tag">${s.chunks} chunks</span></td>
        <td><span class="mono-tag">Cosine HNSW</span></td>
        <td><span class="badge-pill badge-guide">Active</span></td>
      </tr>
    `;
    })
    .join("");

  if (window.lucide) {
    lucide.createIcons();
  }
}

// ---------------------------------------------------------------------------
// 2. Resume Ingestion
// ---------------------------------------------------------------------------
function setupResumeUpload() {
  const fileInput = document.getElementById("resume-file-input");
  const fileNameDisplay = document.getElementById("resume-file-name");
  const uploadBtn = document.getElementById("btn-upload-resume");

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      fileNameDisplay.innerText = `Selected: ${fileInput.files[0].name} (${(fileInput.files[0].size / 1024).toFixed(1)} KB)`;
    }
  });

  uploadBtn.addEventListener("click", async () => {
    if (!fileInput.files || fileInput.files.length === 0) {
      alert("Select a candidate resume PDF file before proceeding.");
      return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    uploadBtn.innerHTML = `<span>Ingesting...</span>`;
    uploadBtn.disabled = true;

    try {
      const res = await fetch("/api/upload-resume", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");

      const previewBox = document.getElementById("resume-preview-box");
      const previewText = document.getElementById("resume-preview-text");
      previewBox.style.display = "block";
      previewText.innerText = data.preview;

      fetchStatus();
    } catch (err) {
      alert(`Ingestion error: ${err.message}`);
    } finally {
      uploadBtn.innerHTML = `<i data-lucide="plus-circle"></i> Ingest & Index Resume`;
      uploadBtn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  });
}

// ---------------------------------------------------------------------------
// 3. Job Description Ingestion
// ---------------------------------------------------------------------------
function setupJobUpload() {
  const uploadBtn = document.getElementById("btn-upload-job");
  const titleInput = document.getElementById("job-title-input");
  const textInput = document.getElementById("job-text-input");
  const fileInput = document.getElementById("job-file-input");

  uploadBtn.addEventListener("click", async () => {
    const title = titleInput.value.trim() || "Job Description";
    const text = textInput.value.trim();
    const file = fileInput.files[0];

    if (!text && !file) {
      alert("Provide either a job description text or attach a specification PDF.");
      return;
    }

    const formData = new FormData();
    formData.append("job_title", title);
    if (file) formData.append("file", file);
    if (text) formData.append("job_text", text);

    uploadBtn.innerHTML = `<span>Processing...</span>`;
    uploadBtn.disabled = true;

    try {
      const res = await fetch("/api/upload-job-description", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Indexing failed");

      const previewBox = document.getElementById("job-preview-box");
      const previewText = document.getElementById("job-preview-text");
      previewBox.style.display = "block";
      previewText.innerText = data.preview;

      fetchStatus();
    } catch (err) {
      alert(`Indexing error: ${err.message}`);
    } finally {
      uploadBtn.innerHTML = `<i data-lucide="check-circle"></i> Ingest & Index Job Spec`;
      uploadBtn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  });
}

// ---------------------------------------------------------------------------
// 4. Knowledge Base Operations
// ---------------------------------------------------------------------------
function setupKnowledgeBase() {
  const refreshBtn = document.getElementById("btn-refresh-knowledge");
  const reindexBtn = document.getElementById("btn-reindex-all");

  refreshBtn.addEventListener("click", fetchStatus);

  reindexBtn.addEventListener("click", async () => {
    if (!confirm("Confirm re-indexing all documents in the data registry?")) return;

    reindexBtn.innerHTML = `<span>Re-indexing...</span>`;
    reindexBtn.disabled = true;

    try {
      const res = await fetch("/api/reindex-all", { method: "POST" });
      const data = await res.json();
      fetchStatus();
    } catch (err) {
      alert(`Re-index error: ${err.message}`);
    } finally {
      reindexBtn.innerHTML = `<i data-lucide="layers"></i> Re-index All Data Files`;
      reindexBtn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  });
}

// ---------------------------------------------------------------------------
// 5. Skill-Gap Assessment Audit
// ---------------------------------------------------------------------------
function setupSkillGap() {
  const genBtn = document.getElementById("btn-generate-skillgap");
  const loading = document.getElementById("skillgap-loading");
  const emptyState = document.getElementById("skillgap-empty");
  const resultContainer = document.getElementById("skillgap-result-container");

  genBtn.addEventListener("click", async () => {
    const roleInput = document.getElementById("skillgap-target-role");
    const target_role = roleInput ? roleInput.value.trim() : "";

    loading.style.display = "block";
    emptyState.style.display = "none";
    resultContainer.style.display = "none";
    genBtn.disabled = true;

    try {
      const res = await fetch("/api/skill-gap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_role: target_role || null }),
      });
      const data = await res.json();
      const html = marked.parse(data.report || "");

      resultContainer.innerHTML = html;
      resultContainer.style.display = "block";
    } catch (err) {
      resultContainer.innerHTML = `<p style="color:#ef4444;">Failed to execute audit: ${err.message}</p>`;
      resultContainer.style.display = "block";
    } finally {
      loading.style.display = "none";
      genBtn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  });
}

// ---------------------------------------------------------------------------
// 6. Grounded Career Chat Assistant (Personal Domain Helper)
// ---------------------------------------------------------------------------
function setupChat() {
  const chatInput = document.getElementById("chat-user-input");
  const sendBtn = document.getElementById("btn-send-chat");
  const chatHistory = document.getElementById("chat-history");

  async function sendMessage(text) {
    const q = text || chatInput.value.trim();
    if (!q) return;

    chatInput.value = "";
    appendMessage("user", q);

    const botMsg = appendMessage("agent", "Consulting domain knowledge and retrieving citations...");

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: 5 }),
      });

      if (!res.ok) {
        let errMessage = `Server request error (${res.status})`;
        try {
          const errJson = await res.json();
          errMessage = errJson.detail || errJson.answer || errMessage;
        } catch {
          const textBody = await res.text();
          if (textBody) errMessage = textBody;
        }
        throw new Error(errMessage);
      }

      const data = await res.json();

      let bodyHtml = marked.parse(data.answer || "");

      botMsg.querySelector(".message-body").innerHTML = bodyHtml;
    } catch (err) {
      botMsg.querySelector(".message-body").innerHTML = `<p style="color:#ef4444;">Query failed: ${err.message}</p>`;
    }

    chatHistory.scrollTop = chatHistory.scrollHeight;
    if (window.lucide) lucide.createIcons();
  }

  function appendMessage(role, text) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;
    const avatar = role === "user" ? "You" : "CP";

    row.innerHTML = `
      <div class="message-origin">
        <span class="avatar-badge">${avatar}</span>
      </div>
      <div class="message-content">
        <div class="message-body">
          <p>${escapeHtml(text)}</p>
        </div>
      </div>
    `;
    chatHistory.appendChild(row);
    chatHistory.scrollTop = chatHistory.scrollHeight;
    return row;
  }

  sendBtn.addEventListener("click", () => sendMessage());
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendMessage();
  });

  document.querySelectorAll(".prompt-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      sendMessage(pill.innerText);
    });
  });
}

// ---------------------------------------------------------------------------
// 7. Interactive Technical Interview Preparation & Real-Time Answer Evaluator
// ---------------------------------------------------------------------------
function setupInterviewPrep() {
  const genBtn = document.getElementById("btn-generate-interview");
  const roleInput = document.getElementById("interview-role");
  const levelSelect = document.getElementById("interview-level");
  const formatSelect = document.getElementById("interview-format");
  const countSelect = document.getElementById("interview-count");
  const loading = document.getElementById("interview-loading");
  const emptyState = document.getElementById("interview-empty");
  const resultContainer = document.getElementById("interview-result-container");

  genBtn.addEventListener("click", async () => {
    const role = roleInput.value.trim() || "Professional Role";
    const level = levelSelect.value;
    const format_type = formatSelect ? formatSelect.value : "mixed";
    const num_questions = parseInt(countSelect.value, 10) || 5;

    loading.style.display = "block";
    emptyState.style.display = "none";
    resultContainer.style.display = "none";
    genBtn.disabled = true;

    try {
      const res = await fetch("/api/interview-prep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role, level, num_questions, format_type }),
      });
      const data = await res.json();

      resultContainer.innerHTML = buildInterviewPrepUI(data.prep || "", role, level, format_type);
      resultContainer.style.display = "block";

      attachInterviewInteractiveHandlers(role, level);
    } catch (err) {
      resultContainer.innerHTML = `<p style="color:#ef4444;">Failed to generate questions: ${err.message}</p>`;
      resultContainer.style.display = "block";
    } finally {
      loading.style.display = "none";
      genBtn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  });
}

function buildInterviewPrepUI(prepMarkdown, role, level, format_type) {
  let sections = prepMarkdown.split(/(?=\n#{2,3}\s+(?:Question|\d+\.))/i);
  let html = "";

  // Render preamble if present
  if (sections.length > 1 && !sections[0].trim().match(/^#{2,3}\s+(?:Question|\d+\.)/i)) {
    const preamble = sections.shift().trim();
    if (preamble) {
      html += `<div class="interview-preamble">${marked.parse(preamble)}</div>`;
    }
  }

  // Render structured question cards
  if (sections.length > 0 && sections[0].trim().match(/^#{2,3}\s+(?:Question|\d+\.)/i)) {
    sections.forEach((section, idx) => {
      const lines = section.trim().split("\n");
      const titleLine = lines[0].replace(/^#{2,3}\s*/, "").replace(/[*#]/g, "").trim();

      const isMCQ = /\[MCQ\]/i.test(section) || /Category.*(?:Multiple Choice|MCQ)/i.test(section) || (/Correct Option/i.test(section) && /-[ \t]*[A-D]\)/i.test(section));
      const isCoding = /\[Coding\]/i.test(section) || /Category.*(?:Coding|Hands-on Coding)/i.test(section) || (/Problem Statement/i.test(section) && /Starter Template/i.test(section));

      // Extract Target Concept if present
      const conceptMatch = section.match(/\*\*Target Concept\*\*:\s*([^\n]+)/i);
      const targetConcept = conceptMatch ? conceptMatch[1].trim() : "";

      if (isMCQ) {
        // --- 1. MULTIPLE CHOICE QUESTION (MCQ) ---
        const titleClean = titleLine.replace(/\[MCQ\]/i, "").trim();

        // Extract options
        const options = [];
        const optRegex = /(?:^|\n)\s*[-*]?\s*([A-D])\)\s*([\s\S]*?)(?=(?:\n\s*[-*]?\s*[A-D]\)|\n\s*[-*]?\s*\*\*Correct Option|\n\s*Correct Option|\n#{2,4}|$))/gi;
        let optM;
        while ((optM = optRegex.exec(section)) !== null) {
          options.push({ letter: optM[1].toUpperCase(), text: optM[2].trim() });
        }

        // Explanation
        const explMatch = section.match(/\*\*Explanation\*\*:\s*([\s\S]*?)(?=(?:\n\s*[-*]?\s*\*\*Revision Tip|\n\s*- \*\*Revision Tip|\n#{2,4}|$))/i);
        const explanation = explMatch ? explMatch[1].trim() : "";

        // Revision Tip
        const tipMatch = section.match(/\*\*Revision Tip\*\*:\s*([^\n]+)/i);
        const revisionTip = tipMatch ? tipMatch[1].trim() : "";

        // Correct Option Extraction
        const correctLetter = extractCorrectOptionFromSection(section, explanation);

        // Question text (between The Question: and Options)
        const qTextMatch = section.match(/\*\*The Question\*\*:\s*([\s\S]*?)(?=(?:\n\s*[-*]?\s*A\)|\n\s*[-*]?\s*\*\*Options|\n\s*Options:))/i);
        let questionPrompt = qTextMatch ? qTextMatch[1].trim() : "";
        if (!questionPrompt) {
          const splitBeforeOpt = section.split(/(?:^|\n)\s*[-*]?\s*A\)/i);
          questionPrompt = splitBeforeOpt[0].replace(/^#{2,4}[^\n]*\n/, "").trim();
        }

        html += `
          <div class="interview-question-card mcq-card" id="q-card-${idx}">
            <div class="question-card-header">
              <div class="card-badge-group">
                <span class="question-badge badge-mcq"><i data-lucide="help-circle"></i> Question ${idx + 1} • Technical MCQ</span>
                ${targetConcept ? `<span class="badge-pill badge-job">${escapeHtml(targetConcept)}</span>` : ""}
              </div>
              <span class="role-tag">${escapeHtml(role)} • ${escapeHtml(level)}</span>
            </div>

            <div class="question-main-content">
              <h4 class="question-title-text">${escapeHtml(titleClean)}</h4>
              <div class="mcq-question-prompt">${marked.parse(questionPrompt || "")}</div>
            </div>

            <!-- Interactive MCQ Option Cards -->
            <div class="mcq-options-container" data-correct="${escapeHtml(correctLetter)}">
              ${options.map(opt => `
                <button class="mcq-option-btn" data-letter="${opt.letter}">
                  <span class="mcq-letter-badge">${opt.letter}</span>
                  <div class="mcq-option-content">${marked.parse(opt.text)}</div>
                </button>
              `).join("")}
            </div>

            <!-- Instant Interactive Feedback & Explanation -->
            <div class="mcq-feedback-box" style="display:none;">
              <div class="feedback-header"></div>
              ${explanation ? `<div class="feedback-explanation"><strong>Explanation:</strong> ${marked.parse(explanation)}</div>` : ""}
              ${revisionTip ? `<div class="feedback-tip"><i data-lucide="lightbulb"></i> <span><strong>Revision Tip:</strong> ${escapeHtml(revisionTip)}</span></div>` : ""}
            </div>
          </div>
        `;

      } else if (isCoding) {
        // --- 2. PRACTICAL CODING CHALLENGE ---
        const titleClean = titleLine.replace(/\[Coding\]/i, "").trim();

        // Complexity
        const compMatch = section.match(/\*\*Complexity\*\*:\s*([^\n]+)/i);
        const complexityStr = compMatch ? compMatch[1].trim() : "";

        // Starter Template
        const starterMatch = section.match(/\*\*Starter Template\*\*:\s*```[a-zA-Z]*\n([\s\S]*?)```/i);
        const starterCode = starterMatch ? starterMatch[1].trim() : "";

        // Model Answer Code
        const modelSolMatch = section.match(/(?:\*\*Model Answer Outline\*\*|Model Answer Outline:)\s*```[a-zA-Z]*\n([\s\S]*?)```/i);
        const modelCode = modelSolMatch ? modelSolMatch[1].trim() : "";

        // Revision Tip
        const tipMatch = section.match(/\*\*Revision Tip\*\*:\s*([^\n]+)/i);
        const revisionTip = tipMatch ? tipMatch[1].trim() : "";

        // Problem description content (strip out starter and model code for the main description)
        let problemDesc = section.replace(/^#{2,4}[^\n]*\n/, "");
        problemDesc = problemDesc.split(/\*\*Starter Template\*\*:/i)[0];
        problemDesc = problemDesc.split(/\*\*Model Answer Outline\*\*:/i)[0];

        html += `
          <div class="interview-question-card coding-card" id="q-card-${idx}">
            <div class="question-card-header">
              <div class="card-badge-group">
                <span class="question-badge badge-coding"><i data-lucide="code-2"></i> Question ${idx + 1} • Coding Challenge</span>
                ${complexityStr ? `<span class="badge-pill badge-complexity"><i data-lucide="cpu"></i> ${escapeHtml(complexityStr)}</span>` : ""}
                ${targetConcept ? `<span class="badge-pill badge-job">${escapeHtml(targetConcept)}</span>` : ""}
              </div>
              <span class="role-tag">${escapeHtml(role)} • ${escapeHtml(level)}</span>
            </div>

            <div class="question-main-content">
              <h4 class="question-title-text">${escapeHtml(titleClean)}</h4>
              ${marked.parse(problemDesc)}
            </div>

            <!-- Interactive Code Sandbox -->
            <div class="interactive-code-panel">
              <div class="code-panel-header">
                <label class="code-panel-label"><i data-lucide="terminal"></i> Write Your Code Solution:</label>
                <span class="code-helper-text">Draft your implementation below</span>
              </div>
              <textarea class="candidate-code-textarea" rows="8" spellcheck="false" placeholder="# Type or paste your solution here...">${escapeHtml(starterCode || "")}</textarea>
              
              <div class="answer-actions-bar">
                <button class="action-btn btn-primary btn-eval-code" data-q-title="${escapeHtml(titleClean)}">
                  <i data-lucide="play"></i> Evaluate Code & Complexity
                </button>
                ${modelCode ? `
                  <button class="action-btn btn-secondary btn-toggle-model">
                    <i data-lucide="code"></i> View Optimal Solution
                  </button>
                ` : ""}
              </div>

              <div class="answer-eval-result" style="display:none;"></div>
            </div>

            ${modelCode ? `
              <div class="model-answer-wrapper" style="display:none;">
                <div class="model-answer-header">
                  <i data-lucide="check-circle-2"></i> Optimal Production Solution
                </div>
                <div class="model-answer-body">
                  <pre><code>${escapeHtml(modelCode)}</code></pre>
                  ${complexityStr ? `<p style="margin-top:0.6rem; color:#93c5fd;"><strong>Complexity:</strong> ${escapeHtml(complexityStr)}</p>` : ""}
                  ${revisionTip ? `<p style="margin-top:0.4rem; color:#fcd34d;"><strong>Tip:</strong> ${escapeHtml(revisionTip)}</p>` : ""}
                </div>
              </div>
            ` : ""}
          </div>
        `;

      } else {
        // --- 3. SYSTEM DESIGN / SCENARIO / CONCEPT QUESTION ---
        const titleClean = titleLine.replace(/\[Scenario\]/i, "").trim();

        let mainQuestionContent = section;
        let modelAnswerContent = "";
        const modelSplit = section.split(/(?=#{2,4}\s*Model Answer Outline|\*\*Model Answer Outline\*\*)/i);
        if (modelSplit.length > 1) {
          mainQuestionContent = modelSplit[0];
          modelAnswerContent = modelSplit.slice(1).join("\n");
        }

        html += `
          <div class="interview-question-card" id="q-card-${idx}">
            <div class="question-card-header">
              <div class="card-badge-group">
                <span class="question-badge badge-scenario"><i data-lucide="layers"></i> Question ${idx + 1} • Scenario & Design</span>
                ${targetConcept ? `<span class="badge-pill badge-job">${escapeHtml(targetConcept)}</span>` : ""}
              </div>
              <span class="role-tag">${escapeHtml(role)} • ${escapeHtml(level)}</span>
            </div>

            <div class="question-main-content">
              <h4 class="question-title-text">${escapeHtml(titleClean)}</h4>
              ${marked.parse(mainQuestionContent.replace(/^#{2,4}[^\n]*\n/, ""))}
            </div>

            <div class="interactive-answer-panel">
              <div class="answer-panel-header">
                <label class="answer-panel-label"><i data-lucide="pen-tool"></i> Practice Your Response:</label>
                <span class="answer-helper-text">Type how you would explain this technical scenario in an interview</span>
              </div>
              <textarea class="candidate-answer-textarea" rows="4" placeholder="Draft your answer here (e.g. system design choices, architecture trade-offs, debugging approach)..."></textarea>
              
              <div class="answer-actions-bar">
                <button class="action-btn btn-primary btn-eval-answer" data-q-title="${escapeHtml(titleClean)}">
                  <i data-lucide="award"></i> Evaluate My Answer
                </button>
                ${modelAnswerContent ? `
                  <button class="action-btn btn-secondary btn-toggle-model">
                    <i data-lucide="eye"></i> View Model Answer
                  </button>
                ` : ""}
              </div>

              <div class="answer-eval-result" style="display:none;"></div>
            </div>

            ${modelAnswerContent ? `
              <div class="model-answer-wrapper" style="display:none;">
                <div class="model-answer-header">
                  <i data-lucide="check-circle-2"></i> Model Answer & Recommended Breakdown
                </div>
                <div class="model-answer-body">
                  ${marked.parse(modelAnswerContent)}
                </div>
              </div>
            ` : ""}
          </div>
        `;
      }
    });
  } else {
    // Direct markdown fallback
    html += marked.parse(prepMarkdown);
  }

  // Universal Custom Question Evaluation Sandbox
  html += `
    <div class="universal-eval-sandbox panel-card">
      <div class="sandbox-header">
        <i data-lucide="message-square-plus"></i>
        <h3>Practice Any Domain Question or Resume Doubt</h3>
      </div>
      <p class="sandbox-desc">Want to test your answer to a custom interview question or project topic? Enter the question below to receive an instant hiring manager assessment.</p>
      
      <div class="field-wrapper">
        <label for="custom-q-input">Question or Technical Topic</label>
        <input type="text" id="custom-q-input" class="text-input" placeholder="e.g. How does dependency injection work in Spring Boot? or Explain your database indexing strategy.">
      </div>
      <div class="field-wrapper">
        <label for="custom-a-input">Your Answer</label>
        <textarea id="custom-a-input" class="textarea-input" rows="4" placeholder="Type how you would explain this concept or project experience in an interview..."></textarea>
      </div>
      <div class="button-row">
        <button class="action-btn btn-primary" id="btn-custom-eval">
          <i data-lucide="award"></i> Evaluate Custom Answer
        </button>
      </div>
      <div id="custom-eval-result" class="answer-eval-result" style="display:none;"></div>
    </div>
  `;

  return html;
}

function extractCorrectOptionFromSection(section, explanation = "") {
  const patterns = [
    /(?:Correct Option|Correct Answer|Correct Choice|Answer|Correct)[\s*:]+(?:Option\s*)?[*`'"(]*([A-D])(?:\)|\b|[*`'"]|$)/i,
    /\*\*Correct Option\*\*[\s*:]+[*`'"(]*([A-D])/i,
    /\*\*Correct Answer\*\*[\s*:]+[*`'"(]*([A-D])/i,
    /Correct Option[\s*:]+[*`'"(]*([A-D])/i,
    /(?:^|\n)\s*[-*]?\s*Correct Option:\s*[*`'"(]*([A-D])/i,
    /(?:The\s+)?correct\s+(?:option|answer|choice)\s+is\s+[*`'"(]*([A-D])/i,
    /Option\s+([A-D])\s+is\s+correct/i,
  ];
  for (const p of patterns) {
    const m = section.match(p);
    if (m && m[1]) return m[1].toUpperCase();
  }
  if (explanation) {
    const explPatterns = [
      /(?:The\s+)?correct\s+(?:option|answer|choice)\s+is\s+[*`'"(]*([A-D])/i,
      /Option\s+([A-D])\s+is\s+(?:correct|the\s+right|preferred)/i,
      /([A-D])\s+is\s+correct/i,
    ];
    for (const ep of explPatterns) {
      const em = explanation.match(ep);
      if (em && em[1]) return em[1].toUpperCase();
    }
  }
  return "";
}

function attachInterviewInteractiveHandlers(role, level) {
  // 1. Handlers for Interactive MCQs
  document.querySelectorAll(".mcq-options-container").forEach((container) => {
    let correctLetter = container.getAttribute("data-correct")?.toUpperCase() || "";
    const buttons = container.querySelectorAll(".mcq-option-btn");
    const parentCard = container.closest(".interview-question-card");
    const feedbackBox = parentCard ? parentCard.querySelector(".mcq-feedback-box") : null;
    const feedbackHeader = feedbackBox ? feedbackBox.querySelector(".feedback-header") : null;

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        // Disable further clicking once an option is picked
        buttons.forEach((b) => b.classList.add("disabled"));
        const chosenLetter = btn.getAttribute("data-letter")?.toUpperCase();

        // Fallback: If correctLetter was empty, attempt deduction from feedbackBox text
        if (!correctLetter && feedbackBox) {
          const fbText = feedbackBox.textContent || "";
          const fbMatch = fbText.match(/(?:Option|Choice)\s+([A-D])\s+(?:is|correctly|provides)/i) || fbText.match(/correct\s+(?:option|answer)\s+is\s+([A-D])/i);
          if (fbMatch && fbMatch[1]) correctLetter = fbMatch[1].toUpperCase();
        }

        const isCorrect = chosenLetter === correctLetter;

        if (isCorrect) {
          btn.classList.add("correct");
          if (feedbackBox) {
            feedbackBox.className = "mcq-feedback-box correct-box";
            if (feedbackHeader) {
              feedbackHeader.className = "feedback-header text-correct";
              feedbackHeader.innerHTML = `<i data-lucide="check-circle-2"></i> Correct! Option ${chosenLetter} is the right answer.`;
            }
          }
        } else {
          btn.classList.add("incorrect");
          // Highlight the correct answer in green
          if (correctLetter) {
            buttons.forEach((b) => {
              if (b.getAttribute("data-letter")?.toUpperCase() === correctLetter) {
                b.classList.add("correct");
              }
            });
          }
          if (feedbackBox) {
            feedbackBox.className = "mcq-feedback-box incorrect-box";
            if (feedbackHeader) {
              feedbackHeader.className = "feedback-header text-incorrect";
              const targetAnswerDisplay = correctLetter ? `Option ${correctLetter}` : "detailed in the explanation below";
              feedbackHeader.innerHTML = `<i data-lucide="x-circle"></i> Incorrect (You selected ${chosenLetter}) — Correct Answer: ${targetAnswerDisplay}`;
            }
          }
        }
        if (feedbackBox) feedbackBox.style.display = "block";
        if (window.lucide) lucide.createIcons();
      });
    });
  });

  // 2. Handlers for Coding Challenges & Code Evaluation
  document.querySelectorAll(".coding-card").forEach((card) => {
    const evalCodeBtn = card.querySelector(".btn-eval-code");
    const codeTextarea = card.querySelector(".candidate-code-textarea");
    const evalResultBox = card.querySelector(".answer-eval-result");
    const toggleBtn = card.querySelector(".btn-toggle-model");
    const modelWrapper = card.querySelector(".model-answer-wrapper");

    if (toggleBtn && modelWrapper) {
      toggleBtn.addEventListener("click", () => {
        const isHidden = modelWrapper.style.display === "none";
        modelWrapper.style.display = isHidden ? "block" : "none";
        toggleBtn.innerHTML = isHidden
          ? `<i data-lucide="eye-off"></i> Hide Model Solution`
          : `<i data-lucide="code"></i> View Optimal Solution`;
        if (window.lucide) lucide.createIcons();
      });
    }

    if (evalCodeBtn && codeTextarea && evalResultBox) {
      evalCodeBtn.addEventListener("click", async () => {
        const questionTitle = evalCodeBtn.getAttribute("data-q-title") || "Coding Challenge";
        const code = codeTextarea.value.trim();

        if (!code) {
          alert("Please write your code solution before requesting evaluation.");
          codeTextarea.focus();
          return;
        }

        evalCodeBtn.innerHTML = `<span>Evaluating code...</span>`;
        evalCodeBtn.disabled = true;
        evalResultBox.style.display = "block";
        evalResultBox.innerHTML = `<div class="eval-loading"><div class="spinner-wheel-sm"></div><span>Analyzing algorithmic correctness, edge cases, and time/space complexity...</span></div>`;

        try {
          const res = await fetch("/api/evaluate-interview-answer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              question: questionTitle + " (Coding Challenge)",
              user_answer: code,
              topic: role + " Coding Problem",
              level: level,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Evaluation failed");

          evalResultBox.innerHTML = `
            <div class="evaluation-report-content">
              ${marked.parse(data.feedback || "")}
            </div>
          `;
        } catch (err) {
          evalResultBox.innerHTML = `<p style="color:#ef4444;">Evaluation error: ${err.message}</p>`;
        } finally {
          evalCodeBtn.innerHTML = `<i data-lucide="play"></i> Evaluate Code & Complexity`;
          evalCodeBtn.disabled = false;
          if (window.lucide) lucide.createIcons();
        }
      });
    }
  });

  // 3. Handlers for Scenario / Concept cards
  document.querySelectorAll(".interview-question-card:not(.coding-card):not(.mcq-card)").forEach((card) => {
    const evalBtn = card.querySelector(".btn-eval-answer");
    const toggleBtn = card.querySelector(".btn-toggle-model");
    const textarea = card.querySelector(".candidate-answer-textarea");
    const evalResultBox = card.querySelector(".answer-eval-result");
    const modelWrapper = card.querySelector(".model-answer-wrapper");

    if (toggleBtn && modelWrapper) {
      toggleBtn.addEventListener("click", () => {
        const isHidden = modelWrapper.style.display === "none";
        modelWrapper.style.display = isHidden ? "block" : "none";
        toggleBtn.innerHTML = isHidden
          ? `<i data-lucide="eye-off"></i> Hide Model Answer`
          : `<i data-lucide="eye"></i> View Model Answer`;
        if (window.lucide) lucide.createIcons();
      });
    }

    if (evalBtn && textarea && evalResultBox) {
      evalBtn.addEventListener("click", async () => {
        const questionTitle = evalBtn.getAttribute("data-q-title") || "Interview Question";
        const answer = textarea.value.trim();

        if (!answer) {
          alert("Please type your response in the answer box before requesting an evaluation.");
          textarea.focus();
          return;
        }

        evalBtn.innerHTML = `<span>Evaluating answer...</span>`;
        evalBtn.disabled = true;
        evalResultBox.style.display = "block";
        evalResultBox.innerHTML = `<div class="eval-loading"><div class="spinner-wheel-sm"></div><span>Analyzing answer depth, technical clarity, and trade-offs...</span></div>`;

        try {
          const res = await fetch("/api/evaluate-interview-answer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              question: questionTitle,
              user_answer: answer,
              topic: role,
              level: level,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Evaluation failed");

          evalResultBox.innerHTML = `
            <div class="evaluation-report-content">
              ${marked.parse(data.feedback || "")}
            </div>
          `;
        } catch (err) {
          evalResultBox.innerHTML = `<p style="color:#ef4444;">Evaluation error: ${err.message}</p>`;
        } finally {
          evalBtn.innerHTML = `<i data-lucide="award"></i> Evaluate My Answer`;
          evalBtn.disabled = false;
          if (window.lucide) lucide.createIcons();
        }
      });
    }
  });

  // 4. Handler for universal custom sandbox
  const customEvalBtn = document.getElementById("btn-custom-eval");
  const customQInput = document.getElementById("custom-q-input");
  const customAInput = document.getElementById("custom-a-input");
  const customResultBox = document.getElementById("custom-eval-result");

  if (customEvalBtn && customQInput && customAInput && customResultBox) {
    customEvalBtn.addEventListener("click", async () => {
      const q = customQInput.value.trim();
      const a = customAInput.value.trim();

      if (!q) {
        alert("Please specify the question or technical topic.");
        customQInput.focus();
        return;
      }
      if (!a) {
        alert("Please write your answer to evaluate.");
        customAInput.focus();
        return;
      }

      customEvalBtn.innerHTML = `<span>Evaluating...</span>`;
      customEvalBtn.disabled = true;
      customResultBox.style.display = "block";
      customResultBox.innerHTML = `<div class="eval-loading"><div class="spinner-wheel-sm"></div><span>Evaluating candidate response...</span></div>`;

      try {
        const res = await fetch("/api/evaluate-interview-answer", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            user_answer: a,
            topic: role || "Technical Architecture",
            level: level || "Fresher",
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Evaluation failed");

        customResultBox.innerHTML = `
          <div class="evaluation-report-content">
            ${marked.parse(data.feedback || "")}
          </div>
        `;
      } catch (err) {
        customResultBox.innerHTML = `<p style="color:#ef4444;">Evaluation error: ${err.message}</p>`;
      } finally {
        customEvalBtn.innerHTML = `<i data-lucide="award"></i> Evaluate Custom Answer`;
        customEvalBtn.disabled = false;
        if (window.lucide) lucide.createIcons();
      }
    });
  }

  if (window.lucide) lucide.createIcons();
}

// Helper
function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
