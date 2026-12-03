document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const uploadStatus = document.getElementById("upload-status");
  const documentList = document.getElementById("document-list");
  const docCountBadge = document.getElementById("doc-count-badge");

  const toggleHybrid = document.getElementById("toggle-hybrid");
  const toggleRerank = document.getElementById("toggle-rerank");
  const toggleMultiQuery = document.getElementById("toggle-multiquery");
  const topkSlider = document.getElementById("topk-slider");
  const topkVal = document.getElementById("topk-val");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const btnClearKb = document.getElementById("btn-clear-kb");

  const chatMessages = document.getElementById("chat-messages");
  const emptyState = document.getElementById("empty-state");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const modelBadge = document.getElementById("model-badge");

  let chatHistory = [];
  let isStreaming = false;

  // Initialize
  fetchHealth();
  fetchDocuments();

  // ==================== API CALLS ====================
  async function fetchHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.llm_model) {
        modelBadge.textContent = data.llm_model;
      }
    } catch (e) {
      console.error("Health check error:", e);
    }
  }

  async function fetchDocuments() {
    try {
      const res = await fetch("/api/documents");
      const data = await res.json();
      renderDocuments(data.documents || []);
    } catch (e) {
      console.error("Error fetching documents:", e);
    }
  }

  function renderDocuments(docs) {
    docCountBadge.textContent = docs.length;
    if (docs.length === 0) {
      documentList.innerHTML = `<li class="empty-docs">No documents indexed yet.</li>`;
      return;
    }

    documentList.innerHTML = "";
    docs.forEach(doc => {
      const li = document.createElement("li");
      li.className = "doc-item";

      const info = document.createElement("div");
      info.className = "doc-info";

      const badge = document.createElement("span");
      badge.className = "doc-badge";
      badge.textContent = doc.file_type || "FILE";

      const name = document.createElement("span");
      name.className = "doc-name";
      name.title = doc.filename;
      name.textContent = doc.filename;

      const meta = document.createElement("span");
      meta.className = "doc-meta";
      meta.textContent = `${doc.num_child_chunks || 0} chunks`;

      info.appendChild(badge);
      info.appendChild(name);
      info.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.className = "btn-del-doc";
      delBtn.title = "Delete document";
      delBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>`;
      delBtn.onclick = () => deleteDocument(doc.filename);

      li.appendChild(info);
      li.appendChild(delBtn);
      documentList.appendChild(li);
    });
  }

  async function deleteDocument(filename) {
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE"
      });
      if (res.ok) {
        await fetchDocuments();
      }
    } catch (e) {
      console.error("Failed to delete document:", e);
    }
  }

  async function uploadFiles(files) {
    if (!files || files.length === 0) return;

    uploadStatus.className = "upload-status";
    uploadStatus.textContent = `Ingesting & indexing ${files.length} file(s)...`;
    uploadStatus.classList.remove("hidden");

    const formData = new FormData();
    for (const file of files) {
      formData.append("files", file);
    }

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData
      });
      const data = await res.json();

      if (data.errors && data.errors.length > 0) {
        const errText = data.errors.map(e => `${e.filename}: ${e.error}`).join("; ");
        uploadStatus.className = "upload-status error";
        uploadStatus.textContent = `Error: ${errText}`;
      } else {
        uploadStatus.className = "upload-status";
        uploadStatus.textContent = `Successfully indexed ${data.indexed.length} file(s).`;
        setTimeout(() => uploadStatus.classList.add("hidden"), 4000);
      }
      await fetchDocuments();
    } catch (e) {
      uploadStatus.className = "upload-status error";
      uploadStatus.textContent = `Upload failed: ${e.message}`;
    }
  }

  // ==================== DRAG & DROP ====================
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    uploadFiles(e.target.files);
    fileInput.value = "";
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    uploadFiles(e.dataTransfer.files);
  });

  // ==================== SETTINGS ====================
  topkSlider.addEventListener("input", () => {
    topkVal.textContent = topkSlider.value;
  });

  btnClearChat.addEventListener("click", () => {
    chatHistory = [];
    chatMessages.innerHTML = "";
    chatMessages.appendChild(emptyState);
    emptyState.style.display = "block";
  });

  btnClearKb.addEventListener("click", async () => {
    if (!confirm("Remove all indexed documents from the knowledge base?")) return;
    await fetch("/api/clear", { method: "POST" });
    await fetchDocuments();
  });

  // ==================== CHAT STREAMING ====================
  chatInput.addEventListener("input", function () {
    this.style.height = "auto";
    this.style.height = Math.min(this.scrollHeight, 140) + "px";
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming) chatForm.dispatchEvent(new Event("submit"));
    }
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = chatInput.value.trim();
    if (!query || isStreaming) return;

    chatInput.value = "";
    chatInput.style.height = "auto";
    emptyState.style.display = "none";

    appendUserMessage(query);
    const assistantContainer = createAssistantMessageContainer();
    isStreaming = true;
    sendBtn.disabled = true;

    let accumulatedText = "";
    let retrievedSources = [];

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: query,
          history: chatHistory,
          top_k: parseInt(topkSlider.value, 10),
          use_hybrid: toggleHybrid.checked,
          use_reranker: toggleRerank.checked,
          use_multi_query: toggleMultiQuery.checked
        })
      });

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep incomplete line

        for (const line of lines) {
          if (!line.trim()) continue;
          try {
            const event = JSON.parse(line);
            if (event.type === "metadata") {
              retrievedSources = event.sources || [];
            } else if (event.type === "token") {
              accumulatedText += event.content;
              renderAssistantText(assistantContainer.contentEl, accumulatedText, true);
              scrollToBottom();
            } else if (event.type === "done") {
              renderAssistantText(assistantContainer.contentEl, accumulatedText, false);
              renderMetaAndSources(
                assistantContainer.bubbleEl,
                retrievedSources,
                event.guardrails,
                event.evaluation
              );
              scrollToBottom();
            }
          } catch (err) {
            console.error("Failed parsing stream line:", err, line);
          }
        }
      }

      // Update chat history
      chatHistory.push({ role: "user", content: query });
      chatHistory.push({ role: "assistant", content: accumulatedText });
    } catch (err) {
      assistantContainer.contentEl.innerHTML = `<span style="color: var(--danger);">Error: ${err.message}</span>`;
    } finally {
      isStreaming = false;
      sendBtn.disabled = false;
      chatInput.focus();
    }
  });

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "message-row user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function createAssistantMessageContainer() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const contentEl = document.createElement("div");
    contentEl.className = "msg-content";
    contentEl.innerHTML = `<span class="typing-cursor"></span>`;

    bubble.appendChild(contentEl);
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();

    return { rowEl: row, bubbleEl: bubble, contentEl };
  }

  function renderAssistantText(el, rawText, isTyping) {
    let html = typeof marked !== "undefined" ? marked.parse(rawText) : rawText.replace(/\n/g, "<br>");
    // Convert inline citations like [filename.pdf, p. 4] into subtle pills
    html = html.replace(/\[([^\]\n]+?\.(?:pdf|docx|doc|txt|md|csv|xlsx|xls|html|htm)[^\]\n]*)\]/gi, '<span class="citation-pill">[$1]</span>');
    // Also catch general [Source, Section/Sheet: ...]
    html = html.replace(/\[([^\]]+?,\s*(?:p\.|page|Section|Sheet)[^\]]+)\]/gi, '<span class="citation-pill">[$1]</span>');

    if (isTyping) {
      html += `<span class="typing-cursor"></span>`;
    }
    el.innerHTML = html;
  }

  function renderMetaAndSources(bubbleEl, sources, guardrails, evaluation) {
    const metaBar = document.createElement("div");
    metaBar.className = "msg-meta-bar";

    const badge = document.createElement("span");
    badge.className = "grounding-badge";
    const statusText = evaluation && evaluation.is_refusal 
      ? "Grounded Refusal (Zero Hallucination)" 
      : `Grounded • ${sources.length} Sources`;
    badge.textContent = statusText;
    metaBar.appendChild(badge);

    if (guardrails && guardrails.faithfulness_score !== undefined) {
      const scoreSpan = document.createElement("span");
      scoreSpan.style.color = "var(--text-muted)";
      scoreSpan.textContent = `Faithfulness: ${(guardrails.faithfulness_score * 100).toFixed(0)}%`;
      metaBar.appendChild(scoreSpan);
    }

    bubbleEl.appendChild(metaBar);

    if (sources && sources.length > 0) {
      const accordion = document.createElement("div");
      accordion.className = "sources-accordion";

      const toggleBtn = document.createElement("button");
      toggleBtn.className = "sources-toggle";
      toggleBtn.innerHTML = `<span>Sources & Retrieved Context (${sources.length})</span> <span>▾</span>`;

      const listEl = document.createElement("div");
      listEl.className = "sources-list hidden";

      toggleBtn.onclick = () => {
        listEl.classList.toggle("hidden");
        toggleBtn.querySelector("span:last-child").textContent = listEl.classList.contains("hidden") ? "▾" : "▴";
      };

      sources.forEach((src, idx) => {
        const card = document.createElement("div");
        card.className = "source-card";

        const loc = src.page_number 
          ? `p. ${src.page_number}` 
          : (src.sheet_name ? `Sheet: ${src.sheet_name}` : src.section_heading);
        const scoreVal = src.rerank_score !== undefined 
          ? `Rerank: ${(src.rerank_score * 100).toFixed(1)}%` 
          : `Score: ${((src.score || 0) * 100).toFixed(1)}%`;

        card.innerHTML = `
          <div class="source-card-header">
            <span>#${idx + 1} ${src.source_filename} (${loc})</span>
            <span class="source-score">${scoreVal}</span>
          </div>
          <div class="source-snippet">${escapeHtml(src.parent_text || src.child_text || "")}</div>
        `;
        listEl.appendChild(card);
      });

      accordion.appendChild(toggleBtn);
      accordion.appendChild(listEl);
      bubbleEl.appendChild(accordion);
    }
  }

  function escapeHtml(unsafe) {
    return unsafe
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }
});
