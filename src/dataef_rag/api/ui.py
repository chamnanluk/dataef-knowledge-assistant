"""Self-contained modern Web UI for DataEF Knowledge Assistant."""

from __future__ import annotations

UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DataEF Knowledge Assistant</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: #eff6ff;
      --ok-bg: #ecfdf5;
      --ok-text: #047857;
      --warn-bg: #fffbeb;
      --warn-text: #b45309;
      --err-bg: #fef2f2;
      --err-text: #b91c1c;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      overflow: hidden;
    }
    /* Sidebar */
    .sidebar {
      width: 320px;
      min-width: 280px;
      background: var(--surface);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      padding: 1.25rem;
      gap: 1.1rem;
      overflow-y: auto;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.65rem;
    }
    .brand-logo {
      width: 34px;
      height: 34px;
      border-radius: 10px;
      background: linear-gradient(135deg, #2563eb, #0ea5e9);
      color: #fff;
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 0.95rem;
      flex-shrink: 0;
    }
    .brand h1 {
      font-size: 1.05rem;
      margin: 0;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .brand-sub {
      font-size: 0.75rem;
      color: var(--muted);
    }
    .status-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 0.75rem;
      display: grid;
      gap: 0.45rem;
      font-size: 0.8rem;
    }
    .status-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      background: var(--surface);
      border: 1px solid var(--border);
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10b981;
    }
    .section-title {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 700;
      margin: 0 0 0.45rem 0;
    }
    .panel {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 0.85rem;
      background: var(--surface);
    }
    label {
      display: block;
      font-size: 0.78rem;
      font-weight: 600;
      margin-bottom: 0.3rem;
      color: var(--text);
    }
    input[type="text"], select {
      width: 100%;
      padding: 0.5rem 0.65rem;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.85rem;
      background: var(--surface);
      color: var(--text);
      outline: none;
    }
    input[type="text"]:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    .quick-paths {
      display: flex;
      gap: 0.35rem;
      flex-wrap: wrap;
      margin: 0.45rem 0 0.65rem;
    }
    .chip {
      font-size: 0.72rem;
      padding: 0.2rem 0.5rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      cursor: pointer;
    }
    .chip:hover { border-color: var(--accent); color: var(--accent); }
    .btn {
      width: 100%;
      padding: 0.55rem 0.85rem;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .btn:hover { background: var(--accent-hover); }
    .btn:disabled { opacity: 0.6; cursor: not-allowed; }
    .btn-ghost {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 0.35rem 0.65rem;
      border-radius: 8px;
      font-size: 0.78rem;
      cursor: pointer;
    }
    .btn-ghost:hover { color: var(--text); border-color: #cbd5e1; }
    .ingest-status {
      margin-top: 0.55rem;
      font-size: 0.76rem;
      color: var(--muted);
      background: var(--surface-2);
      padding: 0.45rem 0.6rem;
      border-radius: 8px;
      word-break: break-word;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.55rem;
    }
    .sidebar-footer {
      margin-top: auto;
      padding-top: 0.5rem;
      border-top: 1px solid var(--border);
      display: flex;
      gap: 0.75rem;
      font-size: 0.78rem;
    }
    .sidebar-footer a { color: var(--accent); text-decoration: none; }
    .sidebar-footer a:hover { text-decoration: underline; }

    /* Main Chat Workspace */
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    .topbar {
      height: 54px;
      padding: 0 1.5rem;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .topbar-title {
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--text);
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 1.1rem;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
    }
    .empty-state {
      margin: auto 0;
      text-align: center;
      padding: 2rem 1rem;
    }
    .empty-state h2 {
      font-size: 1.35rem;
      margin: 0 0 0.4rem;
      letter-spacing: -0.02em;
    }
    .empty-state p {
      color: var(--muted);
      font-size: 0.92rem;
      margin: 0 0 1.25rem;
    }
    .suggestions {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 0.5rem;
    }
    .suggestion-btn {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.5rem 0.95rem;
      font-size: 0.84rem;
      color: var(--text);
      cursor: pointer;
      box-shadow: var(--shadow);
      transition: border-color 0.15s, transform 0.1s;
    }
    .suggestion-btn:hover {
      border-color: var(--accent);
      color: var(--accent);
      transform: translateY(-1px);
    }
    .msg-user {
      align-self: flex-end;
      max-width: 78%;
      background: var(--accent);
      color: #fff;
      padding: 0.7rem 1rem;
      border-radius: 14px 14px 4px 14px;
      font-size: 0.92rem;
      line-height: 1.45;
      box-shadow: var(--shadow);
    }
    .msg-assistant {
      align-self: flex-start;
      width: 100%;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.15rem;
      box-shadow: var(--shadow);
    }
    .msg-meta {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.6rem;
      flex-wrap: wrap;
    }
    .badge {
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok-text); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-text); }
    .badge-err { background: var(--err-bg); color: var(--err-text); }
    .latency { font-size: 0.74rem; color: var(--muted); }
    .answer-text {
      font-size: 0.94rem;
      line-height: 1.6;
      white-space: pre-wrap;
      color: var(--text);
    }
    .cite-tag {
      display: inline-block;
      background: var(--accent-soft);
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
      padding: 0.05rem 0.35rem;
      border-radius: 5px;
      font-weight: 600;
    }
    details.citations {
      margin-top: 0.85rem;
      border-top: 1px solid var(--border);
      padding-top: 0.65rem;
    }
    details.citations summary {
      cursor: pointer;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      user-select: none;
    }
    .citation-list {
      margin-top: 0.55rem;
      display: grid;
      gap: 0.5rem;
    }
    .citation-item {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.55rem 0.75rem;
      font-size: 0.8rem;
    }
    .citation-header {
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
      font-weight: 600;
      margin-bottom: 0.25rem;
      flex-wrap: wrap;
    }
    .citation-quote {
      color: var(--muted);
      font-size: 0.78rem;
      line-height: 1.4;
      white-space: pre-wrap;
    }
    .raw-json {
      margin-top: 0.5rem;
      background: #0f172a;
      color: #e2e8f0;
      padding: 0.75rem;
      border-radius: 8px;
      font-size: 0.75rem;
      overflow-x: auto;
      white-space: pre-wrap;
    }
    /* Composer */
    .composer-wrap {
      background: var(--surface);
      border-top: 1px solid var(--border);
      padding: 0.85rem 1.5rem;
    }
    .composer {
      max-width: 900px;
      margin: 0 auto;
      display: flex;
      gap: 0.6rem;
      align-items: center;
    }
    .composer input {
      flex: 1;
      padding: 0.75rem 1rem;
      font-size: 0.94rem;
      border-radius: 10px;
      border: 1px solid var(--border);
    }
    .composer button {
      width: auto;
      padding: 0.75rem 1.25rem;
      border-radius: 10px;
    }
    @media (max-width: 820px) {
      body { flex-direction: column; height: auto; overflow: auto; }
      .sidebar { width: 100%; border-right: none; border-bottom: 1px solid var(--border); }
      .main { min-height: 75vh; }
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-logo">DE</div>
      <div>
        <h1>DataEF Knowledge Assistant</h1>
        <div class="brand-sub">Bilingual EN / KM Hybrid RAG</div>
      </div>
    </div>

    <div class="status-card">
      <div class="status-row">
        <span>Status</span>
        <span class="pill"><span class="dot"></span><span id="healthStatus">Checking...</span></span>
      </div>
      <div class="status-row">
        <span>Indexed chunks</span>
        <strong id="countBadge">-</strong>
      </div>
      <div class="status-row">
        <span>Providers</span>
        <span id="providerBadge" class="pill">-</span>
      </div>
    </div>

    <div class="panel">
      <div class="section-title">1. Knowledge Ingestion</div>
      <label for="fileInput">Select file(s) (.pdf, .md, .txt, .yaml)</label>
      <input id="fileInput" type="file" multiple accept=".pdf,.md,.markdown,.txt,.yaml,.yml" style="width:100%;font-size:0.8rem;margin-bottom:0.6rem;" />
      <button id="uploadBtn" class="btn" type="button" onclick="uploadAndIngest()">Upload &amp; Ingest Document</button>

      <details style="margin-top:0.65rem;">
        <summary style="cursor:pointer;font-size:0.76rem;color:var(--muted);font-weight:600;">Or ingest by server path</summary>
        <div style="margin-top:0.45rem;">
          <input id="ingestPath" type="text" value="data/sample_docs" placeholder="data/pdfs/document.pdf" />
          <div class="quick-paths">
            <button class="chip" type="button" onclick="setPath('data/sample_docs')">data/sample_docs</button>
            <button class="chip" type="button" onclick="setPath('data/pdfs')">data/pdfs</button>
          </div>
          <button id="ingestBtn" class="btn-ghost" style="width:100%;" type="button" onclick="ingestDocs()">Ingest Path</button>
        </div>
      </details>

      <details style="margin-top:0.5rem;">
        <summary style="cursor:pointer;font-size:0.76rem;color:var(--muted);font-weight:600;">Or ingest from KhmerCosmos MCP</summary>
        <div style="margin-top:0.45rem;">
          <input id="mcpIngestQuery" type="text" placeholder="Topic (e.g. tax law, data governance)" />
          <button id="mcpIngestBtn" class="btn-ghost" style="width:100%;margin-top:0.45rem;" type="button" onclick="ingestMcp()">Fetch &amp; Ingest from MCP</button>
        </div>
      </details>

      <div id="ingestOut" class="ingest-status">Select a file and click Upload &amp; Ingest Document.</div>
    </div>

    <div class="panel">
      <div class="section-title">2. Retrieval Controls</div>
      <div class="grid-2">
        <div>
          <label for="modeSelect">Mode</label>
          <select id="modeSelect">
            <option value="hybrid" selected>Hybrid (RRF)</option>
            <option value="dense">Dense</option>
            <option value="lexical">Lexical (BM25)</option>
          </select>
        </div>
        <div>
          <label for="langSelect">Language</label>
          <select id="langSelect">
            <option value="">All (EN + KM)</option>
            <option value="en">English (en)</option>
            <option value="km">Khmer (km)</option>
          </select>
        </div>
      </div>
      <div style="margin-top: 0.55rem;">
        <label for="topKSelect">Top-K Evidence</label>
        <select id="topKSelect">
          <option value="3">3 chunks</option>
          <option value="5" selected>5 chunks</option>
          <option value="8">8 chunks</option>
          <option value="10">10 chunks</option>
        </select>
      </div>
      <label style="display:flex;align-items:center;gap:0.45rem;margin-top:0.65rem;font-weight:500;cursor:pointer;">
        <input id="mcpToggle" type="checkbox" />
        <span>Include KhmerCosmos Legal/Finance MCP</span>
      </label>
    </div>

    <div class="sidebar-footer">
      <a href="/docs" target="_blank">API Docs (/docs)</a>
      <a href="/health" target="_blank">Health (/health)</a>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-title">Evidence-Grounded Workspace</div>
      <button class="btn-ghost" type="button" onclick="clearChat()">Clear chat</button>
    </header>

    <div id="messages" class="messages">
      <div id="emptyState" class="empty-state">
        <h2>Ask your indexed knowledge base</h2>
        <p>Answers are strictly grounded in retrieved chunks with verifiable citations and safe abstention.</p>
        <div class="suggestions">
          <button class="suggestion-btn" type="button" onclick="askPreset('what is Data Owner?')">What is Data Owner?</button>
          <button class="suggestion-btn" type="button" onclick="askPreset('Explain NDA, MoU, and SLA')">Explain NDA, MoU, and SLA</button>
          <button class="suggestion-btn" type="button" onclick="askPreset('What are the responsibilities of Data Stewards?')">Data Steward responsibilities</button>
          <button class="suggestion-btn" type="button" onclick="askPreset('ហេតុអ្វីបានជាឯកសារភាសាខ្មែរត្រូវធ្វើស្តង់ដារ Unicode NFC?')">Khmer Unicode NFC policy</button>
        </div>
      </div>
    </div>

    <div class="composer-wrap">
      <form class="composer" onsubmit="event.preventDefault(); ask();">
        <input id="q" type="text" placeholder="Ask a question in English or Khmer..." autocomplete="off" />
        <button id="askBtn" class="btn" type="submit">Ask</button>
      </form>
    </div>
  </main>

  <script>
    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function formatAnswer(text) {
      return escapeHtml(text).replace(/\\[([A-Za-z0-9_:-]+:\\d+)\\]/g, '<span class="cite-tag">[$1]</span>');
    }

    function setPath(p) {
      document.getElementById('ingestPath').value = p;
    }

    function clearChat() {
      const box = document.getElementById('messages');
      const empty = document.getElementById('emptyState');
      box.innerHTML = '';
      if (empty) {
        empty.style.display = 'block';
        box.appendChild(empty);
      }
    }

    async function refreshHealth() {
      try {
        const res = await fetch('/health');
        const data = await res.json();
        document.getElementById('healthStatus').textContent = data.status === 'ok' ? 'Online' : 'Error';
        document.getElementById('countBadge').textContent = data.collection_count;
        document.getElementById('providerBadge').textContent = data.embedding_provider + ' / ' + data.generation_provider;
      } catch (e) {
        document.getElementById('healthStatus').textContent = 'Offline';
      }
    }

    async function uploadAndIngest() {
      const input = document.getElementById('fileInput');
      const out = document.getElementById('ingestOut');
      const btn = document.getElementById('uploadBtn');
      if (!input.files || input.files.length === 0) {
        out.textContent = 'Please select one or more files first.';
        return;
      }
      const formData = new FormData();
      for (const f of input.files) {
        formData.append('files', f);
      }
      btn.disabled = true;
      out.textContent = 'Uploading & indexing ' + input.files.length + ' file(s)...';
      try {
        const res = await fetch('/v1/upload', { method: 'POST', body: formData });
        if (!res.ok) {
          out.textContent = 'Error ' + res.status + ': ' + await res.text();
        } else {
          const d = await res.json();
          out.textContent = 'Scanned: ' + d.documents_scanned + ' | Indexed: ' + d.documents_indexed + ' | Skipped: ' + d.documents_skipped + ' | Chunks: ' + d.chunks_indexed;
          input.value = '';
        }
        await refreshHealth();
      } catch (err) {
        out.textContent = 'Upload failed: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function ingestDocs() {
      const p = document.getElementById('ingestPath').value.trim();
      if (!p) return;
      const btn = document.getElementById('ingestBtn');
      const out = document.getElementById('ingestOut');
      btn.disabled = true;
      out.textContent = 'Ingesting ' + p + '...';
      try {
        const res = await fetch('/v1/ingest', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({paths: [p]})
        });
        if (!res.ok) {
          out.textContent = 'Error ' + res.status + ': ' + await res.text();
        } else {
          const d = await res.json();
          out.textContent = 'Scanned: ' + d.documents_scanned + ' | Indexed: ' + d.documents_indexed + ' | Skipped: ' + d.documents_skipped + ' | Chunks: ' + d.chunks_indexed;
        }
        await refreshHealth();
      } catch (err) {
        out.textContent = 'Request failed: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function ingestMcp() {
      const q = document.getElementById('mcpIngestQuery').value.trim();
      const out = document.getElementById('ingestOut');
      const btn = document.getElementById('mcpIngestBtn');
      if (!q) {
        out.textContent = 'Enter a search topic to fetch from MCP.';
        return;
      }
      btn.disabled = true;
      out.textContent = 'Fetching from KhmerCosmos MCP...';
      try {
        const res = await fetch('/v1/ingest/mcp', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({query: q, top_k: 5})
        });
        if (!res.ok) {
          out.textContent = 'Error ' + res.status + ': ' + await res.text();
        } else {
          const d = await res.json();
          out.textContent = 'MCP Scanned: ' + d.documents_scanned + ' | Indexed: ' + d.documents_indexed + ' | Skipped: ' + d.documents_skipped + ' | Chunks: ' + d.chunks_indexed;
        }
        await refreshHealth();
      } catch (err) {
        out.textContent = 'MCP ingest failed: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    function askPreset(text) {
      document.getElementById('q').value = text;
      ask();
    }

    async function ask() {
      const input = document.getElementById('q');
      const q = input.value.trim();
      if (!q) return;

      const empty = document.getElementById('emptyState');
      if (empty) empty.style.display = 'none';

      const box = document.getElementById('messages');
      const userEl = document.createElement('div');
      userEl.className = 'msg-user';
      userEl.textContent = q;
      box.appendChild(userEl);

      const botEl = document.createElement('div');
      botEl.className = 'msg-assistant';
      botEl.innerHTML = '<div class="msg-meta"><span class="badge badge-ok">Thinking...</span></div><div class="answer-text">Retrieving evidence and generating grounded answer...</div>';
      box.appendChild(botEl);
      box.scrollTop = box.scrollHeight;

      input.value = '';
      const askBtn = document.getElementById('askBtn');
      askBtn.disabled = true;

      const payload = {
        query: q,
        top_k: parseInt(document.getElementById('topKSelect').value, 10),
        mode: document.getElementById('modeSelect').value,
        include_mcp: document.getElementById('mcpToggle').checked
      };
      const lang = document.getElementById('langSelect').value;
      if (lang) payload.language_filter = lang;

      try {
        const res = await fetch('/v1/query', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        if (!res.ok) {
          botEl.innerHTML = '<div class="msg-meta"><span class="badge badge-err">Error ' + res.status + '</span></div><div class="answer-text">' + escapeHtml(await res.text()) + '</div>';
          return;
        }
        const data = await res.json();
        const badge = data.abstained
          ? '<span class="badge badge-warn">Abstained (Low Evidence)</span>'
          : '<span class="badge badge-ok">Grounded</span>';
        const latency = '<span class="latency">' + Number(data.latency_ms).toFixed(0) + ' ms</span>';

        let citationsHtml = '';
        if (data.citations && data.citations.length > 0) {
          const items = data.citations.map(c => {
            const page = c.page_number ? ' · p.' + c.page_number : '';
            const sec = c.section_heading ? ' · ' + escapeHtml(c.section_heading) : '';
            return '<div class="citation-item">' +
              '<div class="citation-header"><span class="cite-tag">[' + escapeHtml(c.chunk_id) + ']</span><span>' + escapeHtml(c.source_path) + sec + page + '</span></div>' +
              '<div class="citation-quote">' + escapeHtml(c.quote) + '</div>' +
              '</div>';
          }).join('');
          citationsHtml = '<details class="citations" open><summary>Citations (' + data.citations.length + ')</summary><div class="citation-list">' + items + '</div></details>';
        }

        const rawHtml = '<details class="citations"><summary>Raw JSON</summary><pre class="raw-json">' + escapeHtml(JSON.stringify(data, null, 2)) + '</pre></details>';
        botEl.innerHTML = '<div class="msg-meta">' + badge + latency + '</div><div class="answer-text">' + formatAnswer(data.answer) + '</div>' + citationsHtml + rawHtml;
      } catch (err) {
        botEl.innerHTML = '<div class="msg-meta"><span class="badge badge-err">Network Error</span></div><div class="answer-text">' + escapeHtml(err.message) + '</div>';
      } finally {
        askBtn.disabled = false;
        box.scrollTop = box.scrollHeight;
        input.focus();
      }
    }

    refreshHealth();
  </script>
</body>
</html>
"""
