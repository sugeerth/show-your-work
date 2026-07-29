// app.js — wires the glass-box UI to the shared rag-core pipeline.
import {
  chunkDocuments, retrieve, rerank, pca2d, cosine,
  assemblePrompt, generateExtractive, evalScores, overlapTerms,
} from "./rag-core.js";
import { initEmbedder, embed, embedderMode } from "./embeddings.js";
import { CORPUS, SAMPLE_QUESTIONS } from "./corpus.js";

const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = (s) => (s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => Math.round(x * 100);

// ---- app state ----
const state = {
  docs: CORPUS.map((d) => ({ ...d })),
  chunks: [],
  chunkVecs: [],
  dim: 256,
  ready: false,
  params: { chunkWords: 55, topK: 4, useRerank: true },
  lastResult: null,
};

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------
async function boot() {
  setupTheme();
  setupControls();
  setupSampleChips();
  setupCorpusEditor();

  const info = await initEmbedder((p) => {
    $("#encoderBadge").innerHTML = `encoder: <b>${esc(p.status)}</b>`;
  });
  state.dim = info.dim;
  $("#encoderBadge").innerHTML =
    info.mode === "semantic"
      ? 'encoder: <b>MiniLM (semantic, in-browser)</b>'
      : 'encoder: <b>lexical fallback (offline)</b>';

  await rebuildIndex();
  state.ready = true;
  $("#askBtn").disabled = false;
  // run one example so the page is alive on load
  $("#q").value = SAMPLE_QUESTIONS[0].q;
  await runQuery(SAMPLE_QUESTIONS[0].q);
}

// (Re)chunk + (re)embed the whole corpus.
async function rebuildIndex() {
  state.chunks = chunkDocuments(state.docs, { chunkWords: state.params.chunkWords, overlapWords: 15 });
  $("#indexBadge").innerHTML = `index: <b>${state.chunks.length} chunks · ${state.docs.length} docs</b>`;
  state.chunkVecs = await embed(state.chunks.map((c) => c.text));
}

// ---------------------------------------------------------------------------
// the pipeline
// ---------------------------------------------------------------------------
async function runQuery(question) {
  if (!question || !question.trim()) return;
  question = question.trim();
  const btn = $("#askBtn");
  btn.disabled = true; btn.dataset.label = btn.textContent; btn.innerHTML = '<span class="spin"></span> Running';

  // 1. chunk (already built) — render
  renderChunks(question);

  // 2. embed query
  const [qVec] = await embed([question]);

  // 3. retrieve a candidate pool
  const poolSize = Math.min(state.chunks.length, Math.max(state.params.topK * 2, 6));
  const pool = retrieve(qVec, state.chunkVecs, poolSize).map((r) => ({
    ...r, text: state.chunks[r.index].text, chunk: state.chunks[r.index],
  }));
  renderMap(qVec, pool);
  renderRetrieve(question, pool);

  // 4. rerank -> final contexts
  let ranked;
  if (state.params.useRerank) {
    ranked = rerank(question, pool);
  } else {
    ranked = pool.map((p) => ({ ...p, rerankScore: p.score, baseScore: p.score }));
  }
  const finalCtx = ranked.slice(0, state.params.topK);
  renderRerank(pool, ranked, finalCtx);

  // 5. assemble prompt
  const contexts = finalCtx.map((c) => ({ text: c.chunk.text, docTitle: c.chunk.docTitle }));
  const prompt = assemblePrompt({ question, contexts });
  renderPrompt(prompt);

  // 6. generate (keyless extractive stand-in for Grok 4.3 / Nemotron)
  const gen = generateExtractive(question, contexts);
  renderAnswer(gen, contexts, prompt);

  // 7. evaluate
  const gold = SAMPLE_QUESTIONS.find((s) => s.q.toLowerCase() === question.toLowerCase())?.gold;
  const scores = evalScores({
    question, answer: gen.answer, contexts, citations: gen.citations,
    retrievedScores: finalCtx.map((c) => c.rerankScore), gold,
  });
  renderScorecard(scores, !!gold);

  state.lastResult = { question, prompt, gen, scores, contexts };
  btn.disabled = false; btn.textContent = btn.dataset.label || "Ask";
}

// ---------------------------------------------------------------------------
// renderers
// ---------------------------------------------------------------------------
function highlight(text, question) {
  const terms = new Set(overlapTerms(question, text));
  if (!terms.size) return esc(text);
  return esc(text).replace(/\b([a-zA-Z0-9]+)\b/g, (m) =>
    terms.has(m.toLowerCase()) ? `<mark>${m}</mark>` : m);
}

function renderChunks(question) {
  const box = $("#chunksOut"); box.innerHTML = "";
  $("#chunkStat").textContent = `${state.chunks.length} chunks`;
  state.chunks.slice(0, 10).forEach((c) => {
    const d = el("div", "chunk");
    d.innerHTML = `<div class="meta"><span>${esc(c.docTitle)}</span><span>${c.id} · ${c.wordCount}w</span></div>${highlight(c.text, question)}`;
    box.appendChild(d);
  });
  if (state.chunks.length > 10) box.appendChild(el("div", "stage-sub", `… and ${state.chunks.length - 10} more chunks in the index`));
}

function renderMap(qVec, pool) {
  const canvas = $("#mapCanvas");
  const hitIdx = new Set(pool.map((p) => p.index));
  const vectors = [...state.chunkVecs, Array.from(qVec)];
  const coords = pca2d(vectors);
  const qCoord = coords[coords.length - 1];
  const chunkCoords = coords.slice(0, -1);

  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const xs = coords.map((c) => c[0]), ys = coords.map((c) => c[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const pad = 26;
  const sx = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (W - 2 * pad);
  const sy = (y) => pad + ((y - minY) / (maxY - minY || 1)) * (H - 2 * pad);
  const css = getComputedStyle(document.documentElement);
  const cInk = css.getPropertyValue("--ink-soft").trim();
  const cHit = css.getPropertyValue("--accent").trim();
  const cQ = css.getPropertyValue("--bad").trim();

  // draw lines from query to hits
  ctx.strokeStyle = css.getPropertyValue("--line").trim();
  pool.forEach((p) => {
    const cc = chunkCoords[p.index];
    ctx.beginPath(); ctx.moveTo(sx(qCoord[0]), sy(qCoord[1])); ctx.lineTo(sx(cc[0]), sy(cc[1])); ctx.stroke();
  });
  // chunks
  chunkCoords.forEach((c, i) => {
    ctx.beginPath();
    ctx.fillStyle = hitIdx.has(i) ? cHit : cInk;
    ctx.globalAlpha = hitIdx.has(i) ? 1 : 0.5;
    ctx.arc(sx(c[0]), sy(c[1]), hitIdx.has(i) ? 6 : 4, 0, Math.PI * 2); ctx.fill();
  });
  ctx.globalAlpha = 1;
  // query
  ctx.beginPath(); ctx.fillStyle = cQ; ctx.arc(sx(qCoord[0]), sy(qCoord[1]), 7, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = cQ; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx(qCoord[0]), sy(qCoord[1]), 12, 0, Math.PI * 2); ctx.stroke();

  $("#embedInfo").textContent =
    `${vectors.length - 1} chunk vectors (${embedderMode() === "semantic" ? "384-d MiniLM" : "256-d lexical"}) projected to 2D via PCA. The red query dot sits nearest its most relevant chunks (green).`;
}

function scoreClass(x) { return x >= 0.66 ? "g-good" : x >= 0.4 ? "g-mid" : "g-bad"; }

function renderRetrieve(question, pool) {
  const box = $("#retrieveOut"); box.innerHTML = "";
  pool.forEach((p, i) => {
    const d = el("div", "chunk");
    d.innerHTML =
      `<div class="meta"><span>#${i + 1} · ${esc(p.chunk.docTitle)}</span><span>cosine ${p.score.toFixed(3)}</span></div>` +
      `${highlight(p.chunk.text, question)}` +
      `<div class="scorebar"><i style="width:${pct(Math.max(0, p.score))}%"></i></div>`;
    box.appendChild(d);
  });
}

function renderRerank(pool, ranked, finalCtx) {
  const box = $("#rerankOut"); box.innerHTML = "";
  if (!state.params.useRerank) { box.innerHTML = '<div class="stage-sub">Reranker disabled — first-stage retrieval order is used directly.</div>'; return; }
  const basePos = new Map(pool.map((p, i) => [p.index, i]));
  const finalSet = new Set(finalCtx.map((c) => c.index));
  ranked.forEach((r, i) => {
    const from = basePos.get(r.index);
    const delta = from - i;
    const move = delta > 0 ? `<span class="rank-move up">▲ ${delta}</span>` : delta < 0 ? `<span class="rank-move down">▼ ${-delta}</span>` : `<span class="rank-move same">—</span>`;
    const cut = finalSet.has(r.index) ? "" : ' style="opacity:.5"';
    const d = el("div", "chunk"); d.setAttribute("style", cut ? "opacity:.5" : "");
    d.innerHTML =
      `<div class="meta"><span>#${i + 1} · ${esc(r.chunk.docTitle)} ${move} ${finalSet.has(r.index) ? "" : "· dropped"}</span>` +
      `<span>rerank ${r.rerankScore.toFixed(3)} · was ${r.baseScore.toFixed(3)}</span></div>` +
      `${esc(r.chunk.text)}` +
      `<div class="scorebar"><i style="width:${pct(Math.max(0, Math.min(1, r.rerankScore)))}%"></i></div>`;
    box.appendChild(d);
  });
}

function renderPrompt(prompt) {
  const html = esc(prompt)
    .replace(/(\[\d+\])/g, '<span class="cite">$1</span>')
    .replace(/^(You are a support assistant\..*?don't know\.)/s, '<span class="sys">$1</span>');
  $("#promptOut").innerHTML = html;
}

function renderAnswer(gen, contexts, prompt) {
  const withSup = esc(gen.answer).replace(/\[(\d+)\]/g, (m, n) =>
    `<sup title="source ${n}" data-cite="${n}">[${n}]</sup>`);
  $("#answerOut").innerHTML = withSup || "—";

  // citation sources
  const src = $("#answerSources"); src.innerHTML = "";
  gen.citations.forEach((c) => {
    const ctx = contexts[c - 1]; if (!ctx) return;
    const d = el("div", "chunk");
    d.innerHTML = `<div class="meta"><span>[${c}] ${esc(ctx.docTitle)}</span></div>${esc(ctx.text)}`;
    src.appendChild(d);
  });

  // action buttons: open in real LLMs with the augmented prompt + read aloud
  $("#openChatGPT").onclick = () => window.open("https://chat.openai.com/?q=" + encodeURIComponent(prompt), "_blank");
  $("#openClaude").onclick = () => { navigator.clipboard?.writeText(prompt); window.open("https://claude.ai/new", "_blank"); toast("Augmented prompt copied — paste into Claude"); };
  $("#copyPrompt").onclick = () => { navigator.clipboard?.writeText(prompt); toast("Prompt copied"); };
  $("#readAloud").onclick = () => speak(gen.answer.replace(/\[\d+\]/g, ""));
}

function renderScorecard(scores, hasGold) {
  const box = $("#scorecardOut");
  const gauge = (label, val, note) => `
    <div class="gauge ${scoreClass(val)}">
      <div class="g-label">${label}</div>
      <div class="g-val">${pct(val)}</div>
      <div class="g-ring"><i style="width:${pct(val)}%"></i></div>
      <div class="stage-sub" style="margin-top:8px">${note}</div>
    </div>`;
  box.innerHTML =
    `<div class="scorecard">
      ${gauge("Groundedness", scores.groundedness, "answer claims supported by cited chunks")}
      ${gauge("Helpfulness", scores.helpfulness, "addresses the question, with citations")}
      ${gauge("Accuracy", scores.accuracy, hasGold ? "token-F1 vs. gold answer" : "citation precision (no gold)")}
    </div>
    <div class="eval-note">
      Per-sentence grounding: ${scores.details.perSentence.map((s) =>
        `<code style="color:${s.supported ? "var(--accent)" : "var(--bad)"}">${s.supported ? "✓" : "✗"} ${pct(s.support)}%</code>`).join(" ")}
      &nbsp;·&nbsp; query-term coverage <code>${pct(scores.details.coverage)}%</code>.
      These are computed on-device by the same logic the <b>service/</b> eval module runs — per-sentence content-token overlap against the cited chunks, in both.
    </div>`;
}

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------
let toastTimer;
function toast(msg) {
  let t = $("#toast");
  if (!t) { t = el("div"); t.id = "toast"; t.style.cssText = "position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:10px 16px;border-radius:8px;font-size:13px;z-index:99;box-shadow:var(--shadow)"; document.body.appendChild(t); }
  t.textContent = msg; t.style.opacity = "1";
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.style.opacity = "0"), 1800);
}
function speak(text) {
  if (!window.speechSynthesis) return toast("Speech not supported in this browser");
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text); u.rate = 1.02; window.speechSynthesis.speak(u);
  toast("Reading answer aloud (browser TTS — xAI Voice in service mode)");
}

function setupTheme() {
  const btn = $("#themeBtn");
  const cur = () => document.documentElement.getAttribute("data-theme")
    || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  btn.onclick = () => {
    const next = cur() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    btn.textContent = next === "dark" ? "☀︎" : "☾";
    if (state.lastResult) renderMap0();
  };
}
function renderMap0() { /* redraw map on theme change if we have a query */ if (state.lastResult) runQuery(state.lastResult.question); }

function setupControls() {
  $("#askBtn").onclick = () => runQuery($("#q").value);
  $("#q").addEventListener("keydown", (e) => { if (e.key === "Enter") runQuery($("#q").value); });

  const cw = $("#chunkRange"), tk = $("#topkRange"), rr = $("#rerankToggle");
  cw.value = state.params.chunkWords; tk.value = state.params.topK; rr.checked = state.params.useRerank;
  $("#chunkVal").textContent = cw.value; $("#topkVal").textContent = tk.value;
  cw.oninput = () => { $("#chunkVal").textContent = cw.value; };
  cw.onchange = async () => { state.params.chunkWords = +cw.value; await rebuildIndex(); if (state.lastResult) runQuery(state.lastResult.question); };
  tk.oninput = () => { $("#topkVal").textContent = tk.value; state.params.topK = +tk.value; };
  tk.onchange = () => { if (state.lastResult) runQuery(state.lastResult.question); };
  rr.onchange = () => { state.params.useRerank = rr.checked; if (state.lastResult) runQuery(state.lastResult.question); };
}

function setupSampleChips() {
  const box = $("#sampleChips");
  SAMPLE_QUESTIONS.forEach((s) => {
    const c = el("button", "chip", esc(s.q)); c.onclick = () => { $("#q").value = s.q; runQuery(s.q); };
    box.appendChild(c);
  });
}

function setupCorpusEditor() {
  const ta = $("#corpusText");
  ta.value = state.docs.map((d) => `# ${d.title}\n${d.text}`).join("\n\n");
  $("#applyCorpus").onclick = async () => {
    const parsed = parseCorpus(ta.value);
    if (!parsed.length) return toast("Add at least one document (start a line with #)");
    state.docs = parsed;
    await rebuildIndex();
    toast(`Re-indexed ${parsed.length} docs`);
    if (state.lastResult) runQuery(state.lastResult.question); else runQuery($("#q").value);
  };
  $("#resetCorpus").onclick = () => {
    state.docs = CORPUS.map((d) => ({ ...d }));
    ta.value = state.docs.map((d) => `# ${d.title}\n${d.text}`).join("\n\n");
    rebuildIndex().then(() => toast("Corpus reset"));
  };
  $("#toggleCorpus").onclick = () => $("#corpusEditor").classList.toggle("hidden");
}
function parseCorpus(raw) {
  const blocks = raw.split(/\n(?=#\s)/).map((b) => b.trim()).filter(Boolean);
  return blocks.map((b, i) => {
    const m = b.match(/^#\s*(.+)/);
    const title = m ? m[1].trim() : `Document ${i + 1}`;
    const text = b.replace(/^#\s*.+\n?/, "").trim();
    return { id: `doc${i}`, title, text };
  }).filter((d) => d.text);
}

boot().catch((e) => { console.error(e); $("#encoderBadge").innerHTML = 'encoder: <b>error — see console</b>'; });
