// Headless smoke test for the browser front-end (no browser needed).
// 1) static check: every #id app.js selects must exist in index.html
// 2) runtime check: execute app.js against a minimal DOM shim and assert the
//    full pipeline renders (chunks, prompt, answer, scorecard).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
let failures = 0;
const fail = (m) => { console.error("✗ " + m); failures++; };
const ok = (m) => console.log("✓ " + m);

// ---------- 1. static selector cross-check ----------
const html = readFileSync(join(root, "index.html"), "utf8");
const appjs = readFileSync(join(root, "js/app.js"), "utf8");
const htmlIds = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
const DYNAMIC = new Set(["toast"]); // created at runtime
const selIds = new Set([...appjs.matchAll(/\$\("#([a-zA-Z0-9_]+)"\)/g)].map((m) => m[1]));
let missing = 0;
for (const id of selIds) {
  if (!htmlIds.has(id) && !DYNAMIC.has(id)) { fail(`app.js selects #${id} but index.html has no such id`); missing++; }
}
if (!missing) ok(`all ${selIds.size} selectors in app.js resolve to ids in index.html`);

// ---------- 2. DOM shim ----------
const ctxStub = () => new Proxy({}, { get: (t, p) => (p in t ? t[p] : () => {}), set: (t, p, v) => { t[p] = v; return true; } });
function makeEl(tag = "div") {
  const el = {
    tagName: tag, _children: [], className: "", id: "", innerHTML: "", textContent: "",
    value: "", checked: false, dataset: {},
    style: { cssText: "", setProperty() {} },
    classList: { _s: new Set(), add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); },
      toggle(c) { if (this._s.has(c)) { this._s.delete(c); return false; } this._s.add(c); return true; },
      contains(c) { return this._s.has(c); } },
    setAttribute(k, v) { if (k === "id") el.id = v; el["_a_" + k] = v; },
    getAttribute(k) { return el["_a_" + k] ?? null; },
    appendChild(c) { el._children.push(c); return c; },
    addEventListener() {}, removeEventListener() {},
    querySelector() { return null; },
    getContext() { return ctxStub(); },
    clientWidth: 640, clientHeight: 300,
  };
  return el;
}
const byId = new Map();
const q = (sel) => {
  if (sel && sel[0] === "#") { const id = sel.slice(1); if (!byId.has(id)) { const e = makeEl(); e.id = id; byId.set(id, e); } return byId.get(id); }
  return null;
};
const documentEl = makeEl("html");
global.document = {
  documentElement: documentEl, body: makeEl("body"),
  createElement: (t) => makeEl(t), querySelector: q, getElementById: (id) => q("#" + id),
};
global.window = { devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
  open() {}, speechSynthesis: { cancel() {}, speak() {} } };
global.matchMedia = global.window.matchMedia;
global.getComputedStyle = () => ({ getPropertyValue: () => "#888888" });
// Node 21+ defines navigator as a getter-only global, so assign via defineProperty.
Object.defineProperty(globalThis, "navigator", {
  value: { clipboard: { writeText() {} } }, configurable: true, writable: true,
});
global.SpeechSynthesisUtterance = function () {};

const errors = [];
process.on("unhandledRejection", (e) => errors.push(e));

// ---------- 3. execute the app ----------
await import(join(root, "js/app.js"));

// boot() is async (embedder init falls back to lexical, then runs a query)
const deadline = Date.now() + 8000;
while (Date.now() < deadline) {
  const a = byId.get("answerOut");
  if (a && a.innerHTML && a.innerHTML !== "—") break;
  await new Promise((r) => setTimeout(r, 100));
}

const answer = byId.get("answerOut");
const scorecard = byId.get("scorecardOut");
const prompt = byId.get("promptOut");
const chunks = byId.get("chunksOut");
const encoder = byId.get("encoderBadge");

if (answer && answer.innerHTML && answer.innerHTML !== "—") ok("stage 6 generate: answer rendered — " + answer.innerHTML.replace(/<[^>]+>/g, "").slice(0, 70)); else fail("answer not rendered");
if (scorecard && /Groundedness/.test(scorecard.innerHTML)) ok("stage 7 eval: scorecard rendered (groundedness/helpfulness/accuracy)"); else fail("scorecard not rendered");
if (prompt && /### Context|\[1\]/.test(prompt.innerHTML)) ok("stage 5 augment: prompt assembled with citations"); else fail("prompt not assembled");
if (chunks && chunks._children.length > 0) ok(`stage 1 chunk: ${chunks._children.length} chunk cards rendered`); else fail("chunks not rendered");
if (encoder && /lexical|MiniLM/.test(encoder.innerHTML)) ok("encoder initialized: " + encoder.innerHTML.replace(/<[^>]+>/g, "")); else fail("encoder badge not set");
if (errors.length) { for (const e of errors) fail("runtime error: " + (e?.message || e)); }

console.log(failures ? `\nFAILED (${failures})` : "\nALL FRONT-END CHECKS PASSED");
process.exit(failures ? 1 : 0);
