// Node test suite for the shared RAG core. Run: npm test  (node --test)
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  tokenize, contentTokens, splitSentences, chunkDocuments, hashEmbed, cosine,
  retrieve, rerank, pca2d, assemblePrompt, generateExtractive, evalScores, overlapTerms,
} from "../js/rag-core.js";

const DOCS = [
  { id: "warranty", title: "Warranty", text: "The warranty is valid for 24 months from purchase. It covers manufacturing defects. It does not cover water damage." },
  { id: "battery", title: "Battery", text: "The battery lasts up to eight hours on a single charge. A full charge takes three hours on the dock." },
];

test("tokenize + stopwords", () => {
  assert.deepEqual(tokenize("The Battery, lasts!"), ["the", "battery", "lasts"]);
  assert.ok(!contentTokens("the battery lasts").includes("the"));
  assert.ok(contentTokens("the battery lasts").includes("battery"));
});

test("splitSentences", () => {
  assert.equal(splitSentences("A. B! C?").length, 3);
});

test("chunkDocuments produces overlapping chunks with metadata", () => {
  const chunks = chunkDocuments(DOCS, { chunkWords: 12, overlapWords: 4 });
  assert.ok(chunks.length >= 2);
  for (const c of chunks) {
    assert.ok(c.id.includes("#"));
    assert.ok(c.text.length > 0);
    assert.ok(["warranty", "battery"].includes(c.docId));
  }
});

test("hashEmbed is L2-normalized and deterministic", () => {
  const a = hashEmbed("battery charge dock", 256);
  const b = hashEmbed("battery charge dock", 256);
  const norm = Math.sqrt(a.reduce((s, x) => s + x * x, 0));
  assert.ok(Math.abs(norm - 1) < 1e-6, `norm ${norm}`);
  assert.deepEqual(Array.from(a), Array.from(b));
});

test("cosine: identical=1, orthogonal≈0", () => {
  const a = hashEmbed("warranty months defects");
  assert.ok(Math.abs(cosine(a, a) - 1) < 1e-6);
  const b = hashEmbed("zzz qqq"); // disjoint tokens -> different buckets
  assert.ok(cosine(a, b) < 0.2);
});

test("retrieve ranks the relevant chunk first", () => {
  const chunks = chunkDocuments(DOCS, { chunkWords: 30, overlapWords: 6 });
  const vecs = chunks.map((c) => hashEmbed(c.text));
  const q = hashEmbed("how long does the battery last");
  const top = retrieve(q, vecs, 2);
  assert.equal(top.length, 2);
  assert.ok(top[0].score >= top[1].score);
  assert.match(chunks[top[0].index].text.toLowerCase(), /battery|charge|hours/);
});

test("rerank returns sorted rerankScores and coverage", () => {
  const chunks = chunkDocuments(DOCS, { chunkWords: 30 });
  const cands = chunks.map((c, i) => ({ index: i, score: 0.5, text: c.text, chunk: c }));
  const r = rerank("battery charge hours", cands);
  for (let i = 1; i < r.length; i++) assert.ok(r[i - 1].rerankScore >= r[i].rerankScore);
  assert.ok(r[0].coverage >= 0 && r[0].coverage <= 1);
});

test("pca2d returns 2D coords for each vector", () => {
  const vecs = ["alpha beta", "beta gamma", "gamma delta", "warranty defects"].map((t) => hashEmbed(t));
  const coords = pca2d(vecs);
  assert.equal(coords.length, vecs.length);
  for (const c of coords) { assert.equal(c.length, 2); assert.ok(Number.isFinite(c[0]) && Number.isFinite(c[1])); }
});

test("assemblePrompt includes numbered citations and the question", () => {
  const p = assemblePrompt({ question: "How long is the warranty?", contexts: [{ text: "24 months.", docTitle: "Warranty" }] });
  assert.match(p, /\[1\]/);
  assert.match(p, /How long is the warranty\?/);
  assert.match(p, /### Answer/);
});

test("generateExtractive cites its sources", () => {
  const contexts = [
    { text: "The warranty is valid for 24 months from purchase." },
    { text: "The battery lasts up to eight hours." },
  ];
  const g = generateExtractive("How long is the warranty?", contexts);
  assert.ok(g.answer.includes("[1]"));
  assert.ok(g.citations.includes(1));
});

test("generateExtractive refuses when nothing matches", () => {
  const g = generateExtractive("what is the airspeed of a swallow", [{ text: "The warranty is 24 months." }]);
  assert.equal(g.citations.length, 0);
  assert.match(g.answer, /don'?t have enough/i);
});

test("evalScores returns bounded metrics with a good grounded answer", () => {
  const contexts = [{ text: "The warranty is valid for 24 months from purchase and covers manufacturing defects." }];
  const answer = "The warranty is valid for 24 months from purchase and covers manufacturing defects. [1]";
  const s = evalScores({ question: "how long is the warranty", answer, contexts, citations: [1], retrievedScores: [0.8], gold: "24 months, covers defects" });
  for (const k of ["groundedness", "helpfulness", "accuracy"]) {
    assert.ok(s[k] >= 0 && s[k] <= 1, `${k}=${s[k]}`);
  }
  assert.ok(s.groundedness > 0.6, `grounded=${s.groundedness}`);
});

test("evalScores flags an ungrounded claim", () => {
  const contexts = [{ text: "The warranty is valid for 24 months." }];
  const answer = "The warranty lasts 10 years and includes free replacement pizza. [1]";
  const s = evalScores({ question: "warranty length", answer, contexts, citations: [1], retrievedScores: [0.8] });
  assert.ok(s.groundedness < 1, `grounded=${s.groundedness}`);
});

test("overlapTerms finds shared content words", () => {
  const t = overlapTerms("battery charge time", "the battery takes time to charge");
  assert.ok(t.includes("battery"));
  assert.ok(t.includes("charge"));
});
