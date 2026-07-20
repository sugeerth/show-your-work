// rag-core.js — pure, dependency-free RAG primitives.
//
// Every function here is deterministic and framework-free so it can run
// identically in the browser (the live demo) and in Node (`node --test`).
// The service/ backend mirrors this same pipeline with real providers.
//
// Pipeline: chunk -> embed -> retrieve -> rerank -> assemble -> generate -> eval

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

const STOPWORDS = new Set(
  ("a an and are as at be but by for if in into is it no not of on or such that " +
   "the their then there these they this to was will with your you our we can do how " +
   "what when where which who why does did has have had about from also more most any")
    .split(" ")
);

/** Lowercase word tokens, punctuation stripped. */
export function tokenize(text) {
  return (text || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
}

/** Very light suffix stripper so cost/costs, cover/covers, last/lasts match. */
function stem(t) {
  for (const suf of ["ing", "ed", "es", "s"]) {
    if (t.endsWith(suf) && t.length - suf.length >= 3) return t.slice(0, -suf.length);
  }
  return t;
}

/** Content tokens only (stopwords removed, lightly stemmed) — for lexical scoring. */
export function contentTokens(text) {
  return tokenize(text).filter((t) => !STOPWORDS.has(t) && t.length > 1).map(stem);
}

/** Split text into sentences (naive but robust for demo corpora). */
export function splitSentences(text) {
  return (text || "")
    .replace(/\s+/g, " ")
    .match(/[^.!?]+[.!?]*/g)
    ?.map((s) => s.trim())
    .filter((s) => s.length > 0) || [];
}

// ---------------------------------------------------------------------------
// Chunking
// ---------------------------------------------------------------------------

/**
 * Sentence-aware, fixed-size chunking with overlap.
 * Greedily packs whole sentences up to ~chunkWords, then slides back by
 * overlapWords so adjacent chunks share context (reduces boundary misses).
 *
 * @param {{id:string,title:string,text:string}[]} docs
 * @param {{chunkWords?:number, overlapWords?:number}} opts
 * @returns {{id:string,docId:string,docTitle:string,text:string,wordCount:number}[]}
 */
export function chunkDocuments(docs, opts = {}) {
  const chunkWords = opts.chunkWords ?? 60;
  const overlapWords = Math.min(opts.overlapWords ?? 15, chunkWords - 1);
  const chunks = [];

  for (const doc of docs) {
    const sentences = splitSentences(doc.text);
    let buf = [];
    let bufWords = 0;
    let idx = 0;

    const flush = () => {
      if (!buf.length) return;
      const text = buf.join(" ").trim();
      chunks.push({
        id: `${doc.id}#${idx}`,
        docId: doc.id,
        docTitle: doc.title,
        text,
        wordCount: text.split(/\s+/).length,
      });
      idx += 1;
      // Build overlap tail: keep trailing sentences worth ~overlapWords.
      const tail = [];
      let tailWords = 0;
      for (let i = buf.length - 1; i >= 0 && tailWords < overlapWords; i--) {
        tail.unshift(buf[i]);
        tailWords += buf[i].split(/\s+/).length;
      }
      buf = tail;
      bufWords = tailWords;
    };

    for (const sentence of sentences) {
      const w = sentence.split(/\s+/).length;
      if (bufWords + w > chunkWords && buf.length) flush();
      buf.push(sentence);
      bufWords += w;
    }
    flush();
  }
  return chunks;
}

// ---------------------------------------------------------------------------
// Lexical (hashed bag-of-words) embedding — the keyless fallback encoder.
// Deterministic, offline, and transparent. In the service this is swapped
// for Cohere Embed 4; in the browser demo it is swapped for MiniLM when the
// transformers.js model loads. The rest of the pipeline is identical.
// ---------------------------------------------------------------------------

function hashToken(token, dim) {
  // FNV-1a hash -> bucket index.
  let h = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return Math.abs(h) % dim;
}

/** TF-weighted hashed embedding, L2-normalized. */
export function hashEmbed(text, dim = 256) {
  const vec = new Float32Array(dim);
  const toks = contentTokens(text);
  for (const t of toks) {
    vec[hashToken(t, dim)] += 1;
  }
  // sublinear TF + L2 normalize
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    if (vec[i] > 0) vec[i] = 1 + Math.log(vec[i]);
    norm += vec[i] * vec[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= norm;
  return vec;
}

// ---------------------------------------------------------------------------
// Similarity + retrieval
// ---------------------------------------------------------------------------

export function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom ? dot / denom : 0;
}

/**
 * Dense retrieval: cosine of query vs each chunk vector, top-k.
 * @returns {{index:number, score:number}[]} sorted desc, length <= k
 */
export function retrieve(queryVec, chunkVecs, k = 4) {
  const scored = chunkVecs.map((v, index) => ({ index, score: cosine(queryVec, v) }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}

/**
 * Second-stage reranker (stand-in for Cohere Rerank 4).
 * A cross-encoder looks at the (query, chunk) pair jointly instead of comparing
 * two independently-produced vectors. We approximate that joint view with a
 * blend of the first-stage dense score, direct lexical term overlap, and query
 * term coverage — enough to reorder candidates and demonstrate the *why*.
 *
 * @param {string} query
 * @param {{index:number, score:number, text:string}[]} candidates
 * @returns {{index:number, baseScore:number, rerankScore:number, overlap:number, coverage:number, text:string}[]}
 */
export function rerank(query, candidates) {
  const qTokens = new Set(contentTokens(query));
  const out = candidates.map((c) => {
    const cTokens = contentTokens(c.text);
    const cSet = new Set(cTokens);
    let hits = 0;
    for (const q of qTokens) if (cSet.has(q)) hits++;
    const coverage = qTokens.size ? hits / qTokens.size : 0; // how much of the query is covered
    const overlap = cTokens.length ? hits / Math.sqrt(cTokens.length) : 0; // density of matches
    // Joint relevance: dense similarity anchors it, lexical evidence sharpens it.
    const rerankScore = 0.55 * c.score + 0.30 * coverage + 0.15 * Math.min(overlap, 1);
    return { ...c, baseScore: c.score, rerankScore, coverage, overlap };
  });
  out.sort((a, b) => b.rerankScore - a.rerankScore);
  return out;
}

// ---------------------------------------------------------------------------
// 2D projection for the embedding map (PCA via power iteration)
// ---------------------------------------------------------------------------

/**
 * Project high-dim vectors to 2D using the top-2 principal components.
 * Pure JS power iteration on the covariance matrix — good enough to *show*
 * that a query lands near its relevant chunks.
 * @param {Float32Array[]|number[][]} vectors
 * @returns {[number,number][]}
 */
export function pca2d(vectors) {
  const n = vectors.length;
  if (n === 0) return [];
  const d = vectors[0].length;
  // mean-center
  const mean = new Float64Array(d);
  for (const v of vectors) for (let j = 0; j < d; j++) mean[j] += v[j];
  for (let j = 0; j < d; j++) mean[j] /= n;
  const X = vectors.map((v) => {
    const row = new Float64Array(d);
    for (let j = 0; j < d; j++) row[j] = v[j] - mean[j];
    return row;
  });

  const mulCov = (vec) => {
    // (X^T X) vec  == X^T (X vec), avoids building d x d matrix
    const Xv = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const row = X[i];
      for (let j = 0; j < d; j++) s += row[j] * vec[j];
      Xv[i] = s;
    }
    const out = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      const row = X[i];
      const xv = Xv[i];
      for (let j = 0; j < d; j++) out[j] += row[j] * xv;
    }
    return out;
  };

  const norm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  const powerIter = (deflate) => {
    let v = new Float64Array(d).map((_, j) => Math.sin(j + 1)); // deterministic seed
    let nv = norm(v);
    for (let j = 0; j < d; j++) v[j] /= nv;
    for (let it = 0; it < 60; it++) {
      let w = mulCov(v);
      if (deflate) {
        const proj = w.reduce((s, x, j) => s + x * deflate[j], 0);
        for (let j = 0; j < d; j++) w[j] -= proj * deflate[j];
      }
      nv = norm(w);
      for (let j = 0; j < d; j++) w[j] /= nv;
      v = w;
    }
    return v;
  };

  const pc1 = powerIter(null);
  const pc2 = powerIter(pc1);
  return X.map((row) => {
    let x = 0, y = 0;
    for (let j = 0; j < d; j++) {
      x += row[j] * pc1[j];
      y += row[j] * pc2[j];
    }
    return [x, y];
  });
}

// ---------------------------------------------------------------------------
// Prompt assembly + grounded generation
// ---------------------------------------------------------------------------

const DEFAULT_SYSTEM =
  "You are a support assistant. Answer ONLY using the provided context. " +
  "Cite sources with [n]. If the context does not contain the answer, say you don't know.";

/**
 * Build the augmented prompt sent to the generation model.
 * @param {{system?:string, question:string, contexts:{text:string,docTitle:string}[]}} p
 */
export function assemblePrompt({ system = DEFAULT_SYSTEM, question, contexts }) {
  const ctx = contexts
    .map((c, i) => `[${i + 1}] (${c.docTitle}) ${c.text}`)
    .join("\n\n");
  return `${system}\n\n### Context\n${ctx}\n\n### Question\n${question}\n\n### Answer (cite sources as [n]):`;
}

/**
 * Keyless extractive generator: selects the sentences from retrieved context
 * most relevant to the query and stitches them into a cited answer.
 * In the service this is replaced by Grok 4.3 / Nemotron; the surrounding
 * eval + citation logic is unchanged.
 *
 * @param {string} question
 * @param {{text:string}[]} contexts  ordered, index i -> citation [i+1]
 * @returns {{answer:string, citations:number[], usedSentences:{text:string,cite:number}[]}}
 */
const NUMBER_WORDS = new Set("one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty hundred thousand dozen".split(" "));
const UNIT_WORDS = new Set("hours hour days day months month years year minutes minute dollars dollar percent gb ghz mb cycles weeks".split(" "));
function quantityIntent(q) { return /\bhow (long|much|many|old)\b|\bwhen\b|cost|price|duration|number/.test(q.toLowerCase()); }
function hasQuantity(sentence) {
  const toks = new Set(tokenize(sentence));
  for (const t of toks) if (/\d/.test(t)) return true;
  for (const t of toks) if (NUMBER_WORDS.has(t) || UNIT_WORDS.has(t)) return true;
  return false;
}

export function generateExtractive(question, contexts) {
  const qTokens = new Set(contentTokens(question));
  const intent = quantityIntent(question);
  const scored = [];
  contexts.forEach((c, ci) => {
    for (const s of splitSentences(c.text)) {
      const toks = contentTokens(s);
      let hits = 0;
      for (const t of toks) if (qTokens.has(t)) hits++;
      let score = toks.length ? hits / Math.sqrt(toks.length) : 0;
      if (intent && hasQuantity(s)) score += 0.6; // numeric questions want the number sentence
      if (hits > 0) scored.push({ text: s, cite: ci + 1, score });
    }
  });
  scored.sort((a, b) => b.score - a.score);
  const picked = scored.slice(0, 3);

  if (!picked.length) {
    return {
      answer: "I don't have enough information in the retrieved context to answer that.",
      citations: [],
      usedSentences: [],
    };
  }
  // Preserve original order for readability, dedupe citations.
  picked.sort((a, b) => a.cite - b.cite);
  const citations = [...new Set(picked.map((p) => p.cite))];
  const answer = picked.map((p) => `${p.text} [${p.cite}]`).join(" ");
  return { answer, citations, usedSentences: picked };
}

// ---------------------------------------------------------------------------
// Eval layer — per-response groundedness / helpfulness / accuracy + citations.
// This is the heart of the project: every answer ships with a scorecard.
// ---------------------------------------------------------------------------

function tokenF1(aTokens, bTokens) {
  const a = new Set(aTokens), b = new Set(bTokens);
  if (!a.size || !b.size) return 0;
  let inter = 0;
  for (const t of a) if (b.has(t)) inter++;
  const p = inter / a.size, r = inter / b.size;
  return p + r ? (2 * p * r) / (p + r) : 0;
}

/**
 * Score a single response.
 *
 * groundedness — are the answer's claims supported by the cited context?
 *   For each answer sentence, measure token overlap against the union of cited
 *   chunks; a sentence is "supported" if overlap >= threshold. This is a
 *   lexical proxy for the NLI-based faithfulness check a real eval service runs.
 * helpfulness — does the answer address the question, with citations & substance?
 * accuracy   — vs a gold answer when available (token-F1); otherwise citation
 *   precision (fraction of cited chunks that were actually top-ranked).
 *
 * @param {{question:string, answer:string,
 *          contexts:{text:string}[], citations:number[],
 *          retrievedScores?:number[], gold?:string}} p
 */
export function evalScores({ question, answer, contexts, citations, retrievedScores = [], gold }) {
  // ---- groundedness ----
  const citedText = citations.map((c) => contexts[c - 1]?.text || "").join(" ");
  const citedTokens = new Set(contentTokens(citedText));
  const sentences = splitSentences(answer);
  const perSentence = sentences.map((s) => {
    const toks = contentTokens(s);
    if (!toks.length) return { text: s, support: 1, supported: true };
    let hits = 0;
    for (const t of toks) if (citedTokens.has(t)) hits++;
    const support = hits / toks.length;
    return { text: s, support, supported: support >= 0.5 };
  });
  const groundedness = perSentence.length
    ? perSentence.filter((s) => s.supported).length / perSentence.length
    : 0;

  // ---- helpfulness ----
  const qTokens = contentTokens(question);
  const aTokens = contentTokens(answer);
  const aSet = new Set(aTokens);
  let covered = 0;
  for (const t of new Set(qTokens)) if (aSet.has(t)) covered++;
  const coverage = qTokens.length ? covered / new Set(qTokens).size : 0;
  const hasCitations = citations.length > 0 ? 1 : 0;
  const lengthAdequacy = Math.min(aTokens.length / 12, 1); // penalize one-word / empty answers
  const refusal = /don'?t (have|know)|not enough information/i.test(answer) ? 0.4 : 1;
  const helpfulness = clamp01((0.5 * coverage + 0.2 * hasCitations + 0.3 * lengthAdequacy) * refusal);

  // ---- accuracy ----
  let accuracy;
  if (gold) {
    accuracy = tokenF1(aTokens, contentTokens(gold));
  } else {
    // citation precision proxy: did we cite the strongest-retrieved chunks?
    if (!citations.length || !retrievedScores.length) {
      accuracy = groundedness; // fall back to grounding if we can't judge
    } else {
      const median = [...retrievedScores].sort((a, b) => a - b)[Math.floor(retrievedScores.length / 2)];
      const good = citations.filter((c) => (retrievedScores[c - 1] ?? 0) >= median).length;
      accuracy = good / citations.length;
    }
  }

  return {
    groundedness: round2(groundedness),
    helpfulness: round2(helpfulness),
    accuracy: round2(accuracy),
    citations,
    details: { perSentence, coverage: round2(coverage), lengthAdequacy: round2(lengthAdequacy) },
  };
}

/** Terms in `text` that also appear in `query` — for UI highlighting. */
export function overlapTerms(query, text) {
  const q = new Set(contentTokens(query));
  return [...new Set(contentTokens(text))].filter((t) => q.has(t));
}

// ---------------------------------------------------------------------------
// small utils
// ---------------------------------------------------------------------------
export function clamp01(x) { return Math.max(0, Math.min(1, x)); }
export function round2(x) { return Math.round(x * 100) / 100; }
