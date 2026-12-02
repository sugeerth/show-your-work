// embeddings.js — the client-side encoder for the live demo.
//
// Preferred path: a real sentence-transformer (all-MiniLM-L6-v2) running
// entirely in the browser via transformers.js (WASM/WebGPU) — genuine
// semantic embeddings, no server, no keys.
//
// Fallback path: the deterministic hashed lexical embedding from rag-core,
// so the demo still works fully offline / if the model CDN is blocked.
//
// In the service/ backend this whole module is replaced by the Cohere Embed 4
// provider; the pipeline downstream is identical.

import { hashEmbed } from "./rag-core.js";

const MODEL = "Xenova/all-MiniLM-L6-v2";
const CDN = "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2";

let _extractor = null;
let _mode = "loading";

/**
 * Initialize the embedder.
 * @param {(p:{status:string, progress?:number})=>void} onProgress
 * @returns {Promise<{mode:'semantic'|'lexical', dim:number}>}
 */
export async function initEmbedder(onProgress = () => {}) {
  try {
    onProgress({ status: "Loading transformers.js…" });
    const { pipeline, env } = await import(/* @vite-ignore */ CDN);
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    _extractor = await pipeline("feature-extraction", MODEL, {
      quantized: true,
      progress_callback: (d) => {
        if (d.status === "progress" && d.file && /model/.test(d.file)) {
          onProgress({ status: `Downloading MiniLM (${Math.round(d.progress || 0)}%)`, progress: d.progress });
        }
      },
    });
    _mode = "semantic";
    onProgress({ status: "Semantic encoder ready (MiniLM)", progress: 100 });
    return { mode: "semantic", dim: 384 };
  } catch (err) {
    console.warn("[embeddings] MiniLM unavailable, using lexical fallback:", err?.message || err);
    _mode = "lexical";
    onProgress({ status: "Lexical fallback encoder (offline)", progress: 100 });
    return { mode: "lexical", dim: 256 };
  }
}

export function embedderMode() { return _mode; }

/**
 * Embed an array of strings -> array of vectors (number[][]).
 * @param {string[]} texts
 * @returns {Promise<number[][]>}
 */
export async function embed(texts) {
  if (_mode === "semantic" && _extractor) {
    const out = await _extractor(texts, { pooling: "mean", normalize: true });
    return out.tolist();
  }
  return texts.map((t) => Array.from(hashEmbed(t, 256)));
}

/** Convenience: embed one string. */
export async function embedOne(text) {
  return (await embed([text]))[0];
}
