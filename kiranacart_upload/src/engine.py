import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from api_client import embed_texts

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

QUERY_INSTRUCTION = "Retrieve text based on user query."
DEFAULT_OOD_THRESHOLD = 0.53

QTY_PATTERN = re.compile(
    r"(?i)\b(\d+(?:\.\d+)?\s*(?:kg|g|gm|gms|gram|grams|ml|l|ltr|litre|litres|pcs|pc|pack|packs|packet|packets|bottle|bottles|box|boxes|dozen|kilogram|किलो|ग्राम|लीटर|पैकेट|नग)|x\s*\d+|\d+\s*x)\b"
)
CHAT_PREFIX_PATTERN = re.compile(
    r"^(?:\[?\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?,?\s*\d{1,2}:\d{2}(?:\s*[APap][Mm])?\]?\s*[-–]?\s*[^:]{1,30}:\s*)"
)


def truncate_and_normalize(vecs: np.ndarray, dim: int = 2048) -> np.ndarray:
    """Matryoshka truncation: keep first `dim` dimensions and L2 re-normalize."""
    if vecs.ndim == 1:
        v = vecs[:dim].astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    v = vecs[:, :dim].astype(np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return v / norms


def parse_whatsapp_list(raw_text: str):
    """Deterministically split a messy WhatsApp shopping message into (raw_line, clean_query, qty_note)."""
    if not raw_text or not raw_text.strip():
        return []

    items = []
    seen = set()
    for line in raw_text.replace("\r\n", "\n").split("\n"):
        line = CHAT_PREFIX_PATTERN.sub("", line.strip())
        if not line:
            continue
        # Split comma/semicolon/pipe separated inline lists
        parts = re.split(r"[,;|।]+", line)
        for p in parts:
            raw_item = re.sub(r"^[\s\-\*\•\u2022\d\.\)\(]+", "", p).strip()
            if not raw_item or len(raw_item) < 2:
                continue
            qtys = QTY_PATTERN.findall(raw_item)
            qty_note = " ".join(q.strip() for q in qtys) if qtys else ""
            clean_q = QTY_PATTERN.sub(" ", raw_item)
            clean_q = re.sub(r"[\(\)\[\]\-\–]+", " ", clean_q)
            clean_q = re.sub(r"\s+", " ", clean_q).strip()
            if not clean_q:
                clean_q = raw_item
            key = clean_q.lower()
            if key not in seen:
                seen.add(key)
                items.append({
                    "raw_item": raw_item,
                    "clean_query": clean_q,
                    "qty_note": qty_note,
                })
    return items


class KiranaEngine:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.df = pd.read_csv(self.data_dir / "catalog.csv")
        for col in ["product", "category", "sub_category", "brand", "type", "description", "embed_text"]:
            self.df[col] = self.df[col].fillna("").astype(str)
        self.df["sale_price"] = pd.to_numeric(self.df["sale_price"], errors="coerce").fillna(0.0)
        self.df["market_price"] = pd.to_numeric(self.df["market_price"], errors="coerce").fillna(self.df["sale_price"])
        self.df["rating"] = pd.to_numeric(self.df["rating"], errors="coerce")

        # Full 2048-d pre-computed Param 2 embeddings
        self.embeddings_full = np.load(self.data_dir / "catalog_embeddings.npy").astype(np.float32)
        self.embeddings_full = truncate_and_normalize(self.embeddings_full, 2048)

        # Deterministic BM25 keyword baseline over the same English catalog
        tokenized_corpus = [self._tokenize(t) for t in self.df["embed_text"].tolist()]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Optional offline demo query cache (pre-computed with Param 2 Embedding)
        self.demo_cache = {}
        cache_npz = self.data_dir / "demo_query_cache.npz"
        cache_meta = self.data_dir / "demo_query_cache.json"
        if cache_npz.exists() and cache_meta.exists():
            vecs = np.load(cache_npz)["vectors"].astype(np.float32)
            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            for q_text, idx in meta.items():
                self.demo_cache[q_text.strip().lower()] = vecs[idx]

    @staticmethod
    def _tokenize(text: str):
        return re.findall(r"[a-z0-9]+", text.lower())

    def get_index(self, dim: int = 2048) -> np.ndarray:
        if dim == 2048:
            return self.embeddings_full
        return truncate_and_normalize(self.embeddings_full, dim)

    def embed_queries(self, queries, api_key=None, use_cache=True):
        """Return (vectors_2048, sources) where each source is 'cached' or 'live_api'."""
        results = [None] * len(queries)
        sources = ["live_api"] * len(queries)
        missing_idx = []
        missing_texts = []

        for i, q in enumerate(queries):
            k = q.strip().lower()
            if use_cache and k in self.demo_cache:
                results[i] = self.demo_cache[k]
                sources[i] = "cached"
            else:
                missing_idx.append(i)
                missing_texts.append(q)

        if missing_texts:
            live_vecs = embed_texts(
                missing_texts,
                instruction=QUERY_INSTRUCTION,
                api_key=api_key,
            )
            for idx, vec in zip(missing_idx, live_vecs):
                results[idx] = vec

        return np.vstack(results).astype(np.float32), sources

    def _row_to_dict(self, idx: int, score: float):
        r = self.df.iloc[idx]
        rating = None if pd.isna(r["rating"]) else round(float(r["rating"]), 1)
        return {
            "idx": int(idx),
            "sku_id": r["sku_id"],
            "product": r["product"],
            "brand": r["brand"],
            "category": r["category"],
            "sub_category": r["sub_category"],
            "type": r["type"],
            "sale_price": round(float(r["sale_price"]), 2),
            "market_price": round(float(r["market_price"]), 2),
            "rating": rating,
            "score": round(float(score), 4),
        }

    def bm25_search(self, query: str, top_k: int = 5, max_price: float = None, category: str = None):
        tokens = self._tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        mask = np.ones(len(self.df), dtype=bool)
        if max_price is not None and max_price > 0:
            mask &= (self.df["sale_price"].values <= max_price)
        if category and category != "All":
            mask &= (self.df["category"].values == category)
        valid_idx = np.where(mask & (scores > 0))[0]
        if len(valid_idx) == 0:
            return []
        order = valid_idx[np.argsort(-scores[valid_idx])[:top_k]]
        return [self._row_to_dict(int(i), float(scores[i])) for i in order]

    def match_whatsapp_list(
        self,
        raw_text: str,
        top_k: int = 5,
        dim: int = 2048,
        ood_threshold: float = DEFAULT_OOD_THRESHOLD,
        max_price: float = None,
        category: str = None,
        api_key: str = None,
    ):
        parsed = parse_whatsapp_list(raw_text)
        if not parsed:
            return []

        queries = [p["clean_query"] for p in parsed]
        q_vecs_full, sources = self.embed_queries(queries, api_key=api_key)
        q_vecs = truncate_and_normalize(q_vecs_full, dim)
        idx_mat = self.get_index(dim)
        sim_matrix = q_vecs @ idx_mat.T

        # Deterministic masks
        mask = np.ones(len(self.df), dtype=bool)
        if max_price is not None and max_price > 0:
            mask &= (self.df["sale_price"].values <= max_price)
        if category and category != "All":
            mask &= (self.df["category"].values == category)

        cart_rows = []
        for i, item in enumerate(parsed):
            sims = sim_matrix[i].copy()
            best_raw_score = float(np.max(sims))
            is_ood = best_raw_score < ood_threshold

            masked_sims = np.where(mask, sims, -1.0)
            top_indices = np.argsort(-masked_sims)[:top_k]
            matches = [
                self._row_to_dict(int(j), float(masked_sims[j]))
                for j in top_indices
                if masked_sims[j] > -0.5
            ]

            bm25_top = self.bm25_search(item["clean_query"], top_k=3, max_price=max_price, category=category)

            cart_rows.append({
                "raw_item": item["raw_item"],
                "clean_query": item["clean_query"],
                "qty_note": item["qty_note"],
                "vector_source": sources[i],
                "best_score": round(best_raw_score, 4),
                "is_ood": is_ood,
                "matches": [] if is_ood else matches,
                "ood_closest": matches[:2] if is_ood else [],
                "bm25_matches": bm25_top,
            })
        return cart_rows

    def find_substitutes(
        self,
        sku_idx: int,
        top_k: int = 5,
        same_subcategory: bool = True,
        max_price: float = None,
        dim: int = 2048,
    ):
        """Pure vector-to-vector out-of-stock substitute finder (zero API calls)."""
        idx_mat = self.get_index(dim)
        target_vec = idx_mat[sku_idx]
        sims = idx_mat @ target_vec

        row = self.df.iloc[sku_idx]
        mask = np.ones(len(self.df), dtype=bool)
        mask[sku_idx] = False

        if same_subcategory:
            sub_mask = mask & (self.df["sub_category"].values == row["sub_category"])
            if sub_mask.sum() >= 3:
                mask = sub_mask
            else:
                mask &= (self.df["category"].values == row["category"])
        else:
            mask &= (self.df["category"].values == row["category"])

        if max_price is not None and max_price > 0:
            mask &= (self.df["sale_price"].values <= max_price)

        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            return []
        order = valid_idx[np.argsort(-sims[valid_idx])[:top_k]]
        return [self._row_to_dict(int(i), float(sims[i])) for i in order]

