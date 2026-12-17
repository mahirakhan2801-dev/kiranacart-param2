import os
import time
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://api-3cf4b59f.bharatgen.com/v1"
DEFAULT_MODEL = "param2-embedding"


def get_api_config(api_key=None):
    key = (
        api_key
        or os.getenv("PARAM_API_KEY")
        or os.getenv("BHARATGEN_API_KEY")
        or os.getenv("API_KEY")
        or ""
    ).strip()
    base_url = os.getenv("BHARATGEN_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    model = os.getenv("BHARATGEN_MODEL", DEFAULT_MODEL).strip()
    return key, base_url, model


def embed_texts(texts, instruction=None, api_key=None, batch_size=64, max_retries=6):
    """Single centralized wrapper for every Param 2 Embedding API call in KiranaCart."""
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.empty((0, 2048), dtype=np.float32)

    key, base_url, model = get_api_config(api_key)
    if not key:
        raise RuntimeError("Missing API key. Set PARAM_API_KEY in .env or enter it in the sidebar.")

    url = f"{base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    all_vecs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        payload = {"model": model, "input": batch}
        if instruction:
            payload["instruction"] = instruction

        last_err = None
        for attempt in range(max_retries):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=90)
                if r.status_code == 200:
                    data = r.json()["data"]
                    data.sort(key=lambda x: x["index"])
                    vecs = np.array([item["embedding"] for item in data], dtype=np.float32)
                    all_vecs.append(vecs)
                    last_err = None
                    break
                elif r.status_code in (429, 500, 502, 503, 504):
                    wait = min(2 ** attempt, 20)
                    print(f"  HTTP {r.status_code} at batch {start}, retrying in {wait}s...")
                    time.sleep(wait)
                    last_err = f"HTTP {r.status_code}: {r.text[:250]}"
                else:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            except requests.RequestException as e:
                wait = min(2 ** attempt, 20)
                print(f"  Network error at batch {start} ({e}), retrying in {wait}s...")
                time.sleep(wait)
                last_err = str(e)

        if last_err is not None:
            raise RuntimeError(f"Failed batch {start}: {last_err}")

    mat = np.vstack(all_vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms
