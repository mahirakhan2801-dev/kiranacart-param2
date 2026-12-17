import time
import numpy as np
import pandas as pd
from api_client import embed_texts

df = pd.read_csv("data/catalog.csv")
texts = df["embed_text"].tolist()
print(f"Embedding {len(texts)} BigBasket SKUs in batches of 64...")

t0 = time.perf_counter()
vecs = []
batch_size = 64
for i in range(0, len(texts), batch_size):
    batch = texts[i : i + batch_size]
    v = embed_texts(batch, batch_size=batch_size)
    vecs.append(v)
    done = min(i + batch_size, len(texts))
    if done % 320 == 0 or done == len(texts):
        elapsed = time.perf_counter() - t0
        print(f"  {done}/{len(texts)} embedded ({elapsed:.1f}s)")

mat = np.vstack(vecs).astype(np.float32)
np.save("data/catalog_embeddings.npy", mat.astype(np.float16))
print(f"Saved data/catalog_embeddings.npy | shape={mat.shape} | size={mat.astype(np.float16).nbytes / 1e6:.2f} MB")

# Test whether the hosted gateway honors the 'instruction' field
instr = "Retrieve Indian grocery or household products matching the shopper's item."
try:
    v_plain = embed_texts(["हिंग"])[0]
    v_instr = embed_texts(["हिंग"], instruction=instr)[0]
    diff = float(np.linalg.norm(v_plain - v_instr))
    print(f"\nInstruction probe: HTTP 200 | L2 diff vs plain = {diff:.4f}")
    use_instr = instr if diff > 1e-4 else None
except Exception as e:
    print(f"\nInstruction probe not supported ({e}); using plain query vectors.")
    use_instr = None

# Live multilingual sanity check
probes = [
    "हिंग",
    "शेवग्याच्या शेंगा",
    "बर्तन धोने का लिक्विड",
    "மஞ்சள் தூள்",
    "सरसों का तेल",
    "train ticket to pune",
]
q_vecs = embed_texts(probes, instruction=use_instr)
scores = q_vecs @ mat.T

print("\n=== Live Cross-Lingual Sanity Check (Top 3) ===")
for q, row in zip(probes, scores):
    top3 = np.argsort(-row)[:3]
    print(f"\nQuery: {q}")
    for idx in top3:
        r = df.iloc[idx]
        print(f"  {row[idx]:.3f} | {r['product']} ({r['brand']}) | Rs.{r['sale_price']:.0f} | {r['sub_category']}")
