import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from api_client import embed_texts
from engine import QUERY_INSTRUCTION, parse_whatsapp_list

DEMO_LISTS = {
    "Mumbai Family Mix (Hindi + Marathi + Hinglish)": (
        "1. हिंग 100g\n"
        "2. 2 kg तांदूळ\n"
        "3. बर्तन धोने का लिक्विड\n"
        "4. शेवग्याच्या शेंगा\n"
        "5. चाय की पत्ती 500g\n"
        "6. machhar bhagane ka liquid\n"
        "7. train ticket to pune"
    ),
    "Chennai Kitchen List (Tamil + English)": (
        "மஞ்சள் தூள் 200g\n"
        "பெருங்காயம்\n"
        "தேங்காய் எண்ணெய் 1L\n"
        "பூண்டு 500g\n"
        "காபி தூள்\n"
        "மிளகு"
    ),
    "Kolkata Monthly Kirana (Bengali + Hindi)": (
        "সরষের তেল 1L\n"
        "হলুদ গুঁড়ো\n"
        "চিনি 2 kg\n"
        "মধু 500g\n"
        "आदा\n"
        "कपड़े धोने का डिटर्जेंट"
    ),
    "Ahmedabad Dry Fruits & Pantry (Gujarati + English)": (
        "બદામ 500g\n"
        "કાજુ 250g\n"
        "જીરું\n"
        "ઘી 1L\n"
        "natural sweetener instead of white sugar\n"
        "IPL cricket match live score"
    ),
    "Hyderabad & Bengaluru Quick Basket (Telugu + Kannada + Urdu)": (
        "పసుపు\n"
        "ఉల్లిపాయ 2 kg\n"
        "ಅರಿಶಿನ ಪುಡಿ\n"
        "ತುಪ್ಪ\n"
        "چائے کی پتی\n"
        "شہد"
    ),
}

all_queries = []
seen = set()
for raw in DEMO_LISTS.values():
    for item in parse_whatsapp_list(raw):
        q = item["clean_query"]
        k = q.strip().lower()
        if k not in seen:
            seen.add(k)
            all_queries.append(q)

print(f"Pre-embedding {len(all_queries)} preset demo queries for offline judge-proof mode...")
vecs = embed_texts(all_queries, instruction=QUERY_INSTRUCTION, batch_size=64)
meta = {q.strip().lower(): i for i, q in enumerate(all_queries)}

np.savez_compressed(ROOT / "data" / "demo_query_cache.npz", vectors=vecs.astype(np.float16))
(ROOT / "data" / "demo_query_cache.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"Saved data/demo_query_cache.npz ({len(all_queries)} queries cached).")
