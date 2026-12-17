import pandas as pd

df = pd.read_csv("data/bigbasket_raw.csv")
print("Raw rows:", len(df))

text_cols = ["product", "category", "sub_category", "brand", "type", "description"]
for col in text_cols:
    df[col] = df[col].fillna("").astype(str).str.strip()

df["sale_price"] = pd.to_numeric(df["sale_price"], errors="coerce")
df["market_price"] = pd.to_numeric(df["market_price"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

df = df[(df["product"] != "") & (df["category"] != "") & (df["sale_price"] > 0)].copy()

df["_dedup_key"] = df["product"].str.lower() + "||" + df["sub_category"].str.lower()
df = df.sort_values(by=["rating", "sale_price"], ascending=[False, True], na_position="last")
df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])

category_caps = {
    "Foodgrains, Oil & Masala": 500,
    "Fruits & Vegetables": 400,
    "Cleaning & Household": 400,
    "Snacks & Branded Foods": 300,
    "Bakery, Cakes & Dairy": 250,
    "Beverages": 200,
    "Beauty & Hygiene": 200,
    "Kitchen, Garden & Pets": 150,
    "Baby Care": 100,
    "Eggs, Meat & Fish": 100,
    "Gourmet & World Food": 100,
}

selected_parts = []
for cat, cap in category_caps.items():
    sub = df[df["category"] == cat].copy()
    if len(sub) == 0:
        continue
    sub["_rank"] = sub.groupby("sub_category").cumcount()
    sub = sub.sort_values(by=["_rank", "rating"], ascending=[True, False], na_position="last")
    selected_parts.append(sub.head(cap).drop(columns=["_rank"]))

catalog = pd.concat(selected_parts, ignore_index=True)
catalog.insert(0, "sku_id", [f"SKU_{i:04d}" for i in range(len(catalog))])

def build_embed_text(row):
    desc = row["description"][:180]
    parts = [
        row["product"],
        f"Brand: {row['brand']}" if row["brand"] else "",
        f"Category: {row['category']} > {row['sub_category']} > {row['type']}",
        f"Details: {desc}" if desc else "",
    ]
    return " | ".join([p for p in parts if p])

catalog["embed_text"] = catalog.apply(build_embed_text, axis=1)
catalog.to_csv("data/catalog.csv", index=False, encoding="utf-8")

print("Curated SKUs:", len(catalog))
print(catalog["category"].value_counts().to_string())
