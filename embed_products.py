# embed_products.py
from config import supabase, model

def build_document_text(row: dict) -> str:
    parts = [
        row.get("title") or "",
        row.get("product_type") or "",
        row.get("vendor") or "",
        f"Variant: {row.get('variant_title') or ''}",
        f"Tags: {row.get('tags') or ''}",
        f"Price: {row.get('price') or ''}",
    ]
    return ". ".join(p for p in parts if p).strip()

def fetch_products_batch(limit: int = 10000):
    # adapt "products" to your real table name
    return supabase.table("products").select("*").limit(limit).execute().data

def insert_embeddings(rows):
    texts = [build_document_text(r) for r in rows]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)  # ndarray[batch, 384][web:26][web:37]

    payload = []
    for row, emb in zip(rows, embeddings):
        payload.append(
            {
                "product_id": row["sku"],
                "variant_title": row.get("variant_title"),
                "document_text": build_document_text(row),
                "embedding": emb.tolist(),  # supabase-py will JSON‑encode list → pgvector
            }
        )

    resp = supabase.table("product_embeddings").insert(payload).execute()
    if resp.data is None:
        raise RuntimeError(f"Insert error: {resp}")

def main():
    rows = fetch_products_batch()
    if not rows:
        print("No products found.")
        return
    insert_embeddings(rows)
    print(f"Inserted embeddings for {len(rows)} products.")

if __name__ == "__main__":
    main()
