# retrieval.py
from typing import List, Dict
from config import supabase, model

def embed_query(query: str):
    emb = model.encode([query])[0]
    return emb.tolist()

def retrieve_products(query: str, k: int = 8) -> List[Dict]:
    query_embedding = embed_query(query)

    resp = supabase.rpc(
        "match_products",
        {
            "query_embedding": query_embedding,
            "match_limit": k,
        },
    ).execute()

    if resp.data is None:
        raise RuntimeError(f"RPC error: {resp}")
    return resp.data

if __name__ == "__main__":
    results = retrieve_products("blue men's shorts medium size under 40 dollars", k=5)
    for r in results:
        print(r["product_id"], r["variant_title"], r["similarity"])
