# backend/app.py
import os
import openai
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from ingest import ingest_directory
from vector_store import FaissVectorStore
from sentence_transformers import SentenceTransformer  # optional fallback
from tqdm import tqdm

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")  # change to your preferred model
VECTOR_DIR = os.getenv("VECTOR_DIR", "vs_store")
DATA_DIR = os.getenv("DATA_DIR", "../data")

app = Flask(__name__, static_folder="../frontend", static_url_path="/")

# Choose embedding function: prefer OpenAI, fallback to sentence-transformers
use_openai = bool(OPENAI_API_KEY)
if use_openai:
    openai.api_key = OPENAI_API_KEY
    def get_embedding(texts):
        # wraps OpenAI embeddings in batches
        if isinstance(texts, str):
            texts = [texts]
        resp = openai.embeddings.create(model=OPENAI_EMBED_MODEL, input=texts)
        embs = [r['embedding'] for r in resp['data']]
        arr = np.array(embs, dtype='float32')
        # normalize for cosine similarity using inner product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms==0]=1.0
        arr = arr / norms
        return arr
else:
    # fallback to local sentence-transformers
    print("OPENAI_API_KEY not set; using local sentence-transformers for embeddings")
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    def get_embedding(texts):
        if isinstance(texts, str):
            texts = [texts]
        arr = st_model.encode(texts, convert_to_numpy=True).astype('float32')
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms==0]=1.0
        arr = arr / norms
        return arr

# create vector store with embedding dim inferred (temporarily create one dim if new)
sample_emb = get_embedding("hello")
dim = sample_emb.shape[1]
vs = FaissVectorStore(dim=dim, path=VECTOR_DIR)

@app.route("/ingest", methods=["POST"])
def ingest():
    """
    POST json: {"data_dir": "<path relative to backend>", "rebuild": true/false}
    - scans dir for .nc files, creates text docs, embeddings, and adds to FAISS.
    """
    payload = request.get_json() or {}
    data_dir = payload.get("data_dir", DATA_DIR)
    rebuild = payload.get("rebuild", False)

    # If rebuild, remove existing store files
    if rebuild:
        import shutil
        if os.path.exists(VECTOR_DIR):
            shutil.rmtree(VECTOR_DIR)
        # re-init
        global vs
        vs = FaissVectorStore(dim=dim, path=VECTOR_DIR)

    docs = ingest_directory(data_dir)
    texts = [d['text'] for d in docs]
    metas = [{"meta": d['meta'], "source_file": d['source_file']} for d in docs]

    if texts:
        embs = get_embedding(texts)
        vs.add(embs, metas)
    return jsonify({"added": len(texts)})

def build_prompt(user_message, retrieved):
    """
    Build the system + context + user prompt for the chat model.
    retrieved: list of (meta, score)
    """
    system = (
        "You are FloatChat, an assistant that answers questions about ARGO ocean float profiles. "
        "Use the provided profile summaries strictly as context. Give concise, evidence-based answers and include reference metadata (float id, lat/lon, date) when relevant."
    )
    context_texts = []
    for meta, score in retrieved:
        m = meta.get("meta", {})
        src = meta.get("source_file", "unknown")
        txt = f"[FLOAT {m.get('float_id')}] {src} | lat={m.get('latitude')} lon={m.get('longitude')} time={m.get('time')} | {m.get('num_levels')} levels."
        # also include original summary if available
        context_texts.append(txt)

    context_block = "Relevant profiles:\n" + ("\n".join(context_texts) if context_texts else "None.")

    messages = [
        {"role":"system", "content": system},
        {"role":"user", "content": f"{context_block}\n\nUser question: {user_message}"}
    ]
    return messages

@app.route("/chat", methods=["POST"])
def chat():
    """
    POST json: {"message": "...", "k": 5}
    returns: {"answer": "...", "sources":[{meta,score},...]}
    """
    payload = request.get_json() or {}
    message = payload.get("message", "")
    k = int(payload.get("k", 5))

    if not message:
        return jsonify({"error": "empty message"}), 400

    q_emb = get_embedding(message)
    results = vs.search(q_emb, k=k)
    # format results for client
    sources = [{"meta": r[0], "score": r[1]} for r in results]

    # build prompt and call chat model
    messages = build_prompt(message, results)

    if use_openai:
        resp = openai.ChatCompletion.create(
            model=OPENAI_CHAT_MODEL,
            messages=messages,            
            max_tokens=512,
            temperature=0.1
        )
        answer = resp['choices'][0]['message']['content']
    else:
        # fallback: naive answer synthesizer (very simple)
        answer = " (No OpenAI key: local fallback) Based on retrieved profiles: " + "; ".join(
            [f"{r[0].get('meta',{}).get('float_id','?')}@{r[0].get('meta',{}).get('time','?')}" for r in results]
        )

    return jsonify({"answer": answer, "sources": sources})

# serve frontend
@app.route("/")
def root():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(debug=True, port=7860)
