from pathlib import Path
import os
import tempfile
import streamlit as st
from rag import ROOT, ClipEncoder, get_collection, index_pdf, search
from agent import build_agent

st.set_page_config(page_title="RAG multimodal agentique", layout="wide")
st.title("RAG multimodal agentique")
st.caption("Attention Is All You Need · CLIP + ChromaDB + LangGraph")

@st.cache_resource
def resources():
    return ClipEncoder(), get_collection()

pdf = ROOT / "pdfs" / "attention is all you need.pdf"
with st.sidebar:
    st.header("Document")
    st.write(pdf.name)
    reindex = st.button("Réindexer le PDF")
    k = st.slider("Nombre de résultats", 1, 15, 5)
    model_name = st.text_input("Modèle OpenAI", value="gpt-4o-mini")
    api_key = st.text_input("Clé API OpenAI", type="password", help="Ou définir OPENAI_API_KEY dans l'environnement.")
    st.caption("Le premier lancement télécharge les poids CLIP. L'agent requiert une clé API et une connexion réseau.")

if not pdf.exists():
    st.error(f"PDF introuvable : {pdf}")
    st.stop()
try:
    with st.spinner("Chargement du modèle et préparation de l'index…"):
        encoder, collection = resources()
        info = index_pdf(pdf, encoder, collection, force=reindex)
except Exception as exc:
    st.error(f"Impossible de préparer l'index : {exc}")
    st.stop()
st.sidebar.success(f"{info['pages']} pages · {info['fragments']} fragments · {info['images']} images/rendus")

query = st.text_area("Question ou requête de recherche", placeholder="Ex. Explain the Transformer architecture and find its diagram")
upload = st.file_uploader("Image de requête facultative", type=["png", "jpg", "jpeg", "webp"])
mode = st.radio("Mode", ["Recherche directe", "Agent ReAct"], horizontal=True)

def show_results(rows):
    for row in rows:
        meta = row['metadata']
        with st.container(border=True):
            st.markdown(f"**{meta['type'].capitalize()} · page {meta['page']} · cosinus {row['score']:.3f}**")
            if meta['type'] == 'image':
                path = Path(meta['image_path'])
                if path.exists():
                    st.image(str(path), caption=meta.get('image_kind', 'image'), width=500)
                else:
                    st.warning("Image introuvable sur disque : réindexez le document.")
            else:
                st.write(row['text'])

if st.button("Lancer", type="primary"):
    if not query.strip() and not upload:
        st.warning("Saisissez une question ou fournissez une image.")
        st.stop()
    image_path = None
    try:
        if upload:
            with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as tmp:
                tmp.write(upload.getvalue())
                image_path = tmp.name
        with st.spinner("Recherche en cours…"):
            if mode == "Recherche directe":
                if query.strip():
                    st.subheader("Résultats de la requête texte")
                    show_results(search(collection, encoder, info['document_id'], query=query, k=k))
                if image_path:
                    st.subheader("Résultats de la requête image")
                    show_results(search(collection, encoder, info['document_id'], image_path=image_path, k=k))
            else:
                if not (api_key or os.getenv('OPENAI_API_KEY')):
                    st.error("Renseignez une clé API OpenAI pour utiliser l'agent.")
                    st.stop()
                from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
                agent = build_agent(collection, encoder, info['document_id'], image_path, k, model_name, api_key or None)
                prompt = query.strip() or "Recherche les passages et images liés à l'image fournie."
                if image_path:
                    prompt += " Une image de requête est disponible pour l'outil."
                result = agent.invoke({"messages": [HumanMessage(content=prompt)]}, config={"recursion_limit": 12})
                for msg in result['messages']:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        with st.expander("Action : appel de l'outil"):
                            st.json(msg.tool_calls)
                    elif isinstance(msg, ToolMessage):
                        with st.expander("Observation : résultats retournés"):
                            st.code(msg.content, language="json")
                    elif isinstance(msg, AIMessage) and msg.content:
                        st.markdown(msg.content)
    except Exception as exc:
        st.error(f"Erreur : {exc}")
    finally:
        if image_path:
            Path(image_path).unlink(missing_ok=True)
