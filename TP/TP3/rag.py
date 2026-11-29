"""Ingestion et recherche multimodales du document."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
COLLECTION = "attention_clip_vit_b32_laion2b_v1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_pdf(pdf_path, output_dir):
    import pymupdf
    output_dir = Path(output_dir)
    text_dir, image_dir = output_dir / "textes", output_dir / "images"
    text_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    pages, images = [], []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, 1):
            text = page.get_text("text", sort=True)
            (text_dir / f"page_{number:03}.txt").write_text(text, encoding="utf-8")
            pages.append(text)
            for index, info in enumerate(page.get_images(full=True), 1):
                try:
                    extracted = doc.extract_image(info[0])
                    if not extracted:
                        continue
                    path = image_dir / f"page_{number:03}_image_{index:03}.{extracted['ext']}"
                    path.write_bytes(extracted["image"])
                    images.append((number, path, "image_incorporee"))
                except (ValueError, RuntimeError):
                    continue
            # Les schémas vectoriels sont conservés dans les rendus de page.
            path = image_dir / f"page_{number:03}_rendu.png"
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(str(path))
            images.append((number, path, "rendu_page"))
    (output_dir / "texte_complet.txt").write_text(
        "\n\n".join(f"===== PAGE {i} =====\n{t}" for i, t in enumerate(pages, 1)), encoding="utf-8")
    return pages, images


def chunks(text, bpe, size=60, overlap=10):
    if not 0 <= overlap < size <= 75:
        raise ValueError("Paramètres de découpage invalides")
    tokens = bpe.encode(text)
    for start in range(0, len(tokens), size - overlap):
        fragment = bpe.decode(tokens[start:start + size]).strip()
        if fragment:
            yield fragment
        if start + size >= len(tokens):
            break


class ClipEncoder:
    def __init__(self):
        import torch
        import open_clip
        from open_clip.tokenizer import SimpleTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.bpe = SimpleTokenizer()

    def text(self, texts):
        with self.torch.inference_mode():
            v = self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
            return (v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().tolist()

    def image(self, path):
        from PIL import Image
        with Image.open(path) as image:
            tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            v = self.model.encode_image(tensor).float()
            return (v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().tolist()[0]


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def index_pdf(pdf_path, encoder, collection, force=False):
    pdf_path = Path(pdf_path)
    digest = sha256_file(pdf_path)
    destination = DATA / digest
    marker = destination / "indexed.json"
    if not force and marker.exists() and collection.count() and collection.get(where={"document_id": digest}, limit=1)["ids"]:
        return json.loads(marker.read_text(encoding="utf-8"))
    if marker.exists():
        marker.unlink()
    collection.delete(where={"document_id": digest})
    pages, images = extract_pdf(pdf_path, destination)
    ids, documents, metadatas = [], [], []
    for page, text in enumerate(pages, 1):
        for i, fragment in enumerate(chunks(text, encoder.bpe)):
            ids.append(f"{digest}:text:{page}:{i}")
            documents.append(fragment)
            metadatas.append({"document_id": digest, "type": "texte", "page": page, "image_path": ""})
    for start in range(0, len(ids), 32):
        batch = documents[start:start + 32]
        collection.upsert(ids=ids[start:start+32], documents=batch, metadatas=metadatas[start:start+32], embeddings=encoder.text(batch))
    indexed_images = 0
    for i, (page, path, kind) in enumerate(images):
        try:
            embedding = encoder.image(path)
        except (OSError, ValueError):
            continue
        collection.upsert(ids=[f"{digest}:image:{page}:{i}"], embeddings=[embedding],
            documents=[f"{kind} de la page {page}"],
            metadatas=[{"document_id": digest, "type": "image", "page": page, "image_path": str(path.resolve()), "image_kind": kind}])
        indexed_images += 1
    result = {"document_id": digest, "pages": len(pages), "fragments": len(ids), "images": indexed_images}
    marker.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def search(collection, encoder, document_id, query=None, image_path=None, k=5):
    if bool(query and query.strip()) == bool(image_path):
        raise ValueError("Fournir exactement une requête texte ou image.")
    if k < 1:
        raise ValueError("k doit être positif")
    vector = encoder.image(image_path) if image_path else encoder.text([query.strip()])[0]
    result = collection.query(query_embeddings=[vector], n_results=k, where={"document_id": document_id}, include=["documents", "metadatas", "distances"])
    return [{"id": id_, "text": text, "metadata": metadata, "score": 1 - distance}
            for id_, text, metadata, distance in zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])]
