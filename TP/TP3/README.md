# RAG multimodal agentique

Application Streamlit pour l'article [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (PDF officiel arXiv fourni). Le notebook existant est conservé.

## Installation et lancement (PowerShell)

Python 3.10 ou 3.11 recommandé ; accès Internet pour installer les dépendances et télécharger les poids CLIP au premier lancement.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Le premier chargement est long et peut nécessiter plusieurs Go de disque/RAM ; CUDA est utilisé si disponible, sinon CPU. Le PDF peut être remplacé à `pdfs/attention is all you need.pdf`. L'index est créé automatiquement dans `data/`, isolé par SHA-256 ; le bouton de réindexation reconstruit l'index du document courant. Les anciens documents restent dans la base mais les recherches sont filtrées sur le PDF courant. Une clé `OPENAI_API_KEY` ou sa saisie dans la barre latérale est nécessaire uniquement pour l'agent. Les appels au fournisseur du modèle peuvent être facturés ; les fragments recherchés lui sont transmis.

## Fonctionnement

1. PyMuPDF extrait les pages et images incorporées ; un rendu de chaque page capture également les schémas vectoriels. Textes et images sont sauvegardés sous `data/<sha256>/`.
2. Les fragments de 60 tokens CLIP avec chevauchement de 10 et les images sont encodés par OpenCLIP ViT-B-32 ; les vecteurs sont normalisés.
3. ChromaDB stocke vecteurs, type, page, chemin et empreinte. La collection utilise la distance cosinus ; le score affiché vaut `1 - distance`.
4. La recherche accepte du texte ou une image. Quand les deux sont fournis en mode direct, deux classements distincts sont présentés.
5. Dans LangGraph, le LLM décide des appels à `retriever_tool` ; le graphe alterne modèle, outil et observation jusqu'à une réponse. Les appels et observations sont visibles dans l'interface.

## Validation manuelle

- Recherche texte : « Transformer encoder decoder architecture diagram » ; vérifier les pages et aperçus renvoyés.
- Recherche image : téléverser un extrait du schéma de l'architecture et comparer les résultats image et texte.
- Agent : « Explique le rôle des blocs du Transformer et retrouve le schéma correspondant », avec une image ; vérifier les appels texte/image, les observations et les citations de page.
- Relancer, puis réindexer : vérifier la stabilité des résultats et l'absence de doublons. Remplacer le PDF et vérifier que seuls ses résultats apparaissent.

CLIP a une fenêtre de contexte courte et est surtout entraîné en anglais : les questions anglaises peuvent mieux fonctionner. Les rendus de pages complètes ne sont pas des extractions isolées de figures. Le modèle agent ne reçoit pas les pixels des résultats : il peut citer leur page mais ne peut pas en décrire fidèlement le contenu à partir de la seule recherche. La qualité du classement et les décisions d'appel dépendent des modèles et ne sont pas garanties. Un PDF scanné nécessiterait de l'OCR, non inclus.
