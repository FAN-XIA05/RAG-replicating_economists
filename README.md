# Markdown RAG Pipeline with BGE-M3 and ChromaDB
A lightweight Retrieval-Augmented Generation (RAG) pipeline for Markdown documents. The project supports Markdown header-aware chunking, token-based chunking, BGE-M3 embeddings, and ChromaDB vector storage.
## Features

- Markdown Header-aware chunking
- Token-based chunking (700 / 120 overlap)
- Paragraph-aware splitting
- Code block preservation
- Table preservation
- Metadata generation
- BGE-M3 embeddings
- ChromaDB vector database
- Semantic search

## Project Structure
- md_rag/

- config.py

- chunker.py

- embedder.py

- ingest.py

- query.py

- input_md/

- chroma_db/

## Pipeline⭐️
Markdown Files
        │
        ▼
Header Splitter
        │
        ▼
Paragraph-aware Chunking
        │
        ▼
Token-based Chunking
        │
        ▼
Metadata Generation
        │
        ▼
BGE-M3 Embedding
        │
        ▼
ChromaDB
        │
        ▼
Semantic Search

## Installation
git clone ...

cd md_rag

pip install -r requirements.txt

## Build Database
python ingest.py

## Search 
python query.py

=======Question: How did Keynes criticize the Treaty of Versailles?

Result:

[1] Score : 0.3951
File     : A revision of the treaty.md
Header   : PRESS NOTICES
--------------------------------------------------------------------------------
ALVIN JOHNSON in the _NEW REPUBLIC_, April 14, 1920.—“There has been
no failure anywhere to recognise that Keynes’s _Economic Consequences
of the Peace_ requires an ‘answer.’ Too many complacencies have been
assailed by it.... What progress are his critics making in their
attack on it?... There is surprisingly little effort made by American
reviewers to refute the charge that the Treaty is in many respects
in direct violation of the preliminary engagements, nor is anywhere
a serious attempt made to show that those engagements were not
morally binding.... The critics have not seriously shaken K
================================================================================
[2] Score : 0.4078
File     : The economic consequence of the peace.md
Header   : THE COLLECTED WRITINGS OF JOHN MAYNARD KEYNES VOLUME II THE ECONOMIC CONSEQUENCES OF THE PEACE > PREFACE $^{1}$
--------------------------------------------------------------------------------
## PREFACE $^{1}$  
The writer of this book was temporarily attached to the British Treasury during the war and was their official representative at the Paris peace conference up to 7 June 1919; he also sat as deputy for the Chancellor of the Exchequer on the Supreme Economic Council. He resigned from these positions when it became evident that hope could no longer be entertained of substantial modification in the draft terms of peace. The grounds of his objection to the treaty, or rather to the whole policy of the conference towards the economic problems of Europe, will appear in the followin
================================================================================
[3] Score : 0.4208
File     : The economic consequence of the peace.md
Header   : THE COLLECTED WRITINGS OF JOHN MAYNARD KEYNES VOLUME II THE ECONOMIC CONSEQUENCES OF THE PEACE > THE ECONOMIC CONSEQUENCES OF THE PEACE
--------------------------------------------------------------------------------
But there is one respect, I venture to say, in which France is now alone and by reason of which she is isolating herself. France is the only country in the world, whose statesmen have not yet begun to tell the truth to their fellow-countrymen, or even perhaps to themselves. My book has now been published in England for some three months, and, although it has been subjected to much criticism, no one has yet made a serious attempt to controvert my arguments as to Germany's capacity to pay. The progress of events since I wrote has indeed convinced me that the figures I give, so far from being too
================================================================================
[4] Score : 0.4505
File     : The means to prosperity.md
Header   : ESSAYS IN BIOGRAPHY > THE ECONOMIC CONSEQUENCES OF THE PEACE
--------------------------------------------------------------------------------
## THE ECONOMIC CONSEQUENCES OF THE PEACE  
MR. KEYNES'S most famous work, which has been translated into many languages and of which 84,000 copies have been sold in Great Britain and the United States.  
A forecast of the consequences of the Treaty of Versailles.  
Pp. vii + 279. 8s. 6d.  
Mr. Keynes's Works on Monetary Theory  
A TRACT ONMONETARY REFORM  
Pp. viii + 209 7s. 6d.  
A TREATISE ON MONEY  
VOL. I. THE PURE THEORY OF MONEY VOL. II. THE APPLIED THEORY OF MONEY Vol. I. Pp. xvii + 363 Vol. II. Pp. viii + 424 15s. each  
MACMILLAN AND CO., LTD., LONDON  
[End of The Means to Prosperit
================================================================================
[5] Score : 0.4702
File     : A revision of the treaty.md
Header   : PRESS NOTICES
--------------------------------------------------------------------------------
_FORTNIGHTLY REVIEW_, March 1, 1920.—“Mr. Keynes’s book has now been
published three months, and no sort of official reply to it has been
issued. Nothing but the angry cries of bureaucrats have been heard. No
such crushing indictment of a great act of international policy, no
such revelation of the futility of diplomats has even been made.”

_TIMES LITERARY SUPPLEMENT_, April 29, 1920.—“Mr. Keynes ... has
violently attacked the whole work of those who made the Treaty in a
book which exhibits every kind of ability except the political kind....
Mr. Keynes knows everything except the elements of 
=========================================================================



## Configuration

### Path

- BASE_DIR 

- INPUT_DIR 

- CHROMA_DIR 

- COLLECTION_NAME 

### Embedding

- MODEL_NAME = "BAAI/bge-m3"

### Chunk 

CHUNK_SIZE = 700          # tokens

CHUNK_OVERLAP = 120 

### Reranking

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

### Future Work

- Reranker

- Time-Award Vector Search
  
- Multi-query Retrieval

- Incremental Update

### Requirement.txt
chromadb
sentence-transformers
transformers
langchain-text-splitters
torch
tqdm
