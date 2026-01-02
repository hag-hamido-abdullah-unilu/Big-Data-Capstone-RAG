
# Architecture Diagram – RAG Question Answering System

**Student Name:** Abdullah HAG HAMIDO  
**Student ID:** 023140465F  
**Course:** Big Data  

---

## 1. System Architecture Diagram

```text
                     ┌──────────────────────────────┐
                     │          User / UI           │
                     │ (Web page / CLI / Notebook)  │
                     └───────────────┬──────────────┘
                                     │ Question
                                     v
                     ┌──────────────────────────────┐
                     │        Query Handler          │
                     │  (RAG Pipeline Controller)    │
                     └───────────────┬──────────────┘
                                     │
                          (1) Embed the question
                                     │
                                     v
                     ┌──────────────────────────────┐
                     │     Embedding Model           │
                     │   (all-MiniLM-L6-v2)          │
                     └───────────────┬──────────────┘
                                     │ Query Vector
                                     v
                     ┌──────────────────────────────┐
                     │         Vector Store          │
                     │        (FAISS Index)          │
                     └───────────────┬──────────────┘
                                     │ Top-K relevant chunks
                                     v
                     ┌──────────────────────────────┐
                     │      Context Builder          │
                     │ (merge chunks + citations)    │
                     └───────────────┬──────────────┘
                                     │ Prompt = Question + Context
                                     v
                     ┌──────────────────────────────┐
                     │     LLM (Generator)           │
                     │ (Phi-3 Mini / Mistral 7B)     │
                     └───────────────┬──────────────┘
                                     │ Final Answer + Sources
                                     v
                     ┌──────────────────────────────┐
                     │          Response             │
                     │   Answer + Evidence snippets  │
                     └──────────────────────────────┘
```

---

## 2. Data Ingestion Pipeline (Offline Processing)

```text
   ┌───────────────────────────┐
   │ Documents (PDF / TXT)     │
   └──────────────┬────────────┘
                  │
                  v
   ┌───────────────────────────┐
   │  Text Extraction           │
   │ (PDF loader / parser)      │
   └──────────────┬────────────┘
                  │ Clean text
                  v
   ┌───────────────────────────┐
   │ Chunking / Splitting       │
   │ (e.g., 500-1000 tokens)    │
   └──────────────┬────────────┘
                  │ Chunks
                  v
   ┌───────────────────────────┐
   │ Embeddings Creation        │
   │ (all-MiniLM-L6-v2)         │
   └──────────────┬────────────┘
                  │ Vectors + metadata
                  v
   ┌───────────────────────────┐
   │ Vector Store (FAISS)       │
   │ + Metadata (doc, page, id) │
   └───────────────────────────┘
```

---

## 3. Component Explanation

- **User / UI:** Interface where the user submits questions.
- **Query Handler:** Controls the RAG workflow and connects all components.
- **Embedding Model:** Converts text and questions into vector representations.
- **Vector Store (FAISS):** Stores vectors and retrieves the most relevant chunks.
- **Context Builder:** Combines retrieved chunks into a structured context.
- **LLM Generator:** Generates the final answer using the provided context.

---

This architecture shows how retrieval and generation are combined to provide accurate answers based on company documents.
