
# Technical Implementation Plan – RAG Question Answering System

**Course:** Big Data  
**Student Name:** Abdullah HAG HAMIDO  
**Student ID:** 023140465F  

---

## 1. Project Structure
The project will be organized in a clear and simple structure to make the code easy to understand and evaluate.

```text
Big-Data-Capstone-RAG/
├── README.md
├── Proposal.pdf
├── Architecture_Diagram_RAG_Project.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── index/
│   └── faiss_index/
├── src/
│   ├── ingest.py
│   ├── embed_store.py
│   ├── rag_qa.py
│   └── eval.py
└── notebooks/
    └── demo.ipynb
```

---

## 2. Data Collection
The system will use unstructured text documents such as PDF or TXT files.  
These documents will be stored in the `data/raw/` folder.

If real company data is not available, public documents (for example reports or manuals) will be used only for testing purposes.

---

## 3. Text Extraction
PDF documents will be converted into plain text using a PDF loader library.
The extracted text will be saved in the `data/processed/` folder.

The goal of this step is to obtain clean and readable text that can be further processed.

---

## 4. Text Cleaning and Chunking
The extracted text will be cleaned by removing unnecessary spaces and symbols.
After cleaning, the text will be split into smaller chunks.

- Chunk size: 500–1000 tokens  
- Overlap: small overlap to keep context  

Each chunk will be stored with metadata such as document name and chunk ID.

---

## 5. Embedding Creation
Each text chunk will be converted into a vector representation using the embedding model **all-MiniLM-L6-v2**.

The output of this step will be:
- Vector embeddings
- Metadata for each chunk

---

## 6. Vector Storage (FAISS)
The generated embeddings will be stored in a FAISS vector index.
The index will be saved to disk so it can be reused without rebuilding it every time.

This allows fast and efficient semantic search over large document collections.

---

## 7. Retrieval Process
When a user asks a question:
1. The question is converted into an embedding.
2. FAISS is used to retrieve the top-K most relevant chunks.
3. The retrieved chunks are selected as context.

This step ensures that only relevant information is passed to the language model.

---

## 8. Prompt Construction
A prompt will be created using:
- The user question
- The retrieved document chunks
- Simple instructions for the model

The prompt will instruct the model to answer only using the provided context.

---

## 9. Answer Generation
A lightweight language model such as **Phi-3 Mini** or **Mistral 7B Instruct** will be used.
The model will generate the final answer based on the question and retrieved context.

The output will include:
- The final answer
- References to the source documents

---

## 10. Baseline System
A baseline system will be implemented using only the language model without document retrieval.
This baseline will be used to compare performance with the RAG-based system.

---

## 11. Evaluation
The system will be evaluated using a small set of predefined questions.

Evaluation metrics include:
- Answer accuracy
- Response time
- Comparison between baseline and RAG system

The expected result is that the RAG system will provide more accurate and reliable answers.

---

## 12. Final Demo
A simple demo will be provided using a Jupyter Notebook or command-line interface.
The demo will allow users to ask questions and see the generated answers with sources.

---

This technical implementation plan describes the complete steps required to build and evaluate the proposed RAG-based question answering system.
