
# Big Data Capstone Project – RAG Question Answering System

**Student Name:** Abdullah HAG HAMIDO  
**Student ID:** 023140465F  
**Course:** Big Data  

---

## 1. Project Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system for question answering over unstructured documents.  
The goal is to help users quickly find accurate answers from company documents such as policies or reports.

Instead of using a language model alone, the system first retrieves relevant document sections and then generates answers based only on those documents. This approach reduces hallucinations and improves reliability.

---

## 2. Project Architecture
The system follows a standard RAG architecture with the following main components:

1. Document ingestion and preprocessing  
2. Text chunking and embedding generation  
3. Vector storage using FAISS  
4. Semantic retrieval of relevant chunks  
5. Answer generation using a language model  

A detailed architecture description is available in:
- `Architecture_Diagram_RAG_Project.md`

---

## 3. Project Structure
```
BIG-DATA-CAPSTONE-RAG/
├── .gitignore                
├── requirements.txt          
├── README.md
├── Proposal.pdf
├── Architecture_Diagram_RAG_Project.md
├── Technical_Implementation_Plan_RAG_Project.md
├── Evaluation_RAG_Project.md
├── data/
│   └── raw/
│       └── employee_handbook.txt
├── src/
│   ├── ingest.py
│   ├── embed_store.py
│   └── rag_qa.py
└── index/
    └── faiss_index/           

```

---

## 4. Technologies Used
- **Python**
- **Sentence Transformers** (for embeddings)
- **FAISS** (vector database)
- **Hugging Face Transformers** (local language model)
- **PyMuPDF** (PDF text extraction)

The system is designed to run on **CPU only**, without requiring a GPU.

---

## 5. How to Run the Project

### 5.1 Install Dependencies
```bash
pip install sentence-transformers faiss-cpu transformers torch pymupdf
```

---

### 5.2 Add Documents
Place your documents in:
```
data/raw/
```
Supported formats:
- `.txt`
- `.pdf` (text-based PDFs)

---

### 5.3 Run Data Ingestion
```bash
python src/ingest.py
```
This step:
- Extracts text
- Cleans it
- Splits it into chunks
- Saves results in `data/processed/`

---

### 5.4 Create Embeddings and FAISS Index
```bash
python src/embed_store.py
```
This step:
- Converts chunks into embeddings
- Builds a FAISS index
- Saves the index and metadata

---

### 5.5 Run the RAG Question Answering System
```bash
python src/rag_qa.py
```
You can then ask questions such as:
- *What are the standard working hours?*
- *How many days of annual leave do employees get?*

The system will return:
- A generated answer
- The document chunks used as sources

---

## 6. Evaluation
The evaluation compares:
- A baseline language model (without retrieval)
- The RAG-based system

Results show that the RAG system provides more accurate answers and significantly reduces hallucinations.

Detailed evaluation results are available in:
- `Evaluation_RAG_Project.md`

---

## 7. Conclusion
This project demonstrates how Big Data techniques, vector databases, and language models can be combined to build a reliable document question answering system. The RAG approach improves trust and accuracy compared to using a language model alone.

---

## 8. Future Improvements
Possible future work includes:
- Using larger datasets
- Improving chunking strategies
- Adding a web-based user interface
- Supporting more document formats
