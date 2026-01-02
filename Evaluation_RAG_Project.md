
# Evaluation

## 1. Evaluation Objective
The goal of the evaluation is to measure the effectiveness of the proposed Retrieval-Augmented Generation (RAG) system and compare it with a baseline approach that uses a language model without document retrieval. The evaluation focuses on answer accuracy, relevance, and reliability.

---

## 2. Evaluation Setup

### 2.1 Dataset
The evaluation is performed using a small collection of unstructured text documents stored in the system, specifically an employee handbook containing information about working hours, leave policies, annual leave, sick leave, and public holidays.

From these documents, a set of test questions was created. Each question has a known correct answer based on the document content.

### 2.2 Test Questions
Examples of evaluation questions include:
- What are the standard working hours?
- How many days of annual leave do employees get?
- Is overtime allowed and under what conditions?

These questions represent realistic user queries that employees might ask.

---

## 3. Baseline System
The baseline system uses a language model without document retrieval. The model answers questions based only on its internal knowledge.

This approach may result in:
- Incorrect answers
- Hallucinated information
- Answers that are not aligned with company-specific documents

---

## 4. RAG-Based System
The proposed system uses a Retrieval-Augmented Generation (RAG) approach:
1. The user question is converted into an embedding.
2. Relevant document chunks are retrieved from a FAISS vector database.
3. The retrieved context is passed to the language model.
4. The model generates an answer based on the retrieved documents.

This approach ensures that answers are grounded in real documents and can include source references.

---

## 5. Evaluation Metrics

### 5.1 Answer Accuracy
Answers were manually checked against the document content to verify correctness.

- Correct: The answer matches the document content.
- Incorrect: The answer is wrong or incomplete.

### 5.2 Hallucination Rate
Hallucination occurs when the model generates information that does not exist in the documents.

- The baseline model showed a higher hallucination rate.
- The RAG system significantly reduced hallucinations.

### 5.3 Response Time
Response time was measured informally.

- The baseline system is fast but unreliable.
- The RAG system is slightly slower due to retrieval but more reliable.

---

## 6. Results

| System | Accuracy | Hallucinations | Source Transparency |
|------|---------|---------------|--------------------|
| Baseline (LLM only) | Medium | High | No |
| RAG System | High | Very Low | Yes |

The RAG-based system consistently produced more accurate and reliable answers.

---

## 7. Discussion
The evaluation results show that combining document retrieval with a language model improves answer quality. The RAG system reduces hallucinations and provides answers that are aligned with the source documents.

---

## 8. Conclusion
The evaluation demonstrates that the RAG-based system outperforms a baseline language model without retrieval. The system is suitable for enterprise document analysis and supports reliable decision-making.
