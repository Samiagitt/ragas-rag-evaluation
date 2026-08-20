# Simple RAG Pipeline Evaluation with RAGAS

A simple PDF-based RAG pipeline built with LangChain, ChromaDB, and OpenAI. This project explores how RAGAS can be used to evaluate retrieval and response quality.

## Overview

The pipeline loads a PDF about sustainable development, splits it into chunks, stores the chunks in ChromaDB, retrieves relevant information, and generates answers using an OpenAI model.

I created 10 question-and-reference-answer pairs and evaluated the pipeline with four RAGAS metrics:

- **Answer Relevancy:** Does the response directly answer the question?
- **Context Precision:** Are relevant chunks ranked highly?
- **Faithfulness:** Is the response supported by the retrieved context?
- **Context Recall:** Did retrieval find all the required information?

## Pipeline

```mermaid
flowchart LR
    A[PDF] --> B[Split]
    B --> C[ChromaDB]
    C --> D[Retrieve]
    D --> E[Generate]
    E --> F[RAGAS Evaluation]
```

## Technologies

- Python
- LangChain
- ChromaDB
- OpenAI
- RAGAS
- Pandas
- PyPDF

## Results

| Metric | Average Score |
|---|---:|
| Answer Relevancy | 0.620 |
| Context Precision | 1.000 |
| Faithfulness | 0.975 |
| Context Recall | 0.900 |

The pipeline was highly faithful, and retrieval found the required information for 9 out of 10 questions.

For one question about the three pillars of sustainable development, the retrieved context did not include the third pillar. The model correctly said that the complete answer was unavailable instead of inventing information.

The evaluation also revealed duplicate retrieved chunks. This indicates that document IDs, vector-store persistence, and result deduplication should be improved.

## Dataset Format

Each evaluation sample contains:

```python
{
    "user_input": question,
    "retrieved_contexts": contexts,
    "response": generated_answer,
    "reference": expected_answer
}
```

The results are saved to:

```text
evaluation_results.csv
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

Create a `.env` file:

```env
OPENAI_API_KEY=your-openai-api-key
```

## Requirements

```txt
langchain
langchain-community==0.3.31
langchain-text-splitters
langchain-openai
langchain-chroma
chromadb
pypdf
ragas==0.3.9
openai
python-dotenv
pandas
```

## Model Configuration

```python
LLM_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
```

## Key Learnings

- High Context Precision does not always mean high Context Recall.
- A relevant retrieved chunk may still be missing an important fact.
- Faithfulness shows whether the answer is grounded in the context.
- Multiple metrics should be used together to evaluate a RAG system.
- RAGAS can reveal retrieval problems that are difficult to notice through manual testing.

## Future Improvements

- Remove duplicate chunks
- Test different chunk sizes and retrieval settings
- Add Noise Sensitivity and Answer Correctness
- Expand the evaluation dataset
- Compare multiple models
