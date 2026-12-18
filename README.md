
# 📚 DocuAI — RAG-Powered Document Assistant

DocuAI is an AI-powered document assistant that enables users to
upload PDF and TXT files and ask questions about their content
using Retrieval-Augmented Generation (RAG).

Instead of relying solely on the LLM's general knowledge, the
application retrieves relevant information from uploaded documents
and uses it to generate context-grounded answers.

## ✨ Features

- Upload multiple PDF and TXT documents.
- Store uploaded documents locally.
- Extract and split document content into smaller chunks.
- Generate semantic embeddings using Hugging Face.
- Index and retrieve document chunks using FAISS.
- Generate context-aware answers using Google Gemini.
- Display retrieved source documents and PDF page numbers.
- Interactive chat interface with conversation history.
- Support for starting new conversations.

## 🏗️ RAG Architecture

The application consists of two main pipelines.

### 1. Document Indexing Pipeline

```mermaid
flowchart TD
    A[PDF and TXT Documents] --> B[Document Loading]
    B --> C[Text Chunking]
    C --> D[Hugging Face Embeddings]
    D --> E[FAISS Vector Store]
```

### 2. Retrieval and Generation Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Query Embedding]
    B --> C[FAISS Similarity Search]
    D[(FAISS Vector Store)] --> C
    C --> E[Top K Relevant Chunks]
    E --> F[Prompt Template]
    A --> F
    F --> G[Google Gemini LLM]
    G --> H[Generated Answer]
    E --> I[Retrieved Source Documents]
```

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Experimentation | Jupyter Notebook |
| User Interface | Streamlit |
| RAG Framework | LangChain |
| PDF Processing | PyPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| Retrieval Strategy | Semantic Similarity Search |
| Generation Model | Google Gemini 3 Flash |
| Prompt Engineering | PromptTemplate |
| RAG Chain | RetrievalQA |

## ⚙️ RAG Configuration

| Parameter | Value |
|---|---|
| Chunk Size | 700 characters |
| Chunk Overlap | 50 characters |
| Embedding Dimensions | 384 |
| Embedding Device | CPU |
| Normalize Embeddings | True |
| Retrieval Top-K | 3 |
| Chain Type | stuff |
| LLM Temperature | 1.0 |

## 🧠 Technical Decisions

### Embedding Model

The `sentence-transformers/all-MiniLM-L6-v2` model was selected
as a lightweight baseline for English semantic search.

It generates 384-dimensional embeddings, supports local CPU
inference, and does not require a paid embedding API.

### FAISS Vector Store

FAISS was selected for efficient vector indexing and similarity
search. The project uses an in-memory index.

### Chunking Strategy

RecursiveCharacterTextSplitter is used to preserve natural text
boundaries where possible. A chunk size of 700 characters and an
overlap of 50 characters were selected as initial baseline values.

### Google Gemini

Gemini generates answers using retrieved document context.
The prompt instructs the model to avoid unsupported information
and acknowledge when an answer cannot be found.

## 📂 Project Structure

```text
DocuAI/
├── main.ipynb
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── uploads/
```

- `main.ipynb`: Step-by-step RAG implementation and experimentation.
- `app.py`: Complete Streamlit application.
- `requirements.txt`: Project dependencies.
- `uploads/`: Locally stored documents.

## 🚀 Installation and Setup

### 1. Create a virtual environment

Python 3.12 is recommended.

```bash
python -m venv venv
```

### 2. Activate the virtual environment

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Obtain a Google Gemini API key

Create an API key using Google AI Studio:

https://aistudio.google.com/apikey

Enter the API key in the application sidebar.

Never commit API keys to the repository.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## 💬 How to Use

1. Enter your Google API key.
2. Upload one or multiple PDF or TXT documents.
3. Click **Process Documents**.
4. Wait until document indexing is completed.
5. Enter a question in the chat interface.
6. Read the generated answer.
7. Expand Source Documents to inspect the retrieved context.

## 📊 Sample Results

The application was demonstrated using fictional NovaTech
employee handbook and IT knowledge base documents.

| Metric | Result |
|---|---|
| Uploaded Files | 2 |
| Document Objects | 7 |
| Generated Chunks | 27 |
| Average Length Before Splitting | 2,214 characters |
| Average Length After Splitting | 593 characters |
| Embedding Dimensions | 384 |

### Example Question

**User:**

What is the annual training budget?

**Assistant:**

Each employee receives an annual training budget of USD 600.

### Missing Information

**User:**

Who is the CEO of NovaTech?

**Expected Assistant Response:**

I don't know.

## 🔒 Security and Privacy

- API keys should never be hardcoded or committed.
- Original uploaded documents are stored locally.
- Embeddings are generated locally using Hugging Face.
- Retrieved document chunks and user questions are sent to Gemini.
- Only upload documents that you are authorized to process and
  share with the external model provider.

## ⚠️ Current Limitations

- Scanned PDFs require OCR, which is not currently supported.
- The FAISS index is stored in memory and must be rebuilt after
  restarting the application.
- Chat history is maintained during the current session.
- Follow-up questions do not automatically include previous
  conversation context.
- RetrievalQA is a legacy LangChain API used for learning purposes.
- Retrieved context does not guarantee factual accuracy.
- Comprehensive RAG evaluation has not yet been performed.

## 🔮 Future Improvements

- Persistent FAISS index storage.
- Hybrid search and reranking.
- OCR support for scanned documents.
- RAG evaluation metrics.
- Multilingual embedding models.
- Conversational memory.
- Improved document management.
- User authentication and cloud deployment.

## 👩‍💻 Author

**Zeinab Srour**

Senior Mobile Engineer | AI Engineering Learner

This project is part of my hands-on AI engineering learning
journey, focusing on embeddings, vector search, semantic retrieval,
prompt engineering, and Retrieval-Augmented Generation.
