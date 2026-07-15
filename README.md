# RAG Chatbot with Conversation Memory

A Retrieval-Augmented Generation (RAG) chatbot built using **LangChain**, **FAISS**, **Hugging Face Embeddings**, and **Google Gemini**. This project extends a basic RAG pipeline by adding **conversation memory**, allowing the chatbot to understand follow-up questions using previous chat history.

---

## Features

* Load and process PDF documents
* Store document embeddings using FAISS
* Retrieve the most relevant document chunks
* Generate answers using Google Gemini
* Maintain conversation history with LangChain
* Support multi-turn conversations
* Command-line interface (CLI)

---

## Tech Stack

* Python
* LangChain
* Google Gemini API
* Hugging Face Embeddings
* FAISS
* python-dotenv

---

## Project Structure

```text
Day22_RAG_Conversation_Memory/
│
├── app.py                  # Main chatbot application
├── create_vector_db.py     # Creates the FAISS vector database
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
├── .env                    # API key configuration
├── data/
│   └── sample.pdf          # PDF document
└── vector_store/           # Saved FAISS index
```

---

## How It Works

1. Load the PDF document.
2. Split the document into smaller chunks.
3. Generate embeddings using Hugging Face.
4. Store embeddings in a FAISS vector database.
5. Accept a user's question.
6. Retrieve the most relevant document chunks.
7. Include the retrieved context and previous conversation in the prompt.
8. Generate an answer using Google Gemini.
9. Save the conversation history for follow-up questions.

---

## Workflow

```text
PDF
 │
 ▼
Load Document
 │
 ▼
Split into Chunks
 │
 ▼
Generate Embeddings
 │
 ▼
Store in FAISS
 │
 ▼
User Question
 │
 ▼
Retrieve Relevant Chunks
 │
 ├───────────────┐
 ▼               │
Chat History     │
 │               │
 └──────┬────────┘
        ▼
 Prompt Template
        ▼
 Google Gemini
        ▼
 AI Response
        ▼
Save Conversation History
```

---

## Installation

### Clone the repository

```bash
git clone <repository-url>
cd Day22_RAG_Conversation_Memory
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key
```

---

## Create the Vector Database

```bash
python create_vector_db.py
```

---

## Run the Chatbot

```bash
python app.py
```

Example:

```text
You: What is Machine Learning?

AI:
Machine Learning is a branch of Artificial Intelligence.

You: Explain it in simple words.

AI:
Machine Learning teaches computers to learn from data without being explicitly programmed.

You: exit

Goodbye!
```

---

## Learning Outcomes

Through this project, you will learn:

* Retrieval-Augmented Generation (RAG)
* Vector databases using FAISS
* Hugging Face embedding models
* Google Gemini integration with LangChain
* Prompt engineering
* Conversation memory
* Multi-turn chatbot development

---

## Future Improvements

* FastAPI REST API
* Streamlit web interface
* Chat history stored in a database
* History-aware retrieval
* Support for multiple PDF documents
* Persistent conversation sessions

---

## Author

**Kunal Walunj**

Third-Year B.Tech Student (Artificial Intelligence & Data Science)

Passionate about Artificial Intelligence, Machine Learning, Data Science, and Building Real-World AI Applications.
