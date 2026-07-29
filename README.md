# Local Retrieval-Augmented Generation (RAG) System

A local Retrieval-Augmented Generation pipeline implemented using LangChain, ChromaDB, HuggingFace Embeddings, and Groq Llama 3.1. 

This project ingests custom text documents, indexes them in a local vector database, performs semantic similarity searches, and generates context-bound responses using Llama 3.1 to minimize model hallucinations.

---

## Technical Architecture

* Orchestration Framework: LangChain
* Vector Store: ChromaDB
* Embeddings Model: sentence-transformers/all-MiniLM-L6-v2 (HuggingFace)
* LLM Engine: llama-3.1-8b-instant (Groq API)
* Document Processing: TextLoader and RecursiveCharacterTextSplitter

---

## System Design and Data Flow

1. Document Ingestion: Loads external plain text files from the local directory.
2. Text Chunking and Indexing: Splits input documents using RecursiveCharacterTextSplitter (300-character chunks with a 50-character overlap), generates dense vector embeddings, and stores them in ChromaDB.
3. Similarity Search: Queries the ChromaDB vector index to retrieve the top nearest neighbor text chunks based on semantic similarity.
4. Grounded Response Generation: Constructs a strict, context-constrained prompt for the Groq Llama 3.1 model. If the target query cannot be answered using the provided context, the system returns a standard fallback statement.

---

## Setup and Installation

### 1. Repository Setup
Clone the repository and navigate to the project directory:

git clone https://github.com/thelmaBangsi/AIEngineeringPractical2.git
cd AIEngineeringPractical2

### 2. Environment Configuration
Create and activate a Python virtual environment, then install project dependencies:

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

### 3. API Credentials
Obtain an API key from the Groq Console and export it to your environment:

export GROQ_API_KEY="your_groq_api_key_here"

### 4. Application Execution
Ensure your knowledge base file is located in the data directory and execute the main pipeline script:

python3 main.py

---

## Example Execution Output

Loading Knowledge Base...
Chunking Document...
Total Chunks Created: 3
Indexing in ChromaDB...

Local RAG System Ready. Type 'exit' to quit.

Ask a question about your document: who has to lead the briefing

Retrieving Context...
[Retrieved Context]:
Shift Briefing Protocol: All supervisory staff must lead a 10-minute pre-shift alignment briefing before peak hours.

Generating Grounded Response...
[Final RAG Output]:
All supervisory staff must lead the briefing.

## Example Output & Grounding Test

--- Test Query 1 (Valid Context) ---
User Query: Who has to lead the briefing?
Retrieved Context: All supervisory staff must lead a 10-minute pre-shift alignment briefing.
RAG Output: All supervisory staff must lead the briefing.

--- Test Query 2 (Out-of-Context Query) ---
User Query: Where is the president?
Retrieved Context: None matching.
RAG Output: I cannot answer this question based on the provided context.
