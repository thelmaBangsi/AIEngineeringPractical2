import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

def run_rag_pipeline(user_query: str):
    print("--- 1. Loading External Knowledge Base ---")
    loader = TextLoader("data/knowledge.txt")
    documents = loader.load()

    print("--- 2. Chunking Document ---")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    print(f"Total Chunks Created: {len(chunks)}")

    print("--- 3. Generating Vector Embeddings & Indexing in ChromaDB ---")
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory="./chroma_db"
    )

    print("--- 4. Retrieving Relevant Context via Vector Similarity ---")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    relevant_docs = retriever.invoke(user_query)

    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    print("\n[Retrieved Context Chunk]:")
    print(context_text)
    print("-" * 50)

    print("--- 5. Generating Grounded Response via Google Gemini ---")
    prompt_template = ChatPromptTemplate.from_template("""
    You are an AI assistant answering questions based strictly on the provided context.
    If the context does not contain the answer, state clearly: "I cannot find this information in the knowledge base."

    Context:
    {context}

    Question: 
    {question}

    Answer:
    """)

    formatted_prompt = prompt_template.format(context=context_text, question=user_query)

    llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    response = llm.invoke(formatted_prompt)

    print("\n[Final RAG Output from Gemini]:")
    print(response.content)

if __name__ == "__main__":
    print("\n RAG System Ready! Type 'exit' to quit.\n")
    while True:
        user_query = input("\nAsk a question about your document: ")
        if user_query.lower() == 'exit':
            break
        run_rag_pipeline(user_query)
