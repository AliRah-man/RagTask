"""
Indexing Pipeline for RAG System
Loads the knowledge base, splits into chunks, embeds, and stores in ChromaDB
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Load environment variables
load_dotenv()

# Configuration
DATA_PATH = "data/ai_knowledge_base.txt"
CHROMA_PATH = "./chroma_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def load_documents():
    """Load the knowledge base text file"""
    print(f"📄 Loading document from {DATA_PATH}...")
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} document(s)")
    return documents


def split_documents(documents):
    """Split documents into chunks using RecursiveCharacterTextSplitter"""
    print(f"✂️ Splitting documents (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def create_vector_store(chunks):
    """Create embeddings and store in ChromaDB"""
    print("🔮 Creating embeddings and storing in ChromaDB...")
    
    # Initialize OpenAI embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Clear existing database if it exists
    if os.path.exists(CHROMA_PATH):
        import shutil
        shutil.rmtree(CHROMA_PATH)
        print("🗑️ Cleared existing vector store")
    
    # Create and persist the vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"✅ Vector store created at {CHROMA_PATH}")
    return vectorstore


def main():
    """Main indexing pipeline"""
    print("\n" + "="*50)
    print("🚀 RAG INDEXING PIPELINE")
    print("="*50 + "\n")
    
    # Step 1: Load documents
    documents = load_documents()
    
    # Step 2: Split into chunks
    chunks = split_documents(documents)
    
    # Step 3: Create vector store
    vectorstore = create_vector_store(chunks)
    
    print("\n" + "="*50)
    print("✨ INDEXING COMPLETE!")
    print(f"📊 Total chunks indexed: {len(chunks)}")
    print(f"📁 Vector store location: {CHROMA_PATH}")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()
