import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma

# --- NEW IMPORTS FOR LCEL (Modern LangChain) ---
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Configuration
PDF_PATH = "data/source.pdf"
DB_PATH = "chroma_db"

class RAGService:
    def __init__(self):
        # Initialize Embeddings and LLM
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=ollama_url)
        self.llm = ChatOllama(model="llama3.2", temperature=0, base_url=ollama_url)
        

    def ingest_data(self, file_path):
        """
        Reads a PDF, splits it, and saves it to the Vector DB.
        """
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found at {file_path}")
            return

        print(f"📄 Loading {file_path}...")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        print("✂️ Splitting document...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        print("💾 Saving to Vector Database...")
        # Create/Update the local database
        Chroma.from_documents(
            documents=splits, 
            embedding=self.embeddings, 
            persist_directory=DB_PATH
        )
        print("✅ Ingestion Complete!")

    def query(self, question):
        """
        Retrieves context and generates an answer using LCEL.
        """
        # 1. Connect to the existing Vector DB
        vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=self.embeddings)
        retriever = vectorstore.as_retriever()

        # 2. Define the System Prompt
        # This instructs the AI on how to behave and use the context
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        # 3. Build the Chain (The Modern Way)
        # Step A: "Stuff" the docs into the prompt
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        # Step B: Connect the retriever to Step A
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        # 4. Execute
        # Note: We pass "input", not "query"
        response = rag_chain.invoke({"input": question})
        
        # The response is a dictionary containing 'answer', 'context', and 'input'
        return response["answer"]

# --- TEST BLOCK ---
if __name__ == "__main__":
    service = RAGService()
    
    # Check if DB exists, if not, prompt to ingest
    if not os.path.exists(DB_PATH) and os.path.exists(PDF_PATH):
        print("⚠️ No database found.")
        user_input = input("Do you want to ingest the PDF now? (y/n): ")
        if user_input.lower() == 'y':
            service.ingest_data(PDF_PATH)

    if os.path.exists(DB_PATH):
        q = input("\n🔎 Ask a question about your PDF: ")
        if q:
            print("\n🤖 Thinking...")
            answer = service.query(q)
            print(f"\nAnswer:\n{answer}")
    else:
        print("\n❌ Setup required: Please put a file in 'data/source.pdf' and run ingestion.")