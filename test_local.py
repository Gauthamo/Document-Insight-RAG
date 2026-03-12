from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1. Setup the Local Model
print("⏳ Connecting to local Ollama...")
llm = ChatOllama(model="llama3.2", temperature=0)

# 2. Test Generation
response = llm.invoke("Write a haiku about a Mac computer.")
print(f"✅ Model Responded:\n{response.content}\n")

# 3. Test Embeddings
print("⏳ Testing Embeddings...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector = embeddings.embed_query("Hello World")
print(f"✅ Embedding Generated: Vector length {len(vector)} (should be 768)")