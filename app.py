import json
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

# load json file - for FAQs
with open("faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

# each faq is made into a LangChain Document
documents = []
for faq in faqs:
    document = Document(
        page_content=(
            f"Question: {faq['question']}\n"
            f"Answer: {faq['answer']}"
        ),
        metadata={
            "id": faq["id"],
            "source": faq["source"],
        },
    )
    documents.append(document)

# embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# create an in-memory vector store from the documents
# LangChain uses the embedding model to convert the FAQ text into vectors
vector_store = InMemoryVectorStore.from_documents(
    documents=documents,
    embedding=embedding_model,
)

# take user input- a banking question
user_question = input("Ask a banking question: ")

# search for the most similar document
results = vector_store.similarity_search_with_score(user_question, k=1)

# display the result
best_document, similarity_score = results[0]

print("Most relevant FAQ:")
print(best_document.page_content)
print("Source:", best_document.metadata["source"])
print(f"Similarity score: {similarity_score:.3f}")