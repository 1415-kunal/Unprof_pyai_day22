from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_message_histories import ChatMessageHistory


# Load environment variables
load_dotenv()

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load saved FAISS vector database
vector_store = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

print("Vector Store Loaded Successfully!")

# Create Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Load Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
history = ChatMessageHistory()

# Prompt Template
prompt = PromptTemplate(
    input_variables=["history", "context", "question"],
    template="""
You are a helpful AI assistant.

Use the previous conversation and the provided context to answer the user's question.

Rules:
1. Use the chat history to understand follow-up questions.
2. Use ONLY the provided context to answer.
3. If the answer is not available in the context, reply:
"I couldn't find the answer in the provided document."

Previous Conversation:
{history}

Context:
{context}

Current Question:
{question}

Answer:
"""
)

while True:

        query = input("\nYou: ")

        if query.lower() == "exit":
            print("Goodbye!")
            break
        
        # Retrieve relevant chunks
        retrieved_docs = retriever.invoke(query)

        print("\n" + "=" * 60)
        print("Top 3 Relevant Chunks")
        print("=" * 60)

        for i, doc in enumerate(retrieved_docs, start=1):
            print(f"\nChunk {i}\n")
            print(doc.page_content)
            print("-" * 60)

        # Convert chunks into context
        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )
        chat_history = ""

        for message in history.messages:

            if message.type == "human":
                chat_history += f"Human: {message.content}\n"

            elif message.type == "ai":
                chat_history += f"Assistant: {message.content}\n"

        # Create final prompt
        final_prompt = prompt.format(
        history=chat_history,
        context=context,
        question=query
    )

        # Generate answer
        response = llm.invoke(final_prompt)

        print("\n" + "=" * 60)
        print("AI Answer")
        print("=" * 60)
        print(response.content)

        history.add_user_message(query)
        history.add_ai_message(response.content)

        # print("\n" + "=" * 60)
        # print("CHAT HISTORY")
        # print("=" * 60)

        # for message in history.messages:
        #     print(f"{type(message).__name__}: {message.content}")