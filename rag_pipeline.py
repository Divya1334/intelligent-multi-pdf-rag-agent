from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
def extract_text_from_pdf(pdf_file):

    reader = PdfReader(pdf_file)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:
            extracted_pages.append({
                "page": page_number,
                "text": text
            })

    return extracted_pages

def create_chunks(pages, filename):

    documents = []

    for page in pages:
        documents.append(
            Document(
                page_content=page["text"],
                metadata={
                    "source": filename,
                    "page": page["page"]
                }
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    return chunks

def create_vector_store(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store

def retrieve_documents(vector_store, question):

    relevant_documents = vector_store.similarity_search(
        question,
        k=3
    )

    return relevant_documents



def generate_answer(question, relevant_documents, chat_history=""):

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.3
    )

    context = ""

    for doc in relevant_documents:
        context += (
            f"\nSource: {doc.metadata['source']}"
            f"\nPage: {doc.metadata['page']}"
            f"\nContent: {doc.page_content}\n"
        )

    prompt = f"""
    You are a helpful PDF AI assistant.

    Previous conversation:
    {chat_history}

    Use the previous conversation to understand
    follow-up questions.

    Answer using only the information in the
    retrieved PDF context.

    If the answer is unavailable, say so clearly.

    Context:
    {context}

    Current question:
    {question}
    """

    response = llm.invoke(prompt)

    if isinstance(response.content, str):
        return response.content

    return "\n".join(
        item["text"]
        for item in response.content
        if item.get("type") == "text"
    )
