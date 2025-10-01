from fastapi import FastAPI
from pydantic import BaseModel
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound, formatters
from googleapiclient.discovery import build
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# ------------------------------
# Setup
# ------------------------------
load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY", "YOUR_YOUTUBE_API_KEY_HERE")

app = FastAPI()

# ------------------------------
# Helpers
# ------------------------------
def extract_video_id(url: str) -> str | None:
    parsed_url = urlparse(url)
    if parsed_url.hostname in ("www.youtube.com", "youtube.com"):
        query = parse_qs(parsed_url.query)
        return query.get("v", [None])[0]
    if parsed_url.hostname == "youtu.be":
        return parsed_url.path.lstrip("/")
    return None


def build_qa_chain(video_id: str):
    """Build retriever + chain for a given YouTube video."""
    # --- Metadata ---
    youtube = build('youtube', 'v3', developerKey=API_KEY)
    response = youtube.videos().list(part='snippet', id=video_id).execute()
    if response['items']:
        snippet = response['items'][0]['snippet']
        title = snippet.get('title', '')
        description = snippet.get('description', '')
    else:
        title, description = "", ""

    # --- Transcript ---
    transcript_text = ""
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['en'])
        formatter = formatters.TextFormatter()
        transcript_text = formatter.format_transcript(transcript_list)
    except (TranscriptsDisabled, NoTranscriptFound):
        transcript_text = ""

    full_text = f"Title: {title}\n\nDescription:\n{description}\n\nTranscript:\n{transcript_text}"

    doc = Document(page_content=full_text, metadata={'video_id': video_id, 'title': title})

    # --- Split + Embeddings ---
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents([doc])

    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embedding_model)
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    # --- LLM ---
    llm = HuggingFaceEndpoint(repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1", task="text-generation")
    chat_model = ChatHuggingFace(llm=llm)

    # --- Chain ---
    template1 = PromptTemplate(
        template="You are an assistant. Answer the question based on the following context:\n\n{context}\n\nQuestion: {topic}\nAnswer:",
        input_variables=['context', 'topic']
    )
    parser = StrOutputParser()
    chain = template1 | chat_model | parser

    return retriever, chain


# ------------------------------
# API Models
# ------------------------------
class QARequest(BaseModel):
    url: str
    question: str


# ------------------------------
# API Endpoints
# ------------------------------
@app.post("/ask")
def ask_video_question(data: QARequest):
    # 1. Extract video ID
    video_id = extract_video_id(data.url)
    if not video_id:
        return {"error": "Invalid YouTube URL"}

    # 2. Build chain
    retriever, chain = build_qa_chain(video_id)

    # 3. Run retrieval + QA
    retrieved_docs = retriever.get_relevant_documents(data.question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    result = chain.invoke({'context': context, 'topic': data.question})

    return {
        "video_id": video_id,
        "answer": result
    }
