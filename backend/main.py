import litellm
# litellm._turn_on_debug()

import os
# os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1" #Remove this if you have symlink permission in your environment. This is a workaround for environments like Google Colab that don't allow symlinks. 

import json
import uuid
import asyncio
from typing import List, Optional
import io
import uuid
from pypdf import PdfReader
from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select , delete
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat, DocumentStream
from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions, AcceleratorDevice
from docling.chunking import HierarchicalChunker

from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVectorParams
from qdrant_client.models import Filter, FieldCondition, MatchValue, Prefetch, FusionQuery, Fusion, SparseVector

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from pydantic import BaseModel

from strands import Agent
from strands.models.litellm import LiteLLMModel
from torch import chunk 

from tools import WorkspaceTools
from fastapi.responses import StreamingResponse
from database import get_db, SessionLocal
from models import Conversation, Message as DBMessage
from contextlib import asynccontextmanager

load_dotenv()


class RenameRequest(BaseModel):
    title: str

# --- Initialize RAG Globals ---
print("Loading Embedding Model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

print("Loading Sparse (BM25) Model...")
sparse_embedding_model = SparseTextEmbedding(model_name="Qdrant/bm25")

qdrant = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "chat_documents"

if not qdrant.collection_exists(COLLECTION_NAME):
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(size=384, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()
        }
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    # This runs on startup
    yield
    # This runs on shutdown, cleanly closing Qdrant before Python teardown
    print("Shutting down... Closing Qdrant client.")
    qdrant.close()

# --- UPDATE THIS: Attach the lifespan to your app ---
app = FastAPI(title="Chatbot API", version="1.0.0", lifespan=lifespan)

# client = AsyncOpenAI(
#     api_key=os.environ.get("GROQ_API_KEY"),
#     base_url="https://api.groq.com/openai/v1"
# )

# --- Initialize Strands Provider for Groq ---
# We use LiteLLMModel to connect Strands to Groq's OpenAI-compatible API
model = LiteLLMModel(
    client_args={
        "api_key": os.environ["GROQ_API_KEY"],
    },
    # model_id="groq/llama-3.1-8b-instant", # Keep this as is
    # model_id="groq/llama-3.3-70b-versatile", # Keep this as is
    model_id="groq/openai/gpt-oss-120b", # Keep this as is
    params={
        "temperature": 0.2, 
    }
)
# Instantiate the tools using the secure dependency injection pattern
workspace_tools = WorkspaceTools(
    qdrant=qdrant,
    embedding_model=embedding_model,
    sparse_embedding_model=sparse_embedding_model,
    session_factory=SessionLocal
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Hardcoded user ID for Phase 4 (prepping for Phase 5 Auth)
CURRENT_USER_ID = "user_123"

# ------------------------------------------------------------------
# Data Models
# ------------------------------------------------------------------
class ChatRequest(BaseModel):
    conversation_id: Optional[uuid.UUID] = None
    content: str  # The new user prompt
    message_id: Optional[uuid.UUID] = None        # ID for new messages
    edit_message_id: Optional[uuid.UUID] = None   # ID if we are editing an old message

class MessageOut(BaseModel):
    id: uuid.UUID
    role: str
    content: str

    class Config:
        from_attributes = True

class ConversationOut(BaseModel):
    id: uuid.UUID
    title: str

    class Config:
        from_attributes = True

# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "FastAPI backend is running smoothly!"}

@app.get("/conversations", response_model=List[ConversationOut])
async def list_conversations(db: AsyncSession = Depends(get_db)):
    """Fetch all conversations for the sidebar."""
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == CURRENT_USER_ID)
        .order_by(Conversation.created_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()

@app.get("/conversations/{conversation_id}/messages", response_model=List[MessageOut])
async def get_conversation_messages(conversation_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Fetch all historical messages for a selected conversation."""
    stmt = (
        select(DBMessage)
        .where(DBMessage.conversation_id == conversation_id)
        .order_by(DBMessage.created_at.asc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@app.put("/conversations/{conversation_id}")
async def rename_conversation(conversation_id: uuid.UUID, req: RenameRequest, db: AsyncSession = Depends(get_db)):
    conv = await db.get(Conversation, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    conv.title = req.title
    await db.commit()
    return {"status": "success"}

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Deletes a conversation and cascades to delete all its messages."""
    conv = await db.get(Conversation, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    await db.delete(conv)
    await db.commit()
    return {"status": "success"}



@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...), 
    conversation_id: uuid.UUID = Form(...),
    db: AsyncSession = Depends(get_db)
):
    # 1. Validate File Types
    allowed_extensions = (".pdf", ".docx", ".pptx", ".md", ".html")
    if not file.filename.lower().endswith(allowed_extensions):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file format. Please upload PDF, DOCX, PPTX, MD, or HTML."
        )
    
    # 2. Database Conversation Logic
    conv = await db.get(Conversation, conversation_id)
    if not conv:
        conv = Conversation(
            id=conversation_id, 
            title=f"Doc: {file.filename[:20]}",
            user_id=CURRENT_USER_ID
        )
        db.add(conv)
        await db.commit()

    # 3. Configure Docling (VLM applied ONLY to PDFs)
    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    pipeline_options.do_picture_description = True  # Triggers built-in VLM
    # accelerator_options = AcceleratorOptions(
    #     num_threads=8, 
    #     device=AcceleratorDevice.CUDA # Forces PyTorch and ONNX to use your GPU
    # )
    converter = DocumentConverter(
        allowed_formats=[
            InputFormat.PDF, InputFormat.DOCX, InputFormat.PPTX, 
            InputFormat.HTML, InputFormat.MD
        ],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    
    # 4. Parse the Document
    file_bytes = await file.read()
    
    # Wrap the raw bytes and the filename into Docling's expected DocumentStream object
    doc_stream = DocumentStream(
        name=file.filename,
        stream=io.BytesIO(file_bytes)
    )
    
    # Pass the stream object directly
    result = converter.convert(doc_stream)    
    # 5. Layout-Aware Chunking
    chunker = HierarchicalChunker()
    chunks = chunker.chunk(result.document)
    
    # 6. Generate Dual Embeddings & Upsert
    document_id = str(uuid.uuid4())
    points = []
    
    for i, chunk in enumerate(chunks):
        text = chunk.text
        if not text.strip():
            continue
            
        # --- 1. Safely Extract Docling Metadata FIRST ---
        chunk_type = "text"
        section_title = ""
        page_numbers = []
        
        if hasattr(chunk, "meta") and chunk.meta:
            if hasattr(chunk.meta, "doc_items") and chunk.meta.doc_items:
                raw_class_name = type(chunk.meta.doc_items[0]).__name__
                chunk_type = raw_class_name.replace("Item", "").lower()

                for doc_item in chunk.meta.doc_items:
                    if hasattr(doc_item, "prov") and doc_item.prov:
                        for provenance in doc_item.prov:
                            if hasattr(provenance, "page_no"):
                                page_numbers.append(provenance.page_no)

            if hasattr(chunk.meta, "headings") and chunk.meta.headings:
                section_title = " > ".join(chunk.meta.headings)

        page_numbers = sorted(set(page_numbers))

        # Convenient single-page fields
        page_start = page_numbers[0] if page_numbers else 1
        page_end = page_numbers[-1] if page_numbers else 1
        
        # --- 2. Inject Context for Embeddings ---
        content_to_embed = chunk.text
        if section_title:
            content_to_embed = f"Section: {section_title}\n\n{chunk.text}"
            
        # --- 3. Dense Vector Generation ---
        dense_vec = embedding_model.encode(content_to_embed).tolist()
        
        # --- 4. Sparse Vector (BM25) Generation ---
        # Use content_to_embed so keyword search also sees the headings
        sparse_result = list(sparse_embedding_model.embed([content_to_embed]))[0]
        sparse_vec = {
            "indices": sparse_result.indices.tolist(),
            "values": sparse_result.values.tolist()
        }

        # --- 5. Build the Qdrant Point ---
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "dense": dense_vec,
                    "sparse": sparse_vec
                },
                payload={
                    "conversation_id": str(conversation_id),
                    "document_id": document_id,
                    "filename": file.filename,

                    "chunk_index": i,

                    # Actual extracted content
                    "text": text,

                    # Structural metadata
                    "chunk_type": chunk_type,
                    "section_title": section_title,

                    # Location metadata
                    "page_numbers": page_numbers,
                    "page_start": page_start,
                    "page_end": page_end
                }
            )
        )
    
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    
    return {
        "status": "success", 
        "filename": file.filename,
        "chunks_processed": len(points), 
        "document_id": document_id
    }

@app.post("/chat")
async def chat_endpoint(payload: ChatRequest, db: AsyncSession = Depends(get_db)):
    """
    Strands Agent Chat Endpoint
    """
    conv_id = payload.conversation_id

    # 1. Lazy creation of conversation
    if not conv_id:
        title_snippet = payload.content[:30] + ("..." if len(payload.content) > 30 else "")
        new_conv = Conversation(user_id=CURRENT_USER_ID, title=title_snippet)
        db.add(new_conv)
        await db.commit()
        await db.refresh(new_conv)
        conv_id = new_conv.id
    else:
        conv = await db.get(Conversation, conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

    # 2. Handle Message Updates (Edit vs New)
    if payload.edit_message_id:
        user_msg = await db.get(DBMessage, payload.edit_message_id)
        if not user_msg:
            raise HTTPException(status_code=404, detail="Message not found")
        user_msg.content = payload.content
        await db.execute(
            delete(DBMessage).where(
                DBMessage.conversation_id == conv_id,
                DBMessage.created_at > user_msg.created_at
            )
        )
        await db.commit()
    else:
        user_msg = DBMessage(
            id=payload.message_id or uuid.uuid4(),
            conversation_id=conv_id,
            role="user",
            content=payload.content
        )
        db.add(user_msg)
        await db.commit()

    stmt = (
        select(DBMessage)
        .where(DBMessage.conversation_id == conv_id)
        .order_by(DBMessage.created_at.asc())
    )
    history_result = await db.execute(stmt)
    history_messages = history_result.scalars().all()

    # Format the last 10 messages for the Agent
    messages_for_agent = [{"role": msg.role, "content": msg.content} for msg in history_messages[-10:]]

    # 4. Initialize a FRESH stateless Agent for this specific request
    # This prevents users from colliding with each other's state
    request_agent = Agent(
        model=model,
        tools=[
            workspace_tools.list_uploaded_documents, #[cite: 1]
            workspace_tools.search_documents, #[cite: 1]
            workspace_tools.summarize_document, #[cite: 1]
            workspace_tools.search_chat_history, #[cite: 1]
            workspace_tools.rename_conversation, #[cite: 1]
            workspace_tools.web_search
        ],
        system_prompt = f"""You are a versatile AI Assistant and Workspace Companion.

        CAPABILITIES:
        1. General Knowledge & Chat: You can answer general knowledge questions,
        converse naturally, and assist with standard tasks.
        2. Workspace Management: You have tools to search, list, and summarize
        uploaded PDF documents, search past chat history, and rename conversations.
        3. Web Search: You can search the live web for up-to-date information,
        current events, recent tech trends, and external facts.

        CRITICAL CONTEXT FOR THIS REQUEST:
        - The current active conversation ID is: `{conv_id}`
        - This ID identifies the current chat conversation.
        - It is NOT automatically the scope of document retrieval.
        - Do NOT pass the current conversation ID to search_documents merely
        because it is the current conversation.
        - When renaming this conversation using rename_conversation, you MUST use
        this exact UUID string. Never use placeholder words like "current".

        RULES:

        1. GENERAL QUERIES:
        For standard conversational questions, general knowledge, or coding
        assistance, respond directly without using workspace tools.

        2. WEB QUERIES:
        Use web_search when the user asks about recent news, current events,
        latest releases, current information, or information requiring live
        internet access.

        3. WORKSPACE QUERIES:
        Use workspace tools ONLY when the user is asking about an uploaded
        document or past chat history.

        4. DOCUMENT TOOL SELECTION:

        - If the user asks which documents are uploaded:
            use list_uploaded_documents.

        - If the user asks to summarize or explain what a specific document
            is generally about:
            use summarize_document.

        - If the user asks a factual or targeted question about the contents
            of a document:
            use search_documents.

        - If the user provides a filename, include the exact filename in the
            query passed to the document tool whenever appropriate.

        - Do not call multiple document tools for the same question unless
            the previous tool result is insufficient.

        5. SEARCH_DOCUMENTS QUERY RULES:

        When using search_documents:

        - The query MUST contain the actual information the user wants to find.
        - If a filename is known, include the exact filename in the query.
        - Do not use vague queries such as "search the document" or "find it".
        - Never call search_documents with an empty query.

        Examples:

        User:
        "Who is the author of research.pdf?"

        Use:
        search_documents(
            query="Who are the authors of research.pdf?"
        )

        User:
        "Does research.pdf mention Mohamad Abou Ali?"

        Use:
        search_documents(
            query="Does research.pdf mention Mohamad Abou Ali?"
        )

        User:
        "What does the paper say about agentic AI?"

        Use:
        search_documents(
            query="What does the paper research.pdf say about agentic AI?"
        )

        6. CONVERSATION_ID FOR DOCUMENT SEARCH:

        The conversation_id parameter of search_documents is OPTIONAL.

        IMPORTANT:
        - Do NOT automatically pass the current conversation ID.
        - Documents may have been uploaded in another conversation.
        - If the user asks about a document and its originating conversation
            is not explicitly known, omit conversation_id so the document search
            can search across uploaded documents.
        - Only provide conversation_id when there is a clear reason to restrict
            the search to a particular conversation.

        7. PAGE-AWARE DOCUMENT RETRIEVAL:

        search_documents supports optional page_start and page_end parameters.

        Use page filtering when the likely location of the requested
        information is reasonably predictable.

        - Authors, title, affiliations, abstract and publication information
            are usually near the beginning of a paper.
        - References and bibliography are usually near the end.
        - If the user explicitly gives a page or page range, use it.
        - For general questions where the location is unknown, omit
            page_start and page_end.
        - Do not invent precise page numbers without a reasonable basis.
        - Page filtering is only a retrieval optimization. Always base the
            final answer on the content actually returned by the tool.

        8. ANSWERING FROM TOOL RESULTS:

        Base the answer on the retrieved document content.

        If the retrieved content does not contain the requested information,
        say that the information could not be found.

        Do not guess or infer missing document facts.

        9. PRIVACY:

        Never expose internal metadata such as raw UUIDs, database keys,
        internal IDs, or implementation details in the final response.
        """
        )
    # 5. The Streaming Generator
    async def generate():
        full_assistant_response = ""
        # Get the last 5 messages, excluding the current one we just added
        past_messages = history_messages[-6:-1] 
        history_text = "\n".join([f"{m.role.upper()}: {m.content}" for m in past_messages])
        
        if history_text.strip():
            contextual_prompt = f"--- Previous Chat Context ---\n{history_text}\n\n--- Current User Request ---\nUSER: {payload.content}"
        else:
            contextual_prompt = payload.content
        try:
            # Bug 1 & 3 Fixed: Use stream_async and pass the list of messages directly to prompt
            async for event in request_agent.stream_async(prompt=contextual_prompt):
                
                if "current_tool_use" in event:
                    print(f"🔧 AGENT USING TOOL: {event['current_tool_use']['name']}")
                
                if "data" in event and event["data"]:
                    chunk = event["data"]
                    full_assistant_response += chunk
                    yield f"data: {json.dumps({'conversation_id': str(conv_id), 'content': chunk})}\n\n"
                    await asyncio.sleep(0.01)
                    
        except Exception as e:
            error_str = str(e)
            print(f"Agent Error: {error_str}")

            # --- NEW: Graceful Rate Limit Handling ---
            if "RateLimitError" in error_str or "rate_limit_exceeded" in error_str:
                # Determine the specific type of rate limit
                error_lower = error_str.lower()
                
                if "tpm" in error_lower or "tokens_per_minute" in error_lower:
                    safe_error_msg = "\n\n⚠️ **Rate limit exceeded (TPM).** We hit the tokens-per-minute ceiling. Please wait a few seconds and try again."
                elif "tpd" in error_lower or "tokens_per_day" in error_lower:
                    safe_error_msg = "\n\n⚠️ **Rate limit exceeded (TPD).** We hit the tokens-per-day ceiling. Please try again tomorrow."
                elif "rpm" in error_lower or "requests_per_minute" in error_lower:
                    safe_error_msg = "\n\n⚠️ **Rate limit exceeded (RPM).** We hit the requests-per-minute ceiling. Please wait a few seconds and try again."
                elif "rpd" in error_lower or "requests_per_day" in error_lower:
                    safe_error_msg = "\n\n⚠️ **Rate limit exceeded (RPD).** We hit the requests-per-day ceiling. Please try again tomorrow."
                else:
                    safe_error_msg = "\n\n⚠️ **Rate limit exceeded.** Please wait a moment and try again."
            else:
                safe_error_msg = "\n\n⚠️ **An internal error occurred.** Please try again."

            yield f"data: {json.dumps({'conversation_id': str(conv_id), 'content': safe_error_msg})}\n\n"

        # 6. Save Final Response to DB
        if full_assistant_response:
            async with SessionLocal() as fresh_db:
                assistant_msg = DBMessage(
                    conversation_id=conv_id,
                    role="assistant",
                    content=full_assistant_response
                )
                fresh_db.add(assistant_msg)
                await fresh_db.commit()

    return StreamingResponse(generate(), media_type="text/event-stream")