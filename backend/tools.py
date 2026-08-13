from typing import Optional, List, Dict, Any
from strands import tool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from duckduckgo_search import DDGS
from models import Conversation, Message as DBMessage
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range, Prefetch, FusionQuery, Fusion, SparseVector

from rank_bm25 import BM25Okapi
import numpy as np


class WorkspaceTools:
    def __init__(self, qdrant: QdrantClient, embedding_model: SentenceTransformer, sparse_embedding_model, session_factory):
        self.qdrant = qdrant
        self.embedding_model = embedding_model
        self.sparse_embedding_model = sparse_embedding_model  
        self.session_factory = session_factory
        self.collection_name = "chat_documents"

    # ------------------------------------------------------------------
    # 1. List Uploaded Documents
    # ------------------------------------------------------------------
    @tool
    async def list_uploaded_documents(self, required_dummy: str) -> str:
        """
        Lists all documents currently indexed in the workspace with their filenames and chat IDs.
        Use this when the user asks what documents they have uploaded or available.
        ALWAYS pass the word "ignored" to the required_dummy parameter.
        IMPORTANT: Never show the internal Chat IDs to the user in your final response. 
        Only refer to documents by their filename
        """
        print(f"\n>>> [TOOL START] list_uploaded_documents | Args: dummy='{required_dummy}'")
        
        scroll_result, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            limit=500,
            with_payload=["filename", "conversation_id", "document_id"],
            with_vectors=False
        )

        if not scroll_result:
            print(">>> [TOOL RETURNING] No documents found.")
            return "No documents found in the workspace."

        unique_docs: Dict[str, str] = {}
        for point in scroll_result:
            payload = point.payload or {}
            filename = payload.get("filename")
            conv_id = payload.get("conversation_id")
            if filename and filename not in unique_docs:
                unique_docs[filename] = conv_id

        formatted = [f"- {filename} (Chat ID: {conv_id})" for filename, conv_id in unique_docs.items()]
        final_result = "Uploaded Documents:\n" + "\n".join(formatted)
        
        print(f">>> [TOOL RETURNING] Success. Found {len(unique_docs)} unique docs.")
        return final_result

    # ------------------------------------------------------------------
    # 2. Search Documents
    # ------------------------------------------------------------------
    @tool
    async def search_documents(
            self,
            query: str,
            conversation_id: Optional[str] = None,
            page_start: Optional[int] = None,
            page_end: Optional[int] = None,
        ) -> str:
        """
        Search the text content of uploaded documents.
        Supported document types include:
        PDF, DOCX, PPTX, HTML, and Markdown

        Use this tool when the user asks a factual question about
        the contents of an uploaded document, including questions
        about authors, names, dates, claims, definitions, sections,
        or specific information.
        IMPORTANT:
        - query is REQUIRED and must contain the actual information
        being searched for.
        - If a filename is mentioned, include the exact filename
        in the query.
        - Example:
            query="Who is the author of 2510.25445v1.pdf?"
        - conversation_id is OPTIONAL.
        - Omit conversation_id when the requested document may have
        been uploaded in another conversation.
        - Do not pass the current conversation_id automatically.
        - page_start and page_end are optional and should only be
        provided when a page range is useful or explicitly requested.
        - Never call this tool with an empty query.
        """

        print(f"\n>>> [TOOL START] search_documents | Args: query='{query}', conversation_id='{conversation_id}'")
        
        if not query:
            return "Error: No search query provided."
            
        # 1. Generate Both Query Vectors
        # Dense
        dense_vec = self.embedding_model.encode(query).tolist()
        
        # Sparse (BM25)
        sparse_result = list(self.sparse_embedding_model.embed([query]))[0]
        sparse_vec = SparseVector(
            indices=sparse_result.indices.tolist(),
            values=sparse_result.values.tolist()
        )

        # 2. Build the Conversation Filter
        must_conditions = []

        # Restrict to current conversation if provided
        if conversation_id:
            must_conditions.append(
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=conversation_id)
                )
            )

        # Optional page filtering
        if page_start is not None or page_end is not None:

            # Default missing boundaries
            start = page_start if page_start is not None else page_end
            end = page_end if page_end is not None else page_start

            must_conditions.extend([
                FieldCondition(
                    key="page_end",
                    range=Range(gte=start)
                ),
                FieldCondition(
                    key="page_start",
                    range=Range(lte=end)
                ),
            ])

        query_filter = (
            Filter(must=must_conditions)
            if must_conditions
            else None
        )

        # 3. Native Hybrid Search using Qdrant's Prefetch & RRF Fusion
        search_response = self.qdrant.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=15, # Fetch top 10 semantic matches
                    filter=query_filter,
                ),
                Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=15, # Fetch top 10 exact keyword matches
                    filter=query_filter,
                )
            ],
            query=FusionQuery(fusion=Fusion.RRF), # Tell Qdrant to fuse them!
            limit=10 # Return the top k combined results
        )

        points = getattr(search_response, 'points', search_response)
        if not points:
            print(">>> [TOOL RETURNING] No relevant information found.")
            return "No relevant information found in the documents."

        # 4. Build Snippets
        snippets = []
        for pt in points:
            # Note: RRF fusion scores are not cosine similarities, they are rank-based. 
            # We don't need a strict 0.15 threshold here since RRF inherently pushes bad results down.
            snippets.append(
                f"[Doc: {pt.payload.get('filename')} | "
                f"Page: {pt.payload.get('page_numbers')} | "
                f"Type: {pt.payload.get('chunk_type')}]\n"
                f"Section: {pt.payload.get('section_title')}\n"
                f"{pt.payload.get('text')}"
            )

        print(f">>> [TOOL RETURNING] Success. Returning {len(snippets)} snippets.")
        print(f">>> [TOOL RETURNING] Snippet Preview: {snippets[:2]}...") if snippets else None
        return "\n\n---\n\n".join(snippets)
    
    # ------------------------------------------------------------------
    # 3. Summarize Document
    # ------------------------------------------------------------------
    @tool
    async def summarize_document(self, filename: str) -> str:
        """
        Retrieves representative content from a specific uploaded document
        so the agent can answer overview or summary questions about it.

        Supported document types include:
        PDF, DOCX, PPTX, HTML, and Markdown.

        Use this when the user asks what a specific uploaded document
        is about or asks for a summary/overview.

        Do NOT use this for specific factual questions such as
        author names, dates, affiliations, or specific claims.
        Use search_documents for those questions.

        """

        print(
            f"\n>>> [TOOL START] summarize_document | "
            f"Args: filename='{filename}'"
        )

        if not filename:
            return "Error: No filename provided for summarization."

        # Retrieve representative chunks from the document.
        # The chunks are already indexed by Docling and can belong
        # to any supported document type.
        scroll_result, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename)
                    )
                ]
            ),
            limit=8,
            with_payload=[
                "text",
                "chunk_index",
                "section_title",
                "chunk_type",
                "page_numbers",
                "page_start",
                "page_end"
            ],
            with_vectors=False
        )

        if not scroll_result:
            print(
                f">>> [TOOL RETURNING] "
                f"Could not find content for: {filename}"
            )
            return f"Could not find any indexed content for file: {filename}"

        # Put chunks back into document order.
        sorted_chunks = sorted(
            scroll_result,
            key=lambda x: x.payload.get("chunk_index", 0)
        )

        # Build a compact representation.
        sections = []

        for pt in sorted_chunks:
            payload = pt.payload

            text = payload.get("text", "").strip()
            if not text:
                continue

            section_title = payload.get("section_title")
            chunk_type = payload.get("chunk_type")

            header = ""
            page_numbers = payload.get("page_numbers", [])

            if page_numbers:
                header += f"Pages: {page_numbers}\n"

            if section_title:
                header += f"Section: {section_title}\n"

            if chunk_type:
                header += f"Type: {chunk_type}\n"

            sections.append(
                f"{header}{text}"
            )

        # Keep the tool result reasonably small.
        content = "\n\n---\n\n".join(sections)
        content = content[:5000]

        print(
            f">>> [TOOL RETURNING] "
            f"Returning representative content of length {len(content)}"
        )

        return (
            f"Representative content from '{filename}'. "
            f"Use this content to answer the user's question "
            f"about the document:\n\n{content}"
        )
    # ------------------------------------------------------------------
    # 4. Search Chat History
    # ------------------------------------------------------------------
    @tool
    async def search_chat_history(self, query: str) -> str:
        """
        Searches through past conversation messages for previous discussions, decisions, or user notes.
        Use this when the user asks what was discussed earlier or asks about previous chats.
        """
        print(f"\n>>> [TOOL START] search_chat_history | Args: query='{query}'")
        
        async with self.session_factory() as db:
            stmt = (
                select(DBMessage)
                .join(Conversation)
                .where(DBMessage.content.ilike(f"%{query}%"))
                .order_by(DBMessage.created_at.desc())
                .limit(5)
            )
            result = await db.execute(stmt)
            messages = result.scalars().all()

            if not messages:
                print(">>> [TOOL RETURNING] No chat history found.")
                return f"No chat history found matching query: '{query}'"

            history_str = []
            for msg in messages:
                history_str.append(f"[{msg.role.upper()}]: {msg.content[:200]}")

            print(f">>> [TOOL RETURNING] Success. Returning {len(messages)} historical messages.")
            return "Relevant Chat History:\n" + "\n---\n".join(history_str)

    # ------------------------------------------------------------------
    # 5. Rename Conversation
    # ------------------------------------------------------------------
    @tool
    async def rename_conversation(self, conversation_id: str, new_title: str) -> str:
        """
        Renames a conversation sidebar title based on conversation context or userf request.
        """
        print(f"\n>>> [TOOL START] rename_conversation | Args: id='{conversation_id}', new_title='{new_title}'")
        import uuid as uuid_pkg
        async with self.session_factory() as db:
            try:
                conv_uuid = uuid_pkg.UUID(conversation_id)
                conv = await db.get(Conversation, conv_uuid)
                if not conv:
                    print(">>> [TOOL RETURNING] Conversation not found.")
                    return f"Conversation with ID {conversation_id} not found."

                conv.title = new_title
                await db.commit()
                print(f">>> [TOOL RETURNING] Success. Renamed to {new_title}")
                return f"Successfully renamed conversation {conversation_id} to '{new_title}'."
            except Exception as e:
                print(f">>> [TOOL RETURNING] Failed to rename: {e}")
                return f"Failed to rename conversation: {str(e)}"

    # ------------------------------------------------------------------
    # 6. Web Search Tool
    # ------------------------------------------------------------------
    @tool
    async def web_search(self, query: str) -> str:
        """
        Searches the web for up-to-date information, current events, recent tech news, or real-time facts.
        Use this tool when the user asks about recent events, live data, or general web queries that require current information.
        """
        print(f"\n>>> [TOOL START] web_search | Args: query='{query}")
        
        if not query:
            return "Error: No search query provided."
            
        try:
            results = list(DDGS().text(query, max_results=5))
            if not results:
                print(">>> [TOOL RETURNING] No web search results found.")
                return f"No web search results found for query: '{query}'"

            formatted_results = []
            for res in results:
                title = res.get("title", "No Title")
                snippet = res.get("body", "No Snippet")
                url = res.get("href", "")
                formatted_results.append(f"**[{title}]({url})**\n{snippet}")

            final_output = f"Web Search Results for '{query}':\n\n" + "\n\n---\n\n".join(formatted_results)
            print(f">>> [TOOL RETURNING] Success. Retreived {len(results)} web results.")
            return final_output
        except Exception as e:
            print(f">>> [TOOL RETURNING] Web search failed: {e}")
            return f"Failed to execute web search: {str(e)}"