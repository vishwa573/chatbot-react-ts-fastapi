# AI Workspace Chatbot

This project is a full-stack chatbot application with a React + TypeScript frontend and an async FastAPI backend. It supports multi-turn chat, document-aware retrieval, conversation management, and live web/tool-assisted reasoning using an LLM via Groq and Strands.

The app is designed as a local workspace assistant that can answer questions about uploaded documents, recall past chat context, and search the web when needed.

---

## What this chatbot can do

### Chat experience
- Multi-turn conversation flow in the sidebar and main chat area
- New chat creation and active conversation switching
- Rename existing conversations from the UI
- Delete conversations and their associated messages
- Edit a previously sent user message and regenerate the conversation branch
- Streaming AI responses as tokens arrive from the backend
- Markdown rendering for assistant messages in the frontend

### Document RAG features
- Upload supported files:
  - PDF
  - DOCX
  - PPTX
  - HTML
  - Markdown
- Ingest files through the FastAPI upload endpoint
- Parse documents with Docling and chunk them using hierarchical chunking
- Index files into Qdrant with:
  - dense embeddings via SentenceTransformers
  - sparse BM25-style embeddings via FastEmbed
- Hybrid search across uploaded documents with Qdrant fusion search
- Filter document retrieval by conversation and page range when useful
- Summarize a document from indexed chunks
- Ask factual questions about uploaded files and retrieve relevant excerpts

### Agent/tooling features
- The backend uses Strands with LiteLLM and a Groq model for conversational agent behavior
- Built-in tools include:
  - list uploaded documents
  - search document content
  - summarize a document
  - search chat history
  - rename a conversation
  - web search via DuckDuckGo
- The system prompt instructs the agent when to use each tool and when to answer directly without workspace retrieval

### Persistence and backend behavior
- Conversation and message persistence using SQLAlchemy + PostgreSQL
- Lazy conversation creation when the first user message is sent without an explicit conversation id
- SSE streaming from `/chat` for incremental output
- CORS configured for the frontend dev server on localhost:5173
- Local Qdrant storage under `backend/qdrant_db`

---

## Project structure

```text
chatbot/
├── README.md
├── backend/
│   ├── database.py
│   ├── init_db.py
│   ├── main.py
│   ├── models.py
│   ├── requirements.txt
│   ├── tools.py
│   └── qdrant_db/
│       └── ...
├── frontend/
│   ├── package.json
│   ├── src/
│   ├── index.html
│   ├── vite.config.ts
│   └── ...
└── .gitignore
```

---

## Tech stack

### Frontend
- React 19
- TypeScript
- Vite
- react-markdown

### Backend
- FastAPI
- SQLAlchemy async ORM
- PostgreSQL
- Qdrant
- Docling
- SentenceTransformers
- FastEmbed / BM25 sparse embeddings
- Strands + LiteLLM + Groq

---

## Prerequisites

- Python 3.10+ (3.11 recommended)
- Node.js 18+ or newer
- npm
- PostgreSQL running and accessible
- Groq API key

---

## Environment setup

Create a `.env` file in the `backend` directory:

```env
DATABASE_URL=postgresql+asyncpg://DB_USER:DB_PASS@DB_HOST:DB_PORT/DB_NAME
GROQ_API_KEY=your_groq_api_key_here
```

Optional frontend env file for the dev client:

```env
# frontend/.env
VITE_API_URL=http://localhost:8000
```

Notes:
- `DATABASE_URL` must be a SQLAlchemy async PostgreSQL connection string.
- The backend reads environment variables with `python-dotenv`.
- If your frontend uses a different variable name than `VITE_API_URL`, adjust it accordingly.

---

## Backend setup

From the project root:

```bash
cd backend
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Create database tables:

```bash
python init_db.py
```

Start the API:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API docs are available at:
- `http://localhost:8000/docs`
- `http://localhost:8000/redoc`

---

## Frontend setup

From the project root:

```bash
cd frontend
npm install
npm run dev
```

This starts the Vite app on:
- `http://localhost:5173`

---

## Main backend endpoints

- `GET /health` — health check
- `GET /conversations` — list conversations for the current user
- `GET /conversations/{conversation_id}/messages` — fetch a chat thread
- `PUT /conversations/{conversation_id}` — rename a conversation
- `DELETE /conversations/{conversation_id}` — delete a conversation
- `POST /upload` — upload a document and index it for RAG
- `POST /chat` — send a message and stream the assistant response

---

## Document upload and retrieval flow

1. Upload a supported document from the frontend.
2. The backend validates the extension and creates or reuses the conversation.
3. Docling converts the file and extracts content structure.
4. The document is chunked and embedded with both dense and sparse vectors.
5. Chunks are stored in Qdrant with metadata such as filename, section title, chunk type, and page numbers.
6. The agent can answer questions using hybrid document search and summarization tools.

---

## Notes on current implementation

- The app currently uses a hardcoded user id (`user_123`) in the backend for development simplicity.
- The Qdrant client is configured to use the local `backend/qdrant_db` directory.
- The agent is configured to use a Groq-compatible model via LiteLLM.
- Conversation history is stored in PostgreSQL and is limited to the recent context used during each request.

---

## Common troubleshooting

### Backend cannot connect to PostgreSQL
- Check that PostgreSQL is running.
- Verify the `DATABASE_URL` is correct.
- Confirm your database user has permission to create tables.

### Missing Groq API key
- Ensure `GROQ_API_KEY` is present in `backend/.env`.
- Restart the backend after updating environment variables.

### Upload fails or document is not searchable
- Confirm the file type is one of the supported formats.
- Ensure the `backend/qdrant_db` directory is writable.
- Check the backend logs for Docling or Qdrant errors.

### Frontend cannot reach backend
- Verify the frontend is using the correct API URL.
- Confirm the backend is listening on port 8000.
- Make sure CORS allows `http://localhost:5173`.

---

## Development notes

- Run the frontend with `npm run dev` for local UI development.
- Use `npm run build` to produce a production frontend build.
- Use `npm run lint` to check TypeScript/ESLint issues.
- The backend is intended to be run in a local Python environment with the dependencies from `backend/requirements.txt`.

---

## Contributing

This project is a working local AI workspace assistant. Contributions are welcome for:
- UX improvements
- better document parsing and chunking quality
- extra tool integrations
- auth and user-scoping improvements
- stronger evaluation and regression tests

