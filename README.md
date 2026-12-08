# Deligo Chatbot Server

The single backend for Deligo's chat assistant. It runs the AI (Anthropic's Claude API with tool use), searches products and the user's own orders, answers policy questions with hybrid RAG, searches the web, gives sellers demand forecasts over MCP, keeps conversation history, and enforces who may see what. The Deligo Next.js app only shows the chat window and issues identity tokens.

```
Browser (Deligo chat window)
  │ 1. GET /api/chat/token            Next.js reads the NextAuth session and returns a
  │                                   10-minute HS256 token {sub, role, seller_id?}
  │ 2. POST /v1/chat  (Bearer token)  straight to this server, reply streamed as SSE
  ▼
Chatbot server (FastAPI, port 8005)
  auth.py        verify token → UserContext (never trusts ids from the request body)
  agent.py       Claude tool-use loop: stream text, run requested tools in parallel, repeat
  tools/         search_products, get_product, list_my_orders, get_order_status, search_policies
                 + Anthropic web search (server tool) + demand__* tools over MCP (sellers/admins)
  rag/           chunking → contextual retrieval → embeddings + BM25 → RRF fusion → rerank
  store.py       conversations in MongoDB (chat_conversations), owned by the token's user
  api/admin.py   policies, reindex, conversations, usage stats (admins)
  api/seller.py  listing generator and Q&A for the seller dashboard
  │                     │                          │
  ▼                     ▼                          ▼
MongoDB (Deligo's)   search server :8002       demand service :8004/mcp
```

## Setup

```bash
cd Chatbot-server
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in the values below
python -m scripts.ingest  # build the policy index (once, and after editing policies)
python main.py            # http://localhost:8005
```

From the Deligo folder, `npm run dev:chatbot` does all of this (and builds the index if it is missing).

| Variable | What it is |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key |
| `CHAT_JWT_SECRET` | Same value as `CHAT_JWT_SECRET` in Deligo's `.env` (`openssl rand -base64 48`) |
| `MONGODB_URI`, `MONGODB_DB_NAME` | Deligo's database |
| `GEMINI_API_KEY` | Embeddings. Without it an offline hashing embedder is used (weaker search) |
| `DEMAND_JWT_SECRET` | Same as Deligo and the demand service. Empty disables forecasts in chat |
| `CORS_ORIGINS` | The Deligo site origin(s) |

In Deligo's `.env`: `NEXT_PUBLIC_CHATBOT_URL=http://localhost:8005` and the same `CHAT_JWT_SECRET`.

## How a message is handled

1. The chat window gets a token from Deligo's `/api/chat/token` (cached until it is about to expire).
2. `POST /v1/chat {message, conversation_id?}` with `Authorization: Bearer <token>`.
3. The server verifies the token (signature, issuer `deligo`, audience `deligo-chatbot`, expiry), applies the rate limit, and loads the conversation only if the token's user owns it.
4. It picks the tools for the user's role: guests get products and policies; signed-in users also get their own orders and web search; sellers and admins also get the demand-forecast tools from the demand service (the server mints the demand token from the verified claims).
5. Claude streams its answer. When it asks for tools, all of them run at the same time and the results go back in one message. This repeats up to 6 rounds.
6. The turn is saved to MongoDB, and usage and tool counts are recorded for the admin stats.

Every order query is filtered by `userId = token.sub` inside the tool. The model cannot pass a user id, so it cannot read anyone else's orders, and guests have no order tools at all.

### Example

A signed-in customer asks: *"Where is my last order, and how long do refunds take for COD?"*

```
→ meta     {"conversation_id": "9f3c…"}
→ status   {"text": "Checking your orders"}          list_my_orders(limit=1)       ┐ run in
→ status   {"text": "Checking Deligo's policies"}    search_policies("COD refund") ┘ parallel
→ text     "Your order of **Wireless Earphones X1** (₹1,800) was shipped on 6 Dec…"
→ text     "For Cash on Delivery orders, refunds are paid by bank transfer within 5-7 business days…"
→ sources  [{"kind":"order",…}, {"kind":"policy","title":"Return & Refund Policy"}]
→ done     {"conversation_id": "9f3c…", "turns_left": 29}
```

## Policy search (RAG)

Policies are the Markdown files in `data/policies/`. `python -m scripts.ingest`:

1. **Chunking**: split by headings (keeping the heading path, e.g. *Return & Refund Policy > Refunds*), then paragraphs up to ~400 tokens with ~60 tokens of overlap.
2. **Contextual retrieval**: for each chunk, a small model (`HELPER_MODEL`, Claude Haiku) reads the whole document and writes one or two sentences placing the chunk in context. This runs through the **Message Batches API** (half price; use `--no-batch` for regular requests). The context is prepended to the chunk before indexing.
3. **Embeddings**: Gemini embeddings of the contextualized chunks, saved to `index/`.
4. **BM25** keyword index over the same text, built when the server starts.

At question time `search_policies` runs vector search and BM25 (top 20 each), merges them with reciprocal rank fusion, asks the helper model to rerank the best candidates, and returns the top 4 passages with their sources. Re-running the ingest only re-processes chunks whose text changed.

Measure it with `python -m scripts.eval_retrieval` (add `--rerank` to include reranking): it scores recall@4 and MRR on `data/eval/questions.jsonl` for vector, BM25 and hybrid search, with and without the chunk contexts.

## API

| Method | Path | Who |
|---|---|---|
| POST | `/v1/chat` | any token (SSE stream) |
| GET | `/v1/conversations` | own conversations |
| GET / DELETE | `/v1/conversations/{id}` | owner only |
| POST | `/v1/conversations/{id}/feedback` | owner only (`up`/`down`) |
| POST | `/v1/seller/assistant` | sellers, admins (`generate-listing`, `general-query`) |
| GET | `/v1/admin/policies`, `/v1/admin/policies/{id}` | admins |
| PUT / DELETE | `/v1/admin/policies/{id}` | admins |
| POST / GET | `/v1/admin/reindex` | admins (rebuild the policy index in the background) |
| GET | `/v1/admin/conversations`, `/v1/admin/conversations/{id}` | admins |
| GET | `/v1/admin/stats?days=7` | admins (conversations, tokens, tool calls, feedback) |
| GET | `/health`, `/ready` | anyone |

For local testing, `python -m chatbot.devtoken --role customer --sub <user id>` prints a token.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover token checks, order scoping (one user cannot read another's orders), role tool sets, the tool loop with parallel tool calls (using a scripted fake model), conversation ownership, admin and seller access, chunking, fusion, indexing, and the MCP client against an in-process MCP server.
