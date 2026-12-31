# Mini-LLM-Server

A minimal server for local LLMs with inference optimizations you can switch on and off from a chat UI.

The server always returns text from the **target** model (`gpt2-medium` by default). The optimizations only change how fast that text is produced, so you can compare their speed on the same output distribution.

## Optimizations

| Optimization | Status |
| --- | --- |
| Speculative decoding | Done. A small **draft** model (`gpt2`) proposes tokens and the target model checks them in one forward pass, using the rejection-sampling rule from the paper, so the output follows the target model's distribution exactly. Works for sampling and for greedy decoding (temperature 0). |
| KV cache | Done. Reuses attention keys and values from earlier tokens. Applies to both standard and speculative decoding; with speculative decoding, the cache entries for rejected draft tokens are dropped. |
| Batching (static and dynamic) | Not started |
| Prompt caching (prefix caching) | Not started |
| Tensor parallelism | Not started |

## Running it

```bash
docker compose up --build
```

- Chat UI: http://localhost:5173
- API: http://localhost:8000 (interactive docs at http://localhost:8000/docs)

The models download from Hugging Face on first start.

### Without Docker

Running the two parts directly skips the Docker build, which helps on a slower machine. You need Python 3.9, 3.10 or 3.11 (the pinned torch 2.1 has no packages for newer versions) and Node.js 18 or later.

In one terminal, start the API:

```bash
cd backend
python3.11 -m venv .venv   # or python3.10 / python3.9
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

In a second terminal, start the chat page:

```bash
cd frontend
npm ci
npm run dev
```

Then open http://localhost:5173. The chat page talks to the API at http://localhost:8000.

### API

`POST /api/generate`

```json
{
  "prompt": "The capital of France is",
  "max_tokens": 100,
  "temperature": 0.7,
  "use_speculative": true,
  "use_kv_cache": true
}
```

`temperature` 0 means greedy decoding. The response holds the completion (without the prompt), the number of tokens generated, the time taken, and how many draft tokens were proposed, accepted and rejected.

`GET /api/models` lists the target and draft models the server has loaded.

### Configuration

Set these environment variables on the backend:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TARGET_MODEL` | `gpt2-medium` | Model that generates the output |
| `DRAFT_MODEL` | `gpt2` | Model that proposes draft tokens. It must use the same tokenizer as the target. |
| `NUM_DRAFT_TOKENS` | `5` | Draft tokens proposed per verification step |

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

The tests use tiny randomly initialised GPT-2 models, so they don't download anything.

## Project structure

```
.
├── backend/                  # Python FastAPI server
│   ├── app/
│   │   ├── api/              # HTTP endpoints
│   │   ├── core/             # Model loading and the generation engine
│   │   ├── optimizations/    # Speculative decoding and KV cache helpers
│   │   ├── config.py         # Settings from environment variables
│   │   └── main.py           # App setup
│   ├── tests/
│   └── Dockerfile
├── frontend/                 # React + TypeScript chat UI (Vite, Chakra UI)
│   └── src/
│       ├── api/              # API client
│       └── components/       # Chat page
└── docker-compose.yml
```

## Papers read for the optimizations

- ZeRO: https://arxiv.org/pdf/1910.02054
- Speculative Decoding: https://arxiv.org/pdf/2211.17192
- Self-Speculative Decoding: https://arxiv.org/pdf/2309.08168
- Survey blog: https://www.aussieai.com/research/inference-optimization
- Survey paper: https://arxiv.org/pdf/2404.14294 (pretty exhaustive)
