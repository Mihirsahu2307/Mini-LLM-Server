# Mini-LLM-Server

A minimal server for local LLMs with inference optimizations you can switch on and off from a chat UI.

The server always returns text from the **target** model (`gpt2-medium` by default). The optimizations only change how fast that text is produced, so you can compare their speed on the same output distribution.

## Optimizations

| Optimization | Status |
| --- | --- |
| Speculative decoding | Done. A small **draft** model (`gpt2`) proposes tokens and the target model checks them in one forward pass, using the rejection-sampling rule from the paper, so the output follows the target model's distribution exactly. Works for sampling and for greedy decoding (temperature 0). |
| KV cache | Done. Reuses attention keys and values from earlier tokens. Applies to both standard and speculative decoding; with speculative decoding, the cache entries for rejected draft tokens are dropped. |
| Prompt lookup decoding | Done. Speculative decoding without a draft model: the last few tokens are looked up earlier in the text, and what followed them becomes the guesses ([Yang et al., 2023](https://arxiv.org/abs/2304.04487)). Same output distribution as the target model, and fastest when the answer repeats the prompt, as in summaries, quotes and code edits. Can't be combined with speculative decoding. |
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

### API

`POST /api/generate`

```json
{
  "prompt": "The capital of France is",
  "max_tokens": 100,
  "temperature": 0.7,
  "use_speculative": true,
  "use_kv_cache": true,
  "use_prompt_lookup": false
}
```

`temperature` 0 means greedy decoding. The response holds the completion (without the prompt), the number of tokens generated, the time taken, and how many guessed tokens (from the draft model or prompt lookup) were proposed, accepted and rejected. To use prompt lookup, set `use_prompt_lookup` to true and `use_speculative` to false.

`GET /api/models` lists the target and draft models the server has loaded.

### Configuration

Set these environment variables on the backend:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TARGET_MODEL` | `gpt2-medium` | Model that generates the output |
| `DRAFT_MODEL` | `gpt2` | Model that proposes draft tokens. It must use the same tokenizer as the target. |
| `NUM_DRAFT_TOKENS` | `5` | Draft tokens proposed per verification step |
| `PROMPT_LOOKUP_MAX_NGRAM` | `3` | Longest run of tokens that prompt lookup searches for (it needs at least 2 to match) |
| `PROMPT_LOOKUP_NUM_TOKENS` | `5` | Tokens prompt lookup proposes per verification step |

### Benchmark

Compare tokens per second for standard, speculative and prompt lookup decoding on a few prompts:

```bash
cd backend
python -m scripts.benchmark_decoding
```

Add `--random-weights` to time the same model sizes without downloading anything. Random weights write nonsense, so only the real models show how many guesses get accepted.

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
│   │   ├── optimizations/    # Speculative decoding, prompt lookup and KV cache helpers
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
