# How Mini-LLM-Server works

Three diagrams, from the whole request down to the two optimizations.

## A request, end to end

![How a request flows through Mini-LLM-Server](images/architecture.png)

The chat page sends your prompt and the two switches to `POST /api/generate`. The `LLMEngine` turns the prompt into tokens, checks it fits in the model's context, and runs one request at a time, so two requests never share the models at once. The `use_speculative` switch picks the decoding path, and the `use_kv_cache` switch applies to both.

Both paths sample from the target model (`gpt2-medium` by default) at the same temperature. The switches change how fast the answer arrives, not what the model can say, which is what makes the timings in the chat comparable.

## Speculative decoding

![Speculative decoding, one step](images/speculative_decoding.png)

A big model is slow mostly because it runs once per token. Speculative decoding lets a small draft model (`gpt2`) guess a few tokens ahead, then has the big model check all of them in a single forward pass. Every guess the big model agrees with is a token you got without a separate big-model pass.

The acceptance rule comes from [Leviathan et al., 2023](https://arxiv.org/abs/2211.17192). It is built so that the final text follows the big model's distribution exactly, no matter how good or bad the draft model is. A poor draft model only makes it slower, never wrong. The code is in [`backend/app/optimizations/speculative.py`](../backend/app/optimizations/speculative.py).

## KV cache

![KV cache: reuse work from earlier tokens](images/kv_cache.png)

To pick the next token, every layer of the model needs the keys and values of all earlier tokens. Without a cache they are recomputed at every step. With the cache on, they are kept from earlier steps, so each step only processes the new tokens.

Speculative decoding adds one wrinkle: the target model computes keys and values for every guess, including the ones it then rejects. Those entries are cropped away before the next step. See [`backend/app/optimizations/kv_cache.py`](../backend/app/optimizations/kv_cache.py).

## Editing the diagrams

The images are drawn by [`diagrams/draw.py`](diagrams/draw.py), which only needs Pillow:

```bash
pip install pillow
python docs/diagrams/draw.py
```
