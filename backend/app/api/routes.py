from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.core.llm import LLMEngine

router = APIRouter()


def get_engine(request: Request) -> LLMEngine:
    return request.app.state.engine


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=100, ge=1, le=512)
    # 0 means greedy decoding.
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_speculative: bool = True
    use_kv_cache: bool = True
    # Can't be combined with use_speculative.
    use_prompt_lookup: bool = False


class OptimizationStats(BaseModel):
    # Guessed tokens, from the draft model or from prompt lookup.
    speculative_tokens_drafted: int
    speculative_tokens_accepted: int
    speculative_tokens_rejected: int
    kv_cache: bool


class GenerateResponse(BaseModel):
    text: str
    tokens_generated: int
    generation_time_ms: int
    optimization_stats: OptimizationStats


# A plain `def` so FastAPI runs generation in its thread pool instead of
# blocking the event loop.
@router.post("/generate", response_model=GenerateResponse)
def generate_text(request: GenerateRequest, engine: LLMEngine = Depends(get_engine)):
    try:
        result = engine.generate(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            use_speculative=request.use_speculative,
            use_kv_cache=request.use_kv_cache,
            use_prompt_lookup=request.use_prompt_lookup,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return GenerateResponse(
        text=result.text,
        tokens_generated=result.tokens_generated,
        generation_time_ms=result.generation_time_ms,
        optimization_stats=OptimizationStats(
            speculative_tokens_drafted=result.speculative_tokens_drafted,
            speculative_tokens_accepted=result.speculative_tokens_accepted,
            speculative_tokens_rejected=result.speculative_tokens_drafted
            - result.speculative_tokens_accepted,
            kv_cache=result.kv_cache,
        ),
    )


@router.get("/models")
def list_models(engine: LLMEngine = Depends(get_engine)):
    """The models this server has loaded."""
    return {
        "models": [
            {
                "id": engine.target_name,
                "role": "target",
                "description": "Generates the output",
                "context_length": engine.context_length,
            },
            {
                "id": engine.draft_name,
                "role": "draft",
                "description": "Proposes tokens for speculative decoding",
                "context_length": engine.draft_model.config.max_position_embeddings,
            },
        ]
    }
