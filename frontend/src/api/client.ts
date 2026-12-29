import axios from 'axios';

const API_BASE_URL = `${import.meta.env.VITE_API_URL ?? 'http://localhost:8000'}/api`;

export interface GenerateRequest {
  prompt: string;
  max_tokens?: number;
  /** 0 means greedy decoding. */
  temperature?: number;
  use_speculative?: boolean;
  use_kv_cache?: boolean;
  /** Can't be combined with use_speculative. */
  use_prompt_lookup?: boolean;
}

export interface OptimizationStats {
  /** Guessed tokens, from the draft model or from prompt lookup. */
  speculative_tokens_drafted: number;
  speculative_tokens_accepted: number;
  speculative_tokens_rejected: number;
  kv_cache: boolean;
}

export interface GenerateResponse {
  /** The completion only, without the prompt. */
  text: string;
  tokens_generated: number;
  generation_time_ms: number;
  optimization_stats: OptimizationStats;
}

const client = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const generateText = async (request: GenerateRequest): Promise<GenerateResponse> => {
  const response = await client.post<GenerateResponse>('/generate', request);
  return response.data;
};
