export interface ModelEntry {
  id: string;
  path: string;
  revision: string | null;
  family: "gpt2" | "swiglu" | "moe" | "other";
  model_type: string | null;
  dims: { n_layers: number; d_model: number; n_heads: number | null; d_mlp: number | null; vocab: number | null };
  weights: "complete" | "partial" | "none";
  size_bytes: number;
  loadable: boolean;
  reason: string | null;
}

export interface Component {
  group: "attention" | "mlp" | "router" | "norm" | "other";
  name: string;
  shape: number[];
  params: number;
  dtype: string;
  count: number;
}

export interface GlobalTensor {
  group: "embedding" | "head" | "norm" | "other";
  name: string;
  shape: number[];
  params: number;
  dtype: string;
}

export interface ModelDims {
  n_layers: number;
  d_model: number;
  n_heads: number | null;
  n_kv_heads: number | null;
  head_dim: number | null;
  d_mlp: number | null;
  vocab: number | null;
  context: number | null;
  activation: string | null;
  tied_embeddings: boolean;
  positions: string | null;
  experts?: number;
  experts_per_token?: number;
  d_expert?: number;
  layer_types?: string[];
}

export interface ModelDescription {
  id: string;
  path: string;
  model_type: string | null;
  architectures: string[];
  family: ModelEntry["family"];
  dims: ModelDims;
  params: Record<"total" | "embedding" | "attention" | "mlp" | "router" | "norm" | "head" | "other", number>;
  weights: ModelEntry["weights"];
  source: "safetensors" | "config";
  stack: {
    prefix: string;
    count: number;
    signatures: Component[][];
    layers: number[];
    layer_params: number[];
  } | null;
  globals: GlobalTensor[];
  aux: Array<{ prefix: string; count: number; params: number }>;
  dtype: string | null;
}

export interface WeightPreview {
  name: string;
  shape: number[];
  dtype: string;
  params: number;
  grid_shape: [number, number];
  grid: number[][];
  row_norms: number[];
  col_norms: number[];
  stats: { mean: number; std: number; min: number; max: number; frobenius: number };
}

export interface LiveModelInfo {
  model_id: string;
  family: string;
  device: string;
  dtype: string;
  n_layers: number;
  d_model: number;
  d_mlp: number;
  n_heads: number;
  vocab: number;
  context: number;
  max_tokens: number;
  chat_template: boolean;
  neuron_quantity: string;
}

export interface LiveStatus {
  state: "idle" | "loading" | "ready" | "error";
  error: string | null;
  target: { id: string; path: string; size_bytes: number; device: string; dtype: string } | null;
  elapsed_seconds: number | null;
  load_seconds: number | null;
  model: LiveModelInfo | null;
  memory: { process_bytes: number; system_total_bytes: number; system_available_bytes: number; device_bytes?: number };
}

export interface TokenInfo {
  id: number;
  text: string;
  special: boolean;
}

export interface Summary {
  trace_id: string;
  start: number;
  stop: number;
  length: number;
  n_prompt: number;
  tokens: TokenInfo[];
  resid_norm: number[][];
  attn_norm: number[][];
  mlp_norm: number[][];
  lens_ids: number[][][];
  lens_probs: number[][][];
  lens_entropy: number[][];
  vocabulary: Record<string, string>;
}

export interface EditSpec {
  layer: number;
  unit: number;
  mode: "replace" | "scale" | "add";
  value: number;
}

export interface TraceInfo {
  trace_id: string;
  text: string;
  chat: boolean;
  length: number;
  n_prompt: number;
  finish_reason: string | null;
  edits: EditSpec[];
}

export interface TopNeuron {
  layer: number;
  unit: number;
  score: number;
  value: number;
}

export interface TopResult {
  mode: "active" | "selective" | "attribution";
  positions: number[];
  neurons: TopNeuron[];
  target?: TokenInfo;
}

export interface NeuronProfile {
  layer: number;
  unit: number;
  output_norm: number;
  effect_std: number;
  promotes: Array<TokenInfo & { effect: number }>;
  suppresses: Array<TokenInfo & { effect: number }>;
}

export type GenerateEvent =
  | { type: "start"; info: TraceInfo; summary: Summary }
  | { type: "token"; index: number; summary: Summary; watch: Record<string, number> }
  | { type: "end"; info: TraceInfo; scales: number[]; tokens_per_second: number | null }
  | { type: "error"; detail: string };

/** A trace as the client holds it: per-layer rows that grow during generation. */
export interface TraceData {
  id: string;
  info: TraceInfo;
  tokens: TokenInfo[];
  nPrompt: number;
  residNorm: number[][];
  attnNorm: number[][];
  mlpNorm: number[][];
  lensIds: number[][][];
  lensProbs: number[][][];
  lensEntropy: number[][];
  vocabulary: Record<string, string>;
  scales: number[] | null;
  streaming: boolean;
  tokensPerSecond: number | null;
}

export const neuronKey = (layer: number, unit: number) => `${layer}:${unit}`;
export const parseKey = (key: string) => {
  const [layer, unit] = key.split(":").map(Number);
  return { layer, unit };
};
