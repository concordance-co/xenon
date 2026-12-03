import { describe, it, expect } from "vitest";
import { decodeFloat16 } from "./api";
import { layoutFor, robustScale, visible } from "./tower/scene";
import type { ModelDescription } from "./types";

/** Encode float32 values as IEEE 754 half floats, for values that are exact in both. */
function encodeFloat16(values: number[]): ArrayBuffer {
  const out = new Uint16Array(values.length);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  values.forEach((value, i) => {
    f32[0] = value;
    const bits = u32[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = ((bits >>> 23) & 0xff) - 127 + 15;
    const fraction = (bits >>> 13) & 0x3ff;
    if (value === 0) out[i] = sign;
    else if (exponent <= 0) out[i] = sign | (((bits & 0x7fffff) | 0x800000) >>> (14 - exponent + 0)) >>> 0;
    else out[i] = sign | (exponent << 10) | fraction;
  });
  return out.buffer;
}

function description(overrides: Partial<ModelDescription["dims"]>, layers = 4): ModelDescription {
  return {
    id: "m", path: "/m", model_type: "x", architectures: [], family: "swiglu", weights: "complete", source: "safetensors", dtype: null,
    dims: { n_layers: layers, d_model: 64, n_heads: 8, n_kv_heads: 8, head_dim: 8, d_mlp: 256, vocab: 100, context: 128, activation: "silu",
            tied_embeddings: false, positions: "rotary", ...overrides },
    params: { total: 0, embedding: 0, attention: 0, mlp: 0, router: 0, norm: 0, head: 0, other: 0 },
    stack: { prefix: "model.layers", count: layers, signatures: [[]], layers: new Array(layers).fill(0), layer_params: new Array(layers).fill(0) },
    globals: [], aux: [],
  };
}

describe("decodeFloat16", () => {
  it("decodes normal, negative, zero, and large values exactly", () => {
    const values = [0, 1, -1, 0.5, -2.25, 1024, 4224, -131, 65504, 0.000030517578125];
    expect(Array.from(decodeFloat16(encodeFloat16(values)))).toEqual(values);
  });

  it("decodes subnormals, infinities, and NaN", () => {
    const decoded = decodeFloat16(new Uint16Array([0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00, 0x8000]).buffer);
    expect(decoded[0]).toBeCloseTo(5.960464477539063e-8, 20);
    expect(decoded[1]).toBeCloseTo(-5.960464477539063e-8, 20);
    expect(decoded[2]).toBe(Infinity);
    expect(decoded[3]).toBe(-Infinity);
    expect(Number.isNaN(decoded[4])).toBe(true);
    expect(Object.is(decoded[5], -0)).toBe(true);
  });
});

describe("layoutFor", () => {
  it("gives every neuron a grid cell and prefers an exact rectangle", () => {
    for (const dMlp of [3072, 12288, 14336, 9216, 17408, 257]) {
      const layout = layoutFor(description({ d_mlp: dMlp }));
      expect(layout.gridW * layout.gridH).toBeGreaterThanOrEqual(dMlp);
      expect(layout.gridW * (layout.gridH - 1)).toBeLessThan(dMlp);
      expect(layout.hasNeurons).toBe(true);
    }
    expect(layoutFor(description({ d_mlp: 12288 }))).toMatchObject({ gridW: 128, gridH: 96 });
    expect(layoutFor(description({ d_mlp: 3072 }))).toMatchObject({ gridW: 64, gridH: 48 });
  });

  it("draws mixture-of-experts layers without neuron points", () => {
    const layout = layoutFor(description({ experts: 128, d_expert: 768, experts_per_token: 8 }, 48));
    expect(layout.hasNeurons).toBe(false);
    expect(layout.experts).toBe(128);
    expect(layout.layers).toBe(48);
  });

  it("arranges heads in a full rectangle", () => {
    for (const heads of [12, 16, 32, 40]) {
      const layout = layoutFor(description({ n_heads: heads }));
      expect(layout.headCols * layout.headRows).toBe(heads);
    }
  });
});

describe("helpers", () => {
  it("scales by a high percentile and ignores one outlier", () => {
    const values = new Float32Array(4096).fill(1);
    values[7] = 1e6;
    expect(robustScale(values, 0, values.length)).toBe(1);
  });

  it("makes whitespace in tokens visible", () => {
    expect(visible(" Paris")).toBe("·Paris");
    expect(visible("\n")).toBe("↵");
    expect(visible("a b")).toBe("a b");
  });
});
