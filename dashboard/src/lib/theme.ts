import { useSyncExternalStore } from "react";

export type ThemeName = "paper" | "sumi";

const listeners = new Set<() => void>();

export function currentTheme(): ThemeName {
  return document.documentElement.dataset.theme === "sumi" ? "sumi" : "paper";
}

export function setTheme(theme: ThemeName): void {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("xenon-theme", theme);
  } catch {
    /* storage can be unavailable; the theme still applies for this page */
  }
  palettes.clear();
  listeners.forEach((fn) => fn());
}

export function useTheme(): ThemeName {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    currentTheme,
  );
}

export type RGB = [number, number, number];

/** OKLCH (L in 0..1, C, H in degrees) to linear-light sRGB. */
function oklchToLinear(l: number, c: number, h: number): RGB {
  const a = c * Math.cos((h * Math.PI) / 180);
  const b = c * Math.sin((h * Math.PI) / 180);
  const l_ = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m_ = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s_ = (l - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
    -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
    -0.0041960863 * l_ - 0.7034186147 * m_ + 1.707614701 * s_,
  ];
}

const encode = (x: number) => {
  const v = Math.min(1, Math.max(0, x));
  return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
};

function parseTriple(value: string): [number, number, number] {
  const [l, c, h] = value.trim().split(/\s+/);
  return [parseFloat(l) / (l.endsWith("%") ? 100 : 1), parseFloat(c), parseFloat(h)];
}

/** Read a design token and return sRGB in 0..1. */
export function tokenRGB(name: string): RGB {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(`--${name}`);
  const [l, c, h] = parseTriple(raw || "50% 0 0");
  const lin = oklchToLinear(l, c, h);
  return [encode(lin[0]), encode(lin[1]), encode(lin[2])];
}

export function tokenOKLCH(name: string): [number, number, number] {
  return parseTriple(getComputedStyle(document.documentElement).getPropertyValue(`--${name}`) || "50% 0 0");
}

export const css = (rgb: RGB, alpha = 1) =>
  `rgb(${Math.round(rgb[0] * 255)} ${Math.round(rgb[1] * 255)} ${Math.round(rgb[2] * 255)} / ${alpha})`;

export interface Palette {
  theme: ThemeName;
  surface: RGB;
  raised: RGB;
  line: RGB;
  faint: RGB;
  muted: RGB;
  text: RGB;
  strong: RGB;
  pos: RGB;
  neg: RGB;
  live: RGB;
  /** 511-entry diverging map over [-1, 1], as RGBA bytes. Index 255 is zero. */
  diverging: Uint8ClampedArray;
}

const palettes = new Map<string, Palette>();

function mixOKLCH(from: [number, number, number], to: [number, number, number], t: number): RGB {
  // Interpolate in OKLab so the midpoint stays clean.
  const lab = (x: [number, number, number]) => [x[0], x[1] * Math.cos((x[2] * Math.PI) / 180), x[1] * Math.sin((x[2] * Math.PI) / 180)];
  const p = lab(from);
  const q = lab(to);
  const l = p[0] + (q[0] - p[0]) * t;
  const a = p[1] + (q[1] - p[1]) * t;
  const b = p[2] + (q[2] - p[2]) * t;
  const lin = oklchToLinear(l, Math.hypot(a, b), (Math.atan2(b, a) * 180) / Math.PI);
  return [encode(lin[0]), encode(lin[1]), encode(lin[2])];
}

/**
 * Colors for canvas and WebGL drawing, read from the active theme. `base`
 * names the token that the diverging map fades to at zero.
 */
export function palette(base: "ink-950" | "ink-900" = "ink-900"): Palette {
  const theme = currentTheme();
  const key = `${theme}:${base}`;
  const cached = palettes.get(key);
  if (cached) return cached;
  const zero = tokenOKLCH(base);
  const pos = tokenOKLCH("pos");
  const neg = tokenOKLCH("neg");
  // The extreme end pushes past the signal color so strong values still separate.
  const posHot: [number, number, number] = theme === "sumi" ? [0.88, 0.14, 62] : [0.46, 0.2, 28];
  const negHot: [number, number, number] = theme === "sumi" ? [0.9, 0.08, 230] : [0.28, 0.13, 268];
  const diverging = new Uint8ClampedArray(511 * 4);
  for (let i = 0; i < 511; i++) {
    const v = (i - 255) / 255;
    const m = Math.abs(v);
    const [signal, hot] = v >= 0 ? [pos, posHot] : [neg, negHot];
    const rgb = m < 0.72 ? mixOKLCH(zero, signal, m / 0.72) : mixOKLCH(signal, hot, (m - 0.72) / 0.28);
    diverging[i * 4] = rgb[0] * 255;
    diverging[i * 4 + 1] = rgb[1] * 255;
    diverging[i * 4 + 2] = rgb[2] * 255;
    diverging[i * 4 + 3] = 255;
  }
  const result: Palette = {
    theme,
    surface: tokenRGB("ink-950"),
    raised: tokenRGB("ink-900"),
    line: tokenRGB("ink-800"),
    faint: tokenRGB("ink-600"),
    muted: tokenRGB("ink-400"),
    text: tokenRGB("ink-100"),
    strong: tokenRGB("ink-50"),
    pos: tokenRGB("pos"),
    neg: tokenRGB("neg"),
    live: tokenRGB("live"),
    diverging,
  };
  palettes.set(key, result);
  return result;
}

/**
 * Map a signed value to the diverging palette. `scale` is the magnitude that
 * maps to full color. A square-root response keeps small activations visible.
 */
export function divergingIndex(value: number, scale: number): number {
  const t = Math.max(-1, Math.min(1, value / scale));
  const shaped = Math.sign(t) * Math.sqrt(Math.abs(t));
  return (255 + Math.round(shaped * 255)) * 4;
}

export function divergingCSS(p: Palette, value: number, scale: number, alpha = 1): string {
  const i = divergingIndex(value, scale);
  return `rgb(${p.diverging[i]} ${p.diverging[i + 1]} ${p.diverging[i + 2]} / ${alpha})`;
}

/** Whether text on the diverging color for `value` should use the page surface color. */
export function needsInverseText(p: Palette, value: number, scale: number): boolean {
  const i = divergingIndex(value, scale);
  const luminance = (0.2126 * p.diverging[i] + 0.7152 * p.diverging[i + 1] + 0.0722 * p.diverging[i + 2]) / 255;
  const textLuminance = 0.2126 * p.strong[0] + 0.7152 * p.strong[1] + 0.0722 * p.strong[2];
  return Math.abs(luminance - textLuminance) < 0.28;
}
