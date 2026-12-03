import type { Config } from "tailwindcss";

/**
 * Ink on paper. Every color is a CSS variable so the paper (light) and sumi
 * (dark) themes share one set of class names. The `ink` scale runs from the
 * page surface (950) to the strongest text (50) in both themes.
 */
const v = (name: string) => `oklch(var(--${name}) / <alpha-value>)`;

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["'Instrument Sans Variable'", "ui-sans-serif", "system-ui", "sans-serif"],
        serif: ["'Newsreader Variable'", "ui-serif", "Georgia", "serif"],
        mono: ["'JetBrains Mono Variable'", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      colors: {
        ink: {
          950: v("ink-950"), 900: v("ink-900"), 850: v("ink-850"), 800: v("ink-800"), 750: v("ink-750"),
          700: v("ink-700"), 600: v("ink-600"), 500: v("ink-500"), 400: v("ink-400"), 300: v("ink-300"),
          200: v("ink-200"), 100: v("ink-100"), 50: v("ink-50"),
        },
        pos: v("pos"),
        neg: v("neg"),
        live: v("live"),
        status: { ok: v("ok"), warn: v("live"), fail: v("fail"), run: v("live"), reuse: v("reuse"), idle: v("ink-500") },
        accent: { DEFAULT: v("live"), hot: v("pos") },
      },
      boxShadow: {
        inspector: "inset 1px 0 0 oklch(var(--ink-800))",
        rail: "inset -1px 0 0 oklch(var(--ink-800))",
        lift: "0 1px 0 oklch(var(--ink-800)), 0 12px 32px -16px oklch(var(--shadow) / 0.35)",
      },
      fontSize: {
        "2xs": ["0.6875rem", { lineHeight: "1rem" }],
      },
      transitionTimingFunction: {
        out: "cubic-bezier(0.16, 1, 0.3, 1)",
      },
      keyframes: {
        breathe: { "0%, 100%": { opacity: "0.35", transform: "scale(0.85)" }, "50%": { opacity: "1", transform: "scale(1)" } },
        rise: { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
        bloom: { from: { opacity: "0.9", transform: "scale(0.4)" }, to: { opacity: "0", transform: "scale(2.6)" } },
      },
      animation: {
        breathe: "breathe 2.4s ease-in-out infinite",
        rise: "rise 0.5s cubic-bezier(0.16, 1, 0.3, 1) both",
        bloom: "bloom 0.9s cubic-bezier(0.16, 1, 0.3, 1) both",
      },
    },
  },
  plugins: [],
};
export default config;
