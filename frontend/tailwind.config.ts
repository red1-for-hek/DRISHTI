import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        drishti: {
          bg:      "#0a0a0f",
          surface: "#111118",
          border:  "#1e1e2e",
          accent:  "#6366f1",
          accent2: "#8b5cf6",
          text:    "#e2e8f0",
          muted:   "#64748b",
        },
      },
      animation: {
        "fade-in":  "fadeIn 0.2s ease-in-out",
        "slide-up": "slideUp 0.3s ease-out",
        blink:      "blink 1s step-end infinite",
      },
      keyframes: {
        fadeIn:  { "0%": { opacity: "0" }, "100%": { opacity: "1" } },
        slideUp: { "0%": { transform: "translateY(10px)", opacity: "0" }, "100%": { transform: "translateY(0)", opacity: "1" } },
        blink:   { "0%, 100%": { opacity: "1" }, "50%": { opacity: "0" } },
      },
    },
  },
  plugins: [],
};
export default config;
