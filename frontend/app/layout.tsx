import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DRISHTI — Advanced AI from Bangladesh",
  description: "Bangladesh's most advanced AI assistant. Multi-expert LLM system with web search, code generation, and deep reasoning.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body suppressHydrationWarning style={{ background: "#0a0a0f", minHeight: "100vh", overflowX: "hidden", overflowY: "auto", margin: 0 }}>
        {children}
      </body>
    </html>
  );
}
