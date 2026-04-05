import type { Metadata } from "next";
import Script from "next/script";
import "./globals.css";

export const metadata: Metadata = {
  title: "DRISHTI — Advanced AI from Bangladesh",
  description: "Bangladesh's most advanced AI assistant. Multi-expert LLM system with web search, code generation, and deep reasoning.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body suppressHydrationWarning style={{ background: "#0a0a0f", minHeight: "100vh", overflowX: "hidden", overflowY: "auto", margin: 0 }}>
        <Script id="drishti-strip-extension-attrs" strategy="beforeInteractive">
          {`(() => {
  try {
    const clean = () => {
      const nodes = document.querySelectorAll('[bis_skin_checked], [bis_register], [__processed_914eb6ff-d7a7-4eb1-b9fc-c771cbb1235f__]');
      nodes.forEach((el) => {
        el.removeAttribute('bis_skin_checked');
        el.removeAttribute('bis_register');
        Array.from(el.attributes).forEach((attr) => {
          if (attr.name.startsWith('__processed_')) el.removeAttribute(attr.name);
        });
      });
    };

    clean();
    const obs = new MutationObserver(() => clean());
    obs.observe(document.documentElement, { attributes: true, childList: true, subtree: true });
    setTimeout(() => obs.disconnect(), 8000);
  } catch (_) {}
})();`}
        </Script>
        {children}
      </body>
    </html>
  );
}
