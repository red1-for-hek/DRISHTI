"use client";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "https://red1-for-hek-drishti-backend.hf.space";

const MODEL_LABELS: Record<string, { label: string; icon: string; color: string }> = {
  coding:    { label: "Code Expert",    icon: "💻", color: "#22d3ee" },
  reasoning: { label: "Deep Reasoning", icon: "🧠", color: "#a78bfa" },
  general:   { label: "General Chat",   icon: "💬", color: "#6366f1" },
  math:      { label: "Math Expert",    icon: "📐", color: "#34d399" },
  vision:    { label: "Vision",         icon: "👁️", color: "#f59e0b" },
  search:    { label: "Web Search",     icon: "🔍", color: "#f472b6" },
  fast:      { label: "Quick Answer",   icon: "⚡", color: "#fbbf24" },
};

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  modelType?: string;
  sources?: { title: string; url: string }[];
  isStreaming?: boolean;
}

interface Source { title: string; url: string; }

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isConnected, setIsConnected] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [currentModel, setCurrentModel] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const currentMsgIdRef = useRef<string | null>(null);

  // Connect WebSocket
  useEffect(() => {
    const wsUrl = BACKEND.replace("https://", "wss://").replace("http://", "ws://") + "/ws/chat";
    const connect = () => {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => setIsConnected(true);
      ws.onclose = () => { setIsConnected(false); setTimeout(connect, 3000); };
      ws.onerror = () => ws.close();

      ws.onmessage = (e) => {
        const data = JSON.parse(e.data);
        if (data.type === "routing") {
          setCurrentModel(data.model);
          setIsThinking(false);
          // Start new assistant message
          const id = Date.now().toString();
          currentMsgIdRef.current = id;
          setMessages(prev => [...prev, {
            id, role: "assistant", content: "", modelType: data.model, isStreaming: true
          }]);
        } else if (data.type === "token") {
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current
              ? { ...m, content: m.content + data.content }
              : m
          ));
        } else if (data.type === "sources") {
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current
              ? { ...m, sources: data.sources }
              : m
          ));
        } else if (data.type === "done") {
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current ? { ...m, isStreaming: false } : m
          ));
          setCurrentModel(null);
          currentMsgIdRef.current = null;
        } else if (data.type === "status") {
          setIsThinking(false);
        }
      };
    };
    connect();
    return () => wsRef.current?.close();
  }, []);

  // Auto-scroll
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = () => {
    const msg = input.trim();
    if (!msg || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;

    setMessages(prev => [...prev, { id: Date.now().toString(), role: "user", content: msg }]);
    setInput("");
    setIsThinking(true);

    wsRef.current.send(JSON.stringify({
      message: msg,
      history: messages.slice(-10).map(m => ({ role: m.role, content: m.content })),
    }));

    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  const handleTextareaInput = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh", background: "#0a0a0f" }}>

      {/* Header */}
      <header style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        padding: "0.75rem 1.5rem",
        borderBottom: "1px solid #1e1e2e",
        background: "#0d0d14",
        flexShrink: 0,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 16, fontWeight: "bold", color: "#fff",
          }}>D</div>
          <div>
            <div style={{ fontWeight: 700, fontSize: "1rem", color: "#e2e8f0", letterSpacing: "-0.02em" }}>DRISHTI</div>
            <div style={{ fontSize: "0.7rem", color: "#64748b" }}>Bangladesh&apos;s Most Advanced AI</div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          {currentModel && MODEL_LABELS[currentModel] && (
            <div style={{
              display: "flex", alignItems: "center", gap: "0.35rem",
              padding: "0.25rem 0.65rem", borderRadius: 20,
              background: "#111118", border: "1px solid #1e1e2e",
              fontSize: "0.72rem", color: MODEL_LABELS[currentModel].color,
            }}>
              <span>{MODEL_LABELS[currentModel].icon}</span>
              <span>{MODEL_LABELS[currentModel].label}</span>
            </div>
          )}
          <div style={{
            width: 8, height: 8, borderRadius: "50%",
            background: isConnected ? "#22c55e" : "#ef4444",
          }} title={isConnected ? "Connected" : "Reconnecting..."} />
        </div>
      </header>

      {/* Messages */}
      <main style={{ flex: 1, overflowY: "auto", padding: "1.5rem", display: "flex", flexDirection: "column", gap: "1.5rem" }}>
        {messages.length === 0 && (
          <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1.5rem", paddingTop: "4rem" }}>
            <div style={{
              width: 64, height: 64, borderRadius: 16,
              background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 32,
            }}>🤖</div>
            <div style={{ textAlign: "center" }}>
              <h1 style={{ fontSize: "1.5rem", fontWeight: 700, color: "#e2e8f0", marginBottom: "0.5rem" }}>
                Welcome to DRISHTI
              </h1>
              <p style={{ color: "#64748b", fontSize: "0.9rem" }}>
                Bangladesh&apos;s most advanced AI. Ask me anything.
              </p>
            </div>
            <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", justifyContent: "center", maxWidth: 600 }}>
              {["Write a Python web scraper", "Explain quantum physics simply", "Solve: integral of sin(x)dx", "What's happening in tech today?"].map(s => (
                <button key={s} onClick={() => { setInput(s); textareaRef.current?.focus(); }}
                  style={{
                    padding: "0.5rem 0.9rem", borderRadius: 8,
                    background: "#111118", border: "1px solid #1e1e2e",
                    color: "#94a3b8", fontSize: "0.8rem", cursor: "pointer",
                  }}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} style={{
            display: "flex",
            flexDirection: msg.role === "user" ? "row-reverse" : "row",
            gap: "0.75rem", alignItems: "flex-start",
            animation: "fadeIn 0.2s ease",
          }}>
            {/* Avatar */}
            <div style={{
              width: 32, height: 32, borderRadius: 8, flexShrink: 0,
              background: msg.role === "user"
                ? "linear-gradient(135deg, #374151, #1f2937)"
                : "linear-gradient(135deg, #6366f1, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 14, fontWeight: "bold", color: "#fff",
            }}>
              {msg.role === "user" ? "U" : "D"}
            </div>

            {/* Bubble */}
            <div style={{ maxWidth: "75%", display: "flex", flexDirection: "column", gap: "0.4rem" }}>
              {msg.role === "assistant" && msg.modelType && MODEL_LABELS[msg.modelType] && (
                <div style={{ fontSize: "0.7rem", color: MODEL_LABELS[msg.modelType].color, paddingLeft: "0.1rem" }}>
                  {MODEL_LABELS[msg.modelType].icon} {MODEL_LABELS[msg.modelType].label}
                </div>
              )}
              <div style={{
                padding: "0.75rem 1rem",
                borderRadius: msg.role === "user" ? "16px 4px 16px 16px" : "4px 16px 16px 16px",
                background: msg.role === "user" ? "#1e293b" : "#111118",
                border: msg.role === "user" ? "none" : "1px solid #1e1e2e",
                color: "#e2e8f0", fontSize: "0.92rem", lineHeight: 1.6,
              }}>
                {msg.role === "assistant" ? (
                  <div className="prose-drishti">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                    {msg.isStreaming && (
                      <span style={{ display: "inline-block", width: 2, height: "1em", background: "#6366f1", marginLeft: 2, animation: "blink 1s step-end infinite", verticalAlign: "text-bottom" }} />
                    )}
                  </div>
                ) : (
                  <span style={{ whiteSpace: "pre-wrap" }}>{msg.content}</span>
                )}
              </div>

              {/* Sources */}
              {msg.sources && msg.sources.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem", paddingTop: "0.25rem" }}>
                  <div style={{ fontSize: "0.7rem", color: "#64748b" }}>Sources</div>
                  {msg.sources.map((s: Source, i: number) => (
                    <a key={i} href={s.url} target="_blank" rel="noopener noreferrer"
                      style={{
                        display: "flex", alignItems: "center", gap: "0.4rem",
                        padding: "0.35rem 0.65rem",
                        background: "#0d0d1a", border: "1px solid #1e1e2e",
                        borderRadius: 6, fontSize: "0.75rem", color: "#818cf8",
                        textDecoration: "none",
                      }}>
                      🔗 {s.title}
                    </a>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}

        {/* Thinking indicator */}
        {isThinking && (
          <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
            <div style={{
              width: 32, height: 32, borderRadius: 8,
              background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 14, color: "#fff", fontWeight: "bold",
            }}>D</div>
            <div style={{
              padding: "0.75rem 1rem", borderRadius: "4px 16px 16px 16px",
              background: "#111118", border: "1px solid #1e1e2e",
              display: "flex", gap: "0.3rem", alignItems: "center",
            }}>
              {[0, 1, 2].map(i => (
                <div key={i} style={{
                  width: 6, height: 6, borderRadius: "50%", background: "#6366f1",
                  animation: `blink 1.2s ease-in-out ${i * 0.2}s infinite`,
                }} />
              ))}
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </main>

      {/* Input */}
      <div style={{
        padding: "1rem 1.5rem 1.5rem",
        borderTop: "1px solid #1e1e2e",
        background: "#0a0a0f",
        flexShrink: 0,
      }}>
        <div style={{
          display: "flex", gap: "0.75rem", alignItems: "flex-end",
          background: "#111118", border: "1px solid #1e1e2e",
          borderRadius: 14, padding: "0.6rem 0.75rem",
          transition: "border-color 0.2s",
        }}>
          <textarea
            ref={textareaRef}
            value={input}
            onChange={e => { setInput(e.target.value); handleTextareaInput(); }}
            onKeyDown={handleKeyDown}
            placeholder="Ask DRISHTI anything... (Shift+Enter for new line)"
            rows={1}
            style={{
              flex: 1, background: "none", border: "none", outline: "none",
              resize: "none", color: "#e2e8f0", fontSize: "0.95rem",
              lineHeight: 1.6, maxHeight: 200, overflowY: "auto",
              fontFamily: "inherit",
            }}
          />
          <button
            onClick={send}
            disabled={!input.trim() || !isConnected}
            style={{
              width: 36, height: 36, borderRadius: 8, flexShrink: 0,
              background: input.trim() && isConnected
                ? "linear-gradient(135deg, #6366f1, #8b5cf6)"
                : "#1e1e2e",
              border: "none", cursor: input.trim() && isConnected ? "pointer" : "not-allowed",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 16, transition: "background 0.2s",
            }}
          >
            ↑
          </button>
        </div>
        <div style={{ textAlign: "center", fontSize: "0.7rem", color: "#374151", marginTop: "0.6rem" }}>
          DRISHTI can make mistakes. Verify important information.
        </div>
      </div>

      <style>{`
        @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
      `}</style>
    </div>
  );
}
