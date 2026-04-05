"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const BACKEND =
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  "https://red1-for-hek-drishti-backend.hf.space";

// ═══════════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════════
interface Source {
  title: string;
  url: string;
  domain: string;
  engine: string;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  modelType?: string;
  sources?: Source[];
  searchMode?: string;
  pagesAnalyzed?: number;
  isStreaming?: boolean;
}

interface SearchLive {
  active: boolean;
  phase: "engines" | "sources" | "reading" | "synthesizing";
  statusText: string;
  engines: string[];
  sourcesFound: number;
  readingCount: number;
  isDeep: boolean;
}

const IDLE: SearchLive = {
  active: false,
  phase: "engines",
  statusText: "",
  engines: [],
  sourcesFound: 0,
  readingCount: 0,
  isDeep: false,
};

// ═══════════════════════════════════════════════════════════════════════════════
// Constants
// ═══════════════════════════════════════════════════════════════════════════════
const MODEL_LABELS: Record<string, { label: string; icon: string; color: string }> = {
  coding:    { label: "Code Expert",    icon: "💻", color: "#22d3ee" },
  reasoning: { label: "Deep Reasoning", icon: "🧠", color: "#a78bfa" },
  thinking:  { label: "Fast Thinking",  icon: "💡", color: "#c084fc" },
  general:   { label: "General Chat",   icon: "💬", color: "#6366f1" },
  vision:    { label: "Vision",         icon: "👁️", color: "#f59e0b" },
  search:    { label: "Web Search",     icon: "🔍", color: "#f472b6" },
  fast:      { label: "Quick Answer",   icon: "⚡", color: "#fbbf24" },
};

const ENGINE_DOMAINS: Record<string, string> = {
  DuckDuckGo: "duckduckgo.com",
  Brave: "brave.com",
  Bing: "bing.com",
  Wikipedia: "wikipedia.org",
};

// ═══════════════════════════════════════════════════════════════════════════════
// Favicon — Google favicon service (auto-resolves any domain logo)
// ═══════════════════════════════════════════════════════════════════════════════
function Favicon({ domain, size = 16 }: { domain: string; size?: number }) {
  return (
    <img
      src={`https://www.google.com/s2/favicons?domain=${encodeURIComponent(domain)}&sz=64`}
      width={size}
      height={size}
      alt=""
      style={{ borderRadius: 3, display: "inline-block", flexShrink: 0 }}
      onError={e => {
        (e.currentTarget as HTMLImageElement).style.display = "none";
      }}
    />
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Citation chip — [N] in LLM output becomes a clickable favicon+number pill
// ═══════════════════════════════════════════════════════════════════════════════
function CitationChip({ num, src }: { num: number; src: Source }) {
  return (
    <a
      href={src.url}
      target="_blank"
      rel="noopener noreferrer"
      title={`[${num}] ${src.title}`}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 3,
        padding: "1px 5px 1px 3px",
        height: 18,
        background: "#1a1a2e",
        border: "1px solid #2d3748",
        borderRadius: 10,
        fontSize: "0.68rem",
        color: "#94a3b8",
        textDecoration: "none",
        verticalAlign: "middle",
        margin: "0 2px",
        cursor: "pointer",
      }}
    >
      <Favicon domain={src.domain} size={11} />
      <span style={{ fontWeight: 600 }}>{num}</span>
    </a>
  );
}

// Turn [N] references into markdown links that our custom `a` component catches
function preprocessCitations(content: string): string {
  return content.replace(/\[(\d+)\]/g, "[$1](---cite---$1)");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Live search card — shown while search is running, before content arrives
// ═══════════════════════════════════════════════════════════════════════════════
function SearchLiveCard({ live }: { live: SearchLive }) {
  return (
    <div
      style={{
        padding: "1rem",
        background: "#0d0d1a",
        border: "1px solid #f472b630",
        borderRadius: "4px 16px 16px 16px",
        display: "flex",
        flexDirection: "column",
        gap: "0.7rem",
        minWidth: 260,
        maxWidth: 500,
      }}
    >
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
        <div
          style={{
            width: 8,
            height: 8,
            borderRadius: "50%",
            background: "#f472b6",
            boxShadow: "0 0 8px #f472b6",
            animation: "pulseDot 1.2s ease-in-out infinite",
          }}
        />
        <span
          style={{
            fontSize: "0.7rem",
            color: "#f472b6",
            fontWeight: 700,
            letterSpacing: "0.07em",
          }}
        >
          {live.isDeep ? "DEEP SEARCH" : "WEB SEARCH"}
        </span>
        {live.sourcesFound > 0 && (
          <span style={{ marginLeft: "auto", fontSize: "0.68rem", color: "#64748b" }}>
            {live.sourcesFound} sources
          </span>
        )}
      </div>

      {/* Engine logos — pulse while actively searching */}
      {live.engines.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}>
          {live.engines.map((eng, i) => (
            <div
              key={eng}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "0.3rem",
                padding: "0.22rem 0.5rem",
                background: "#111122",
                border: "1px solid #1e2030",
                borderRadius: 6,
                fontSize: "0.7rem",
                color: "#64748b",
                animation:
                  live.phase === "engines" || live.phase === "sources"
                    ? `engineBounce 1.8s ease-in-out ${i * 0.18}s infinite`
                    : "none",
              }}
            >
              <Favicon domain={ENGINE_DOMAINS[eng] || eng} size={13} />
              <span>{eng}</span>
            </div>
          ))}
        </div>
      )}

      {/* Status text */}
      {live.statusText && (
        <div style={{ fontSize: "0.8rem", color: "#94a3b8", lineHeight: 1.5 }}>
          {live.statusText}
        </div>
      )}

      {/* Reading progress bars */}
      {(live.phase === "reading" || live.phase === "synthesizing") &&
        live.readingCount > 0 && (
          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
            {Array.from({ length: Math.min(live.readingCount, 12) }).map((_, i) => (
              <div
                key={i}
                style={{
                  height: 3,
                  flex: 1,
                  borderRadius: 2,
                  minWidth: 10,
                  background: (["#6366f1", "#8b5cf6", "#a78bfa", "#f472b6"] as string[])[
                    i % 4
                  ],
                  opacity: live.phase === "synthesizing" ? 1 : 0.5,
                  animation:
                    live.phase === "reading"
                      ? `readBar 1.2s ease-in-out ${i * 0.1}s infinite`
                      : "none",
                }}
              />
            ))}
            <span
              style={{
                fontSize: "0.65rem",
                color: "#64748b",
                flexShrink: 0,
                marginLeft: 4,
              }}
            >
              {live.readingCount} pages
            </span>
          </div>
        )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Sources panel — numbered pills with site favicon + domain, +N more button
// ═══════════════════════════════════════════════════════════════════════════════
function SourcesPanel({
  sources,
  mode,
  pages,
}: {
  sources: Source[];
  mode?: string;
  pages?: number;
}) {
  const [showAll, setShowAll] = useState(false);
  if (!sources.length) return null;
  const shown = showAll ? sources : sources.slice(0, 6);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
      {/* Stats line */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.4rem",
          fontSize: "0.68rem",
          color: "#64748b",
          flexWrap: "wrap",
        }}
      >
        <span style={{ color: "#f472b6", fontWeight: 700 }}>🔍 Sources</span>
        <span>·</span>
        <span>{sources.length} found</span>
        {pages != null && pages > 0 && (
          <>
            <span>·</span>
            <span>{pages} pages read</span>
          </>
        )}
        {mode === "deep" && (
          <span style={{ color: "#a78bfa", fontWeight: 600 }}>· Deep Search</span>
        )}
      </div>

      {/* Source pills — click to open URL */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
        {shown.map((src, i) => (
          <a
            key={i}
            href={src.url}
            target="_blank"
            rel="noopener noreferrer"
            title={src.title}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "0.3rem",
              padding: "0.22rem 0.55rem 0.22rem 0.35rem",
              background: "#0d0d1a",
              border: "1px solid #1e1e2e",
              borderRadius: 6,
              fontSize: "0.7rem",
              color: "#94a3b8",
              textDecoration: "none",
              maxWidth: 180,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            <span
              style={{
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                width: 15,
                height: 15,
                borderRadius: 4,
                background: "#1a1a2e",
                fontSize: "0.6rem",
                color: "#6366f1",
                fontWeight: 700,
                flexShrink: 0,
              }}
            >
              {i + 1}
            </span>
            <Favicon domain={src.domain} size={13} />
            <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
              {src.domain}
            </span>
          </a>
        ))}
        {!showAll && sources.length > 6 && (
          <button
            onClick={() => setShowAll(true)}
            style={{
              padding: "0.22rem 0.55rem",
              background: "#0d0d1a",
              border: "1px solid #1e1e2e",
              borderRadius: 6,
              fontSize: "0.7rem",
              color: "#64748b",
              cursor: "pointer",
            }}
          >
            +{sources.length - 6} more
          </button>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Message bubble — handles user, assistant, and live search messages
// ═══════════════════════════════════════════════════════════════════════════════
function MessageBubble({
  msg,
  isCurrentSearch,
  searchLive,
}: {
  msg: Message;
  isCurrentSearch: boolean;
  searchLive: SearchLive;
}) {
  // Ref keeps sources accessible inside the stable mdComponents closure
  const sourcesRef = useRef<Source[]>(msg.sources || []);
  useEffect(() => {
    sourcesRef.current = msg.sources || [];
  }, [msg.sources]);

  // Stable ReactMarkdown components — intercepts ---cite---N links
  const mdComponents = useMemo(
    () => ({
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      a: ({ href, children }: any) => {
        const m = href?.match(/^---cite---(\d+)$/);
        if (m) {
          const src = sourcesRef.current[+m[1] - 1];
          return src ? (
            <CitationChip num={+m[1]} src={src} />
          ) : (
            <sup style={{ fontSize: "0.7em", color: "#6366f1" }}>[{m[1]}]</sup>
          );
        }
        return (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            style={{ color: "#818cf8", textDecoration: "underline" }}
          >
            {children}
          </a>
        );
      },
    }),
    [] // stable — reads sources via ref
  );

  const isSearch = msg.modelType === "search";
  const hasContent = msg.content.length > 0;
  const modelInfo = msg.modelType ? MODEL_LABELS[msg.modelType] : null;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: msg.role === "user" ? "row-reverse" : "row",
        gap: "0.75rem",
        alignItems: "flex-start",
        animation: "fadeIn 0.2s ease",
      }}
    >
      {/* Avatar */}
      <div
        style={{
          width: 32,
          height: 32,
          borderRadius: 8,
          flexShrink: 0,
          background:
            msg.role === "user"
              ? "linear-gradient(135deg, #374151, #1f2937)"
              : "linear-gradient(135deg, #6366f1, #8b5cf6)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontSize: 14,
          fontWeight: "bold",
          color: "#fff",
        }}
      >
        {msg.role === "user" ? "U" : "D"}
      </div>

      {/* Content column */}
      <div
        style={{
          maxWidth: "78%",
          display: "flex",
          flexDirection: "column",
          gap: "0.35rem",
        }}
      >
        {/* Model label */}
        {msg.role === "assistant" && modelInfo && (
          <div style={{ fontSize: "0.7rem", color: modelInfo.color, paddingLeft: "0.1rem" }}>
            {modelInfo.icon} {modelInfo.label}
          </div>
        )}

        {/* ── User bubble ── */}
        {msg.role === "user" ? (
          <div
            style={{
              padding: "0.7rem 1rem",
              borderRadius: "16px 4px 16px 16px",
              background: "#1e293b",
              color: "#e2e8f0",
              fontSize: "0.92rem",
              lineHeight: 1.6,
            }}
          >
            <span style={{ whiteSpace: "pre-wrap" }}>{msg.content}</span>
          </div>

        /* ── Search in-progress (no content yet) ── */
        ) : isSearch && isCurrentSearch && !hasContent ? (
          msg.sources && msg.sources.length > 0 ? (
            // Sources arrived, waiting for first token
            <div
              style={{
                padding: "0.85rem 1rem",
                background: "#0d0d1a",
                border: "1px solid #f472b630",
                borderRadius: "4px 16px 16px 16px",
                display: "flex",
                flexDirection: "column",
                gap: "0.6rem",
              }}
            >
              <SourcesPanel
                sources={msg.sources}
                mode={msg.searchMode}
                pages={msg.pagesAnalyzed}
              />
              <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                {[0, 1, 2].map(i => (
                  <div
                    key={i}
                    style={{
                      width: 5,
                      height: 5,
                      borderRadius: "50%",
                      background: "#6366f1",
                      animation: `blink 1.2s ease-in-out ${i * 0.2}s infinite`,
                    }}
                  />
                ))}
                <span style={{ fontSize: "0.75rem", color: "#64748b" }}>
                  {searchLive.statusText || "Generating answer..."}
                </span>
              </div>
            </div>
          ) : (
            // Still searching — live progress card with engine logos
            <SearchLiveCard live={searchLive} />
          )

        /* ── Normal / completed assistant bubble ── */
        ) : (
          <div
            style={{
              padding: "0.75rem 1rem",
              borderRadius: "4px 16px 16px 16px",
              background: "#111118",
              border: "1px solid #1e1e2e",
              color: "#e2e8f0",
              fontSize: "0.92rem",
              lineHeight: 1.6,
            }}
          >
            {/* Sources panel pinned above answer for search results */}
            {isSearch && msg.sources && msg.sources.length > 0 && (
              <div
                style={{
                  marginBottom: "0.75rem",
                  paddingBottom: "0.75rem",
                  borderBottom: "1px solid #1e1e2e",
                }}
              >
                <SourcesPanel
                  sources={msg.sources}
                  mode={msg.searchMode}
                  pages={msg.pagesAnalyzed}
                />
              </div>
            )}

            {/* Markdown with inline citation chips */}
            <div className="prose-drishti">
              {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
              <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents as any}>
                {preprocessCitations(msg.content)}
              </ReactMarkdown>
              {msg.isStreaming && (
                <span
                  style={{
                    display: "inline-block",
                    width: 2,
                    height: "1em",
                    background: "#6366f1",
                    marginLeft: 2,
                    animation: "blink 1s step-end infinite",
                    verticalAlign: "text-bottom",
                  }}
                />
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main ChatPage
// ═══════════════════════════════════════════════════════════════════════════════
export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isConnected, setIsConnected] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [currentModel, setCurrentModel] = useState<string | null>(null);
  const [searchLive, setSearchLive] = useState<SearchLive>(IDLE);
  const [currentMsgId, setCurrentMsgId] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const currentMsgIdRef = useRef<string | null>(null);
  const sessionIdRef = useRef<string>("");

  useEffect(() => {
    if (typeof window === "undefined") return;
    const key = "drishti_main_session_id";
    let sid = window.localStorage.getItem(key) || "";
    if (!sid) {
      sid = `drishti_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
      window.localStorage.setItem(key, sid);
    }
    sessionIdRef.current = sid;
  }, []);

  // ── WebSocket ────────────────────────────────────────────────────────────────
  useEffect(() => {
    const wsUrl =
      BACKEND.replace("https://", "wss://").replace("http://", "ws://") + "/ws/chat";

    const connect = () => {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.onopen = () => setIsConnected(true);
      ws.onclose = () => { setIsConnected(false); setTimeout(connect, 3000); };
      ws.onerror = () => ws.close();

      ws.onmessage = e => {
        const data = JSON.parse(e.data);

        if (data.type === "routing") {
          setCurrentModel(data.model);
          setIsThinking(false);
          if (data.model === "search") setSearchLive({ ...IDLE, active: true });
          const id = Date.now().toString();
          currentMsgIdRef.current = id;
          setCurrentMsgId(id);
          setMessages(prev => [...prev, {
            id, role: "assistant", content: "", modelType: data.model, isStreaming: true,
          }]);

        } else if (data.type === "search_progress") {
          setSearchLive(prev => ({
            ...prev,
            phase: data.phase || prev.phase,
            engines: data.engines || prev.engines,
            sourcesFound: data.count !== undefined ? data.count : prev.sourcesFound,
            readingCount:
              data.phase === "reading" ? (data.count || prev.readingCount) : prev.readingCount,
            isDeep: data.is_deep || prev.isDeep,
          }));

        } else if (data.type === "status") {
          setSearchLive(prev => prev.active ? { ...prev, statusText: data.message } : prev);

        } else if (data.type === "sources") {
          setSearchLive(prev => ({ ...prev, phase: "synthesizing" }));
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current
              ? { ...m, sources: data.sources, searchMode: data.mode, pagesAnalyzed: data.pages_analyzed }
              : m
          ));

        } else if (data.type === "token") {
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current
              ? { ...m, content: m.content + data.content }
              : m
          ));

        } else if (data.type === "done") {
          setSearchLive(IDLE);
          setMessages(prev => prev.map(m =>
            m.id === currentMsgIdRef.current ? { ...m, isStreaming: false } : m
          ));
          setCurrentModel(null);
          setCurrentMsgId(null);
          currentMsgIdRef.current = null;

        } else if (data.type === "error") {
          setSearchLive(IDLE);
          setIsThinking(false);
          setCurrentMsgId(null);
          currentMsgIdRef.current = null;
        }
      };
    };

    connect();
    return () => wsRef.current?.close();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, searchLive]);

  // ── Send ─────────────────────────────────────────────────────────────────────
  const send = () => {
    const msg = input.trim();
    if (!msg || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    setMessages(prev => [...prev, { id: Date.now().toString(), role: "user", content: msg }]);
    setInput("");
    setIsThinking(true);
    wsRef.current.send(JSON.stringify({
      message: msg,
      session_id: sessionIdRef.current || "drishti_main",
      history: messages.slice(-10).map(m => ({ role: m.role, content: m.content })),
    }));
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  const handleTextareaInput = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  };

  // ── Render ───────────────────────────────────────────────────────────────────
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
      <main style={{
        flex: 1, overflowY: "auto", padding: "1.5rem",
        display: "flex", flexDirection: "column", gap: "1.5rem",
      }}>
        {messages.length === 0 && (
          <div style={{
            flex: 1, display: "flex", flexDirection: "column",
            alignItems: "center", justifyContent: "center",
            gap: "1.5rem", paddingTop: "4rem",
          }}>
            <div style={{
              width: 64, height: 64, borderRadius: 16,
              background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center", fontSize: 32,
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
              {[
                "Write a Python web scraper",
                "Explain quantum physics simply",
                "What's happening in tech today?",
                "Compare React vs Vue in 2026",
              ].map(s => (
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

        {messages.map(msg => (
          <MessageBubble
            key={msg.id}
            msg={msg}
            isCurrentSearch={searchLive.active && msg.id === currentMsgId}
            searchLive={searchLive}
          />
        ))}

        {/* Thinking dots — between send and routing */}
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
              border: "none",
              cursor: input.trim() && isConnected ? "pointer" : "not-allowed",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 16, transition: "background 0.2s", color: "#fff",
            }}
          >↑</button>
        </div>
        <div style={{ textAlign: "center", fontSize: "0.7rem", color: "#374151", marginTop: "0.6rem" }}>
          DRISHTI can make mistakes. Verify important information.
        </div>
      </div>

      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(6px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes blink {
          0%, 100% { opacity: 1; }
          50%       { opacity: 0; }
        }
        @keyframes pulseDot {
          0%, 100% { opacity: 1; transform: scale(1); }
          50%       { opacity: 0.45; transform: scale(0.75); }
        }
        @keyframes engineBounce {
          0%, 100% { opacity: 0.55; transform: translateY(0); }
          50%       { opacity: 1;   transform: translateY(-2px); }
        }
        @keyframes readBar {
          0%, 100% { opacity: 0.35; }
          50%       { opacity: 1; }
        }
      `}</style>
    </div>
  );
}
