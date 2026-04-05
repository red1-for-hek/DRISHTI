"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const PRIMARY_BACKEND =
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  "https://red1-for-hek-drishti-backend.hf.space";

function unique(items: string[]): string[] {
  return Array.from(new Set(items.filter(Boolean)));
}

function wsUrlFromBase(base: string): string {
  return base.replace("https://", "wss://").replace("http://", "ws://") + "/ws/chat";
}

function backendCandidates(): string[] {
  const list = unique([
    PRIMARY_BACKEND,
    "http://localhost:8000",
    "https://red1-for-hek-drishti-backend.hf.space",
  ]);

  if (typeof window !== "undefined" && window.location.protocol === "https:") {
    // Browsers block ws/http from https pages; keep secure endpoints only.
    return list.filter(base => base.startsWith("https://"));
  }
  return list;
}

type Role = "user" | "assistant";

interface ModelDef {
  key: string;
  label: string;
  color: string;
  hint: string;
}

interface Source {
  title: string;
  url: string;
  domain: string;
  engine?: string;
}

interface ImgResult {
  title: string;
  thumbnail: string;
  url: string;
  source_url: string;
}

interface ChatMessage {
  id: string;
  role: Role;
  text: string;
  model?: string;
  sources?: Source[];
  images?: ImgResult[];
  localImagePreview?: string;
  isStreaming?: boolean;
}

const MODELS: ModelDef[] = [
  { key: "fast", label: "⚡ Fast", color: "#f59e0b", hint: "Short quick responses" },
  { key: "general", label: "💬 General", color: "#6366f1", hint: "Open-domain chat" },
  { key: "coding", label: "💻 Coding", color: "#06b6d4", hint: "Code generation + debug" },
  { key: "reasoning", label: "🧠 Reasoning", color: "#8b5cf6", hint: "Deep analysis" },
  { key: "thinking", label: "💡 Thinking", color: "#c084fc", hint: "Math + step logic" },
  { key: "vision", label: "👁️ Vision", color: "#10b981", hint: "Image understanding" },
  { key: "search", label: "🔍 Search", color: "#ec4899", hint: "Web + sources + images" },
];

function modelByKey(key: string): ModelDef {
  return MODELS.find(m => m.key === key) || MODELS[0];
}

export default function TestPage() {
  const [mounted, setMounted] = useState(false);
  const [selectedModel, setSelectedModel] = useState<string>("fast");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState("");
  const [connected, setConnected] = useState(false);
  const [activeBackend, setActiveBackend] = useState("");
  const [running, setRunning] = useState(false);
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string>("");
  const [visionImageUrl, setVisionImageUrl] = useState("");

  const wsRef = useRef<WebSocket | null>(null);
  const currentReplyIdRef = useRef<string | null>(null);
  const sessionIdRef = useRef<string>("");
  const bottomRef = useRef<HTMLDivElement>(null);

  const selected = useMemo(() => modelByKey(selectedModel), [selectedModel]);

  useEffect(() => {
    setMounted(true);

    if (typeof window !== "undefined") {
      const key = "drishti_test_session_id";
      let sid = window.localStorage.getItem(key) || "";
      if (!sid) {
        sid = `drishti_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
        window.localStorage.setItem(key, sid);
      }
      sessionIdRef.current = sid;
    }
  }, []);

  useEffect(() => {
    const candidates = backendCandidates();
    if (!candidates.length) {
      setStatus("No backend URL available.");
      return;
    }

    let stopped = false;
    let index = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (stopped) return;

      const base = candidates[index % candidates.length];
      const wsUrl = wsUrlFromBase(base);
      setStatus(`Connecting: ${base}`);

      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (stopped) return;
        setConnected(true);
        setActiveBackend(base);
        setStatus(`Connected: ${base}`);
      };

      ws.onclose = () => {
        if (stopped) return;
        setConnected(false);
        setRunning(false);
        index += 1;
        const nextBase = candidates[index % candidates.length];
        setStatus(`Disconnected. Reconnecting via ${nextBase}...`);
        timer = setTimeout(connect, 1500);
      };

      ws.onerror = () => {
        ws.close();
      };

      ws.onmessage = event => {
        const data = JSON.parse(event.data);

        if (data.type === "routing") {
          const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
          currentReplyIdRef.current = id;

          setMessages(prev => [
            ...prev,
            { id, role: "assistant", text: "", model: data.model, isStreaming: true },
          ]);

          const runtime = data.runtime_model_name ? ` -> Runtime: ${data.runtime_model_name}` : "";
          setStatus(`Model: ${data.model_name}${runtime}`);
          return;
        }

        if (data.type === "status") {
          setStatus(data.message || "Working...");
          return;
        }

        if (data.type === "search_progress") {
          const phase = data.phase || "search";
          const engines = Array.isArray(data.engines) ? ` | ${data.engines.join(", ")}` : "";
          setStatus(`${phase}${engines}`);
          return;
        }

        if (data.type === "sources") {
          setMessages(prev =>
            prev.map(m =>
              m.id === currentReplyIdRef.current ? { ...m, sources: data.sources || [] } : m
            )
          );
          return;
        }

        if (data.type === "images") {
          setMessages(prev =>
            prev.map(m =>
              m.id === currentReplyIdRef.current ? { ...m, images: data.images || [] } : m
            )
          );
          return;
        }

        if (data.type === "token") {
          setMessages(prev =>
            prev.map(m =>
              m.id === currentReplyIdRef.current ? { ...m, text: m.text + (data.content || "") } : m
            )
          );
          return;
        }

        if (data.type === "done") {
          setRunning(false);
          setMessages(prev =>
            prev.map(m =>
              m.id === currentReplyIdRef.current ? { ...m, isStreaming: false } : m
            )
          );
          currentReplyIdRef.current = null;
          setStatus("Done");
          return;
        }

        if (data.type === "error") {
          setRunning(false);
          const err = data.message || "Unknown server error";
          setStatus(`Error: ${err}`);
          if (currentReplyIdRef.current) {
            setMessages(prev =>
              prev.map(m =>
                m.id === currentReplyIdRef.current
                  ? { ...m, text: `ERROR: ${err}`, isStreaming: false }
                  : m
              )
            );
            currentReplyIdRef.current = null;
          }
        }
      };
    };

    connect();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
      wsRef.current?.close();
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, status]);

  const onPickImage = (file: File | null) => {
    if (!file) {
      setImageDataUrl(null);
      setImageName("");
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const value = typeof reader.result === "string" ? reader.result : "";
      if (!value.startsWith("data:image/")) {
        setStatus("Please upload a valid image file.");
        return;
      }
      setImageDataUrl(value);
      setImageName(file.name);
    };
    reader.onerror = () => setStatus("Failed to read image.");
    reader.readAsDataURL(file);
  };

  const send = () => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      setStatus(activeBackend ? `WebSocket is not connected (${activeBackend}).` : "WebSocket is not connected.");
      return;
    }

    const trimmed = input.trim();
    const visionNeedsImage = selectedModel === "vision";
    const chosenVisionImage = visionImageUrl.trim() || imageDataUrl || "";
    if (visionNeedsImage && !chosenVisionImage) {
      setStatus("Vision test needs either an uploaded image or a public image URL.");
      return;
    }

    if (!trimmed && !chosenVisionImage) {
      setStatus("Please write a prompt.");
      return;
    }

    const userText = trimmed || "Describe this image in detail.";

    const history = messages
      .filter(m => m.text)
      .slice(-12)
      .map(m => ({ role: m.role, content: m.text }));

    const userMsg: ChatMessage = {
      id: `${Date.now()}_user`,
      role: "user",
      text: userText,
      localImagePreview: visionNeedsImage && imageDataUrl ? imageDataUrl : undefined,
    };

    setMessages(prev => [...prev, userMsg]);
    setRunning(true);
    setStatus("Sending...");

    ws.send(
      JSON.stringify({
        message: userText,
        session_id: sessionIdRef.current || "drishti_test",
        history,
        force_model: selectedModel,
        search_mode: selectedModel === "search" ? "auto" : undefined,
        has_image: visionNeedsImage && !!chosenVisionImage,
        image_base64: visionNeedsImage ? chosenVisionImage : undefined,
      })
    );

    setInput("");
    if (visionNeedsImage) {
      setImageDataUrl(null);
      setImageName("");
      setVisionImageUrl("");
    }
  };

  const clearAll = () => {
    setMessages([]);
    setStatus("Cleared");
    setInput("");
    setImageDataUrl(null);
    setImageName("");
    setVisionImageUrl("");
    setRunning(false);
    currentReplyIdRef.current = null;
  };

  if (!mounted) {
    return <div suppressHydrationWarning style={{ minHeight: "100vh", background: "#090a10" }} />;
  }

  return (
    <div
      suppressHydrationWarning
      style={{
        minHeight: "100vh",
        background: "#090a10",
        color: "#e2e8f0",
        padding: "1.25rem",
        fontFamily: "ui-sans-serif, -apple-system, Segoe UI, sans-serif",
      }}
    >
      <div style={{ maxWidth: 1100, margin: "0 auto", display: "grid", gap: "0.9rem" }}>
        <div
          style={{
            display: "flex",
            gap: "0.8rem",
            alignItems: "center",
            justifyContent: "space-between",
            border: "1px solid #1f2433",
            borderRadius: 12,
            padding: "0.75rem 0.95rem",
            background: "#0f121b",
          }}
        >
          <div>
            <div style={{ fontSize: "1.03rem", fontWeight: 700 }}>DRISHTI Temporary Test Lab</div>
            <div style={{ fontSize: "0.76rem", color: "#8b97ad" }}>
              One place to QA all 7 models: chat, code, search, and vision upload.
            </div>
          </div>
          <div
            style={{
              fontSize: "0.76rem",
              borderRadius: 999,
              padding: "0.25rem 0.6rem",
              border: `1px solid ${connected ? "#14532d" : "#7f1d1d"}`,
              color: connected ? "#22c55e" : "#ef4444",
              background: connected ? "#052e16" : "#2d0909",
            }}
          >
            {connected ? "Connected" : "Disconnected"}
          </div>
        </div>

        <div
          style={{
            border: "1px solid #1f2433",
            borderRadius: 12,
            background: "#0f121b",
            padding: "0.75rem",
            display: "grid",
            gap: "0.75rem",
          }}
        >
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
            {MODELS.map(model => (
              <button
                key={model.key}
                onClick={() => setSelectedModel(model.key)}
                style={{
                  padding: "0.45rem 0.75rem",
                  borderRadius: 8,
                  border: `1px solid ${selectedModel === model.key ? model.color : "#273047"}`,
                  background: selectedModel === model.key ? `${model.color}22` : "#141925",
                  color: selectedModel === model.key ? model.color : "#9aa7bd",
                  cursor: "pointer",
                  fontSize: "0.8rem",
                  fontWeight: 600,
                }}
              >
                {model.label}
              </button>
            ))}
          </div>

          <div style={{ fontSize: "0.76rem", color: selected.color }}>
            Testing {selected.label}: {selected.hint}
          </div>

          {selectedModel === "vision" && (
            <div
              style={{
                display: "flex",
                gap: "0.65rem",
                flexWrap: "wrap",
                alignItems: "center",
                fontSize: "0.76rem",
                color: "#9aa7bd",
              }}
            >
              <input
                type="file"
                accept="image/*"
                onChange={e => onPickImage(e.target.files?.[0] || null)}
                style={{ color: "#9aa7bd" }}
              />
                <input
                  value={visionImageUrl}
                  onChange={e => setVisionImageUrl(e.target.value)}
                  placeholder="or paste public image URL (https://...)"
                  style={{
                    minWidth: 280,
                    padding: "0.38rem 0.52rem",
                    borderRadius: 8,
                    background: "#101623",
                    border: "1px solid #273047",
                    color: "#e2e8f0",
                    fontSize: "0.78rem",
                    outline: "none",
                  }}
                />
              {imageName && <span>Selected: {imageName}</span>}
              {imageDataUrl && (
                <img
                  src={imageDataUrl}
                  alt="preview"
                  style={{ width: 52, height: 52, objectFit: "cover", borderRadius: 8, border: "1px solid #334155" }}
                />
              )}
            </div>
          )}

          <div style={{ display: "flex", gap: "0.6rem", alignItems: "center" }}>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
              placeholder={
                selectedModel === "vision"
                  ? "Ask about the uploaded image..."
                  : `Test ${selected.label} with a prompt...`
              }
              style={{
                flex: 1,
                padding: "0.62rem 0.75rem",
                borderRadius: 8,
                background: "#101623",
                border: "1px solid #273047",
                color: "#e2e8f0",
                fontSize: "0.9rem",
                outline: "none",
              }}
            />
            <button
              onClick={send}
              disabled={running || !connected}
              style={{
                padding: "0.62rem 1.05rem",
                borderRadius: 8,
                border: "none",
                cursor: running || !connected ? "not-allowed" : "pointer",
                background: running ? "#334155" : "linear-gradient(135deg,#4f46e5,#9333ea)",
                color: "#fff",
                fontWeight: 700,
                fontSize: "0.84rem",
              }}
            >
              {running ? "Running" : "Send"}
            </button>
            <button
              onClick={clearAll}
              style={{
                padding: "0.62rem 0.9rem",
                borderRadius: 8,
                border: "1px solid #334155",
                cursor: "pointer",
                background: "#151b27",
                color: "#cbd5e1",
                fontWeight: 600,
                fontSize: "0.8rem",
              }}
            >
              Clear
            </button>
          </div>

          <div
            style={{
              fontSize: "0.75rem",
              color: status.startsWith("Error") ? "#f87171" : "#93c5fd",
              background: "#0b1020",
              border: "1px solid #23304b",
              borderRadius: 8,
              padding: "0.45rem 0.6rem",
              minHeight: 30,
            }}
          >
            {status || "Idle"}
          </div>
        </div>

        <div
          style={{
            border: "1px solid #1f2433",
            borderRadius: 12,
            background: "#0f121b",
            minHeight: 420,
            padding: "0.9rem",
            display: "grid",
            gap: "0.8rem",
          }}
        >
          {messages.length === 0 && (
            <div style={{ color: "#6b7280", fontSize: "0.86rem" }}>
              Start testing by choosing a model and sending a prompt.
            </div>
          )}

          {messages.map(msg => (
            <div
              key={msg.id}
              style={{
                display: "flex",
                flexDirection: msg.role === "user" ? "row-reverse" : "row",
                gap: "0.55rem",
                alignItems: "flex-start",
              }}
            >
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 8,
                  background: msg.role === "user" ? "#334155" : "#4f46e5",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "#fff",
                  fontSize: "0.74rem",
                  fontWeight: 700,
                  flexShrink: 0,
                }}
              >
                {msg.role === "user" ? "U" : "D"}
              </div>

              <div style={{ maxWidth: "88%", display: "grid", gap: "0.45rem" }}>
                {msg.model && (
                  <div style={{ fontSize: "0.7rem", color: modelByKey(msg.model).color }}>
                    {modelByKey(msg.model).label}
                  </div>
                )}

                <div
                  style={{
                    background: msg.role === "user" ? "#1e293b" : "#101623",
                    border: "1px solid #273047",
                    borderRadius: 10,
                    padding: "0.65rem 0.75rem",
                    color: "#e5e7eb",
                    fontSize: "0.9rem",
                    lineHeight: 1.58,
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {msg.role === "assistant" ? (
                    <div className="prose-drishti">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.text}</ReactMarkdown>
                      {msg.isStreaming && (
                        <span
                          style={{
                            display: "inline-block",
                            width: 2,
                            height: "1em",
                            background: "#60a5fa",
                            marginLeft: 2,
                            animation: "blink 1s step-end infinite",
                            verticalAlign: "text-bottom",
                          }}
                        />
                      )}
                    </div>
                  ) : (
                    msg.text
                  )}

                  {msg.localImagePreview && (
                    <img
                      src={msg.localImagePreview}
                      alt="uploaded"
                      style={{
                        marginTop: "0.6rem",
                        maxWidth: 280,
                        maxHeight: 240,
                        objectFit: "contain",
                        borderRadius: 8,
                        border: "1px solid #334155",
                        background: "#0b1220",
                      }}
                    />
                  )}
                </div>

                {msg.sources && msg.sources.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
                    {msg.sources.map((s, i) => (
                      <a
                        key={`${msg.id}_src_${i}`}
                        href={s.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "0.35rem",
                          padding: "0.24rem 0.52rem",
                          border: "1px solid #334155",
                          borderRadius: 999,
                          background: "#0b1220",
                          color: "#93c5fd",
                          fontSize: "0.72rem",
                          textDecoration: "none",
                        }}
                        title={s.title}
                      >
                        <img
                          src={`https://www.google.com/s2/favicons?domain=${encodeURIComponent(s.domain)}&sz=32`}
                          width={12}
                          height={12}
                          alt=""
                          style={{ borderRadius: 2 }}
                        />
                        [{i + 1}] {s.domain}
                      </a>
                    ))}
                  </div>
                )}

                {msg.images && msg.images.length > 0 && (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: "0.45rem" }}>
                    {msg.images.slice(0, 8).map((img, i) => (
                      <a
                        key={`${msg.id}_img_${i}`}
                        href={img.source_url || img.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{ display: "block" }}
                        title={img.title}
                      >
                        <img
                          src={img.thumbnail}
                          alt={img.title}
                          style={{
                            width: "100%",
                            height: 88,
                            objectFit: "cover",
                            borderRadius: 8,
                            border: "1px solid #334155",
                            background: "#0b1220",
                          }}
                        />
                      </a>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          <div ref={bottomRef} />
        </div>
      </div>

      <style>{`
        @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0; } }
        .prose-drishti h1, .prose-drishti h2, .prose-drishti h3 {
          color: #f1f5f9;
          margin: 0.65rem 0 0.45rem;
          font-weight: 600;
        }
        .prose-drishti p { margin: 0.4rem 0; line-height: 1.65; }
        .prose-drishti ul, .prose-drishti ol { padding-left: 1.25rem; margin: 0.45rem 0; }
        .prose-drishti li { margin: 0.2rem 0; }
        .prose-drishti a { color: #60a5fa; text-decoration: underline; }
        .prose-drishti code {
          background: #1f2937;
          padding: 0.12rem 0.34rem;
          border-radius: 4px;
          font-size: 0.86em;
        }
        .prose-drishti pre {
          background: #0b1220;
          border: 1px solid #334155;
          border-radius: 8px;
          padding: 0.75rem;
          overflow-x: auto;
          margin: 0.55rem 0;
        }
        .prose-drishti pre code { background: transparent; padding: 0; }
      `}</style>
    </div>
  );
}
