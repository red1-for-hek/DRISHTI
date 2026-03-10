"use client";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const BACKEND =
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  "https://red1-for-hek-drishti-backend.hf.space";

const MODELS = [
  { key: "fast",      label: "⚡ Fast",       color: "#fbbf24", desc: "Quick answers" },
  { key: "general",  label: "💬 General",     color: "#6366f1", desc: "General chat" },
  { key: "coding",   label: "💻 Coder",       color: "#22d3ee", desc: "Code & debug" },
  { key: "reasoning",label: "🧠 Reasoning",   color: "#a78bfa", desc: "Deep logic" },
  { key: "thinking", label: "💡 Thinking",    color: "#c084fc", desc: "Fast thinking" },
  { key: "vision",   label: "👁️ Vision",      color: "#f59e0b", desc: "Images" },
  { key: "search",   label: "🔍 Search",      color: "#f472b6", desc: "Web search" },
];

interface ImgResult { title: string; thumbnail: string; url: string; source_url: string; }

export default function TestPage() {
  const [selected, setSelected] = useState<string>("fast");
  const [input, setInput] = useState("");
  const [output, setOutput] = useState("");
  const [status, setStatus] = useState("");
  const [sources, setSources] = useState<{title:string;url:string;domain:string}[]>([]);
  const [images, setImages] = useState<ImgResult[]>([]);
  const [running, setRunning] = useState(false);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const outputRef = useRef<string>("");

  useEffect(() => {
    const wsUrl = BACKEND.replace("https://","wss://").replace("http://","ws://") + "/ws/chat";
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onopen  = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = e => {
      const d = JSON.parse(e.data);
      if (d.type === "status")  setStatus(d.message);
      if (d.type === "search_progress") setStatus(`[${d.phase}] ${d.engines?.join(", ") || ""}`);
      if (d.type === "token") {
        outputRef.current += d.content;
        setOutput(outputRef.current);
      }
      if (d.type === "sources") setSources(d.sources || []);
      if (d.type === "images")  setImages(d.images || []);
      if (d.type === "done")    setRunning(false);
      if (d.type === "error")   { setStatus("ERROR: " + d.message); setRunning(false); }
    };
    return () => ws.close();
  }, []);

  const run = () => {
    if (!input.trim() || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    outputRef.current = "";
    setOutput("");
    setSources([]);
    setImages([]);
    setStatus("Sending...");
    setRunning(true);
    wsRef.current.send(JSON.stringify({
      message: input.trim(),
      force_model: selected,
      search_mode: selected === "search" ? "auto" : undefined,
    }));
  };

  return (
    <div style={{ minHeight:"100vh", background:"#0a0a0f", color:"#e2e8f0",
                  fontFamily:"-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
                  padding:"2rem", maxWidth:900, margin:"0 auto" }}>

      <div style={{ display:"flex", alignItems:"center", justifyContent:"space-between", marginBottom:"1.5rem" }}>
        <h1 style={{ fontSize:"1.4rem", fontWeight:700, color:"#e2e8f0" }}>
          DRISHTI — Model Test Lab
        </h1>
        <span style={{ fontSize:"0.75rem", padding:"0.25rem 0.75rem", borderRadius:20,
                       background: connected ? "#052e16" : "#2d0909",
                       color: connected ? "#22c55e" : "#ef4444",
                       border: `1px solid ${connected ? "#166534" : "#7f1d1d"}` }}>
          {connected ? "● Connected" : "● Disconnected"}
        </span>
      </div>

      {/* Model selector */}
      <div style={{ display:"flex", gap:"0.5rem", flexWrap:"wrap", marginBottom:"1.25rem" }}>
        {MODELS.map(m => (
          <button key={m.key} onClick={() => setSelected(m.key)}
            style={{
              padding:"0.45rem 0.9rem", borderRadius:8, cursor:"pointer",
              background: selected === m.key ? m.color + "22" : "#111118",
              border: `2px solid ${selected === m.key ? m.color : "#1e1e2e"}`,
              color: selected === m.key ? m.color : "#64748b",
              fontSize:"0.82rem", fontWeight: selected === m.key ? 700 : 400,
              transition:"all 0.15s",
            }}>
            {m.label}
            <span style={{ display:"block", fontSize:"0.65rem", color:"#64748b", fontWeight:400 }}>
              {m.desc}
            </span>
          </button>
        ))}
      </div>

      {/* Selected model info */}
      {(() => { const m = MODELS.find(x => x.key === selected)!; return (
        <div style={{ padding:"0.5rem 0.85rem", marginBottom:"1rem", borderRadius:6,
                      background:"#111118", border:`1px solid ${m.color}44`,
                      fontSize:"0.78rem", color: m.color }}>
          Testing: <strong>{m.label}</strong> — {m.desc}
        </div>
      ); })()}

      {/* Input */}
      <div style={{ display:"flex", gap:"0.5rem", marginBottom:"1rem" }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && run()}
          placeholder={`Ask the ${MODELS.find(m=>m.key===selected)?.label} model anything...`}
          style={{
            flex:1, padding:"0.65rem 0.9rem", borderRadius:8,
            background:"#111118", border:"1px solid #1e1e2e",
            color:"#e2e8f0", fontSize:"0.95rem", outline:"none",
          }}
        />
        <button onClick={run} disabled={running || !connected || !input.trim()}
          style={{
            padding:"0.65rem 1.4rem", borderRadius:8, fontSize:"0.9rem",
            fontWeight:700, border:"none", cursor: running ? "not-allowed" : "pointer",
            background: running ? "#1e1e2e" : "linear-gradient(135deg,#6366f1,#8b5cf6)",
            color:"#fff",
          }}>
          {running ? "..." : "Run"}
        </button>
      </div>

      {/* Quick test prompts per model */}
      <div style={{ display:"flex", gap:"0.4rem", flexWrap:"wrap", marginBottom:"1.25rem" }}>
        {({
          fast:      ["What is 2+2?", "Capital of France?", "Who is Elon Musk?"],
          general:   ["Tell me a short joke", "Write a haiku about rain", "Explain AI in 3 sentences"],
          coding:    ["Write a Python fibonacci function","Fix: print('hello world'","Write a REST API in FastAPI"],
          reasoning: ["Why is the sky blue?","Explain the trolley problem","Is 0.999... equal to 1?"],
          thinking:  ["Solve: if 3x+5=20, x=?","Logic: All A are B. All B are C. Are all A C?","Fastest sorting algorithm?"],
          vision:    ["Describe what you see in images","What makes a good photo composition?","Explain color theory"],
          search:    ["Latest AI news 2026","Bangladesh economy 2026","Best programming languages to learn"],
        } as Record<string,string[]>)[selected]?.map(p => (
          <button key={p} onClick={() => setInput(p)}
            style={{
              padding:"0.3rem 0.65rem", borderRadius:6, fontSize:"0.72rem",
              background:"#111118", border:"1px solid #1e1e2e",
              color:"#94a3b8", cursor:"pointer",
            }}>
            {p}
          </button>
        ))}
      </div>

      {/* Status bar */}
      {status && (
        <div style={{ padding:"0.45rem 0.75rem", background:"#0d0d1a",
                      border:"1px solid #1e1e2e", borderRadius:6,
                      fontSize:"0.76rem", color:"#94a3b8", marginBottom:"0.75rem",
                      fontFamily:"monospace" }}>
          {status}
        </div>
      )}

      {/* Sources */}
      {sources.length > 0 && (
        <div style={{ display:"flex", flexWrap:"wrap", gap:"0.35rem", marginBottom:"0.75rem" }}>
          {sources.map((s,i) => (
            <a key={i} href={s.url} target="_blank" rel="noopener noreferrer"
              style={{
                display:"inline-flex", alignItems:"center", gap:"0.3rem",
                padding:"0.22rem 0.55rem", background:"#0d0d1a",
                border:"1px solid #1e1e2e", borderRadius:6,
                fontSize:"0.7rem", color:"#818cf8", textDecoration:"none",
              }}>
              <img src={`https://www.google.com/s2/favicons?domain=${s.domain}&sz=32`}
                   width={12} height={12} alt="" style={{ borderRadius:2 }} />
              [{i+1}] {s.domain}
            </a>
          ))}
        </div>
      )}

      {/* Image grid */}
      {images.length > 0 && (
        <div style={{ marginBottom:"0.75rem" }}>
          <div style={{ fontSize:"0.7rem", color:"#64748b", marginBottom:"0.5rem" }}>
            🖼️ Image results
          </div>
          <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:"0.4rem" }}>
            {images.slice(0,8).map((img,i) => (
              <a key={i} href={img.source_url || img.url} target="_blank" rel="noopener noreferrer">
                <img src={img.thumbnail} alt={img.title}
                  style={{ width:"100%", height:80, objectFit:"cover",
                           borderRadius:6, border:"1px solid #1e1e2e" }}
                  onError={e => { (e.currentTarget as HTMLImageElement).style.display="none"; }}
                />
              </a>
            ))}
          </div>
        </div>
      )}

      {/* Output */}
      <div style={{
        minHeight:200, padding:"1rem", background:"#0d0d14",
        border:"1px solid #1e1e2e", borderRadius:8,
        fontSize:"0.9rem", lineHeight:1.7,
      }}>
        {output ? (
          <div className="prose-drishti">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{output}</ReactMarkdown>
            {running && <span style={{ display:"inline-block", width:2, height:"1em",
              background:"#6366f1", marginLeft:2,
              animation:"blink 1s step-end infinite", verticalAlign:"text-bottom" }} />}
          </div>
        ) : (
          <div style={{ color:"#374151", fontSize:"0.85rem" }}>
            Response will appear here...
          </div>
        )}
      </div>

      <style>{`
        @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }
        .prose-drishti h1,.prose-drishti h2,.prose-drishti h3{color:#e2e8f0;margin:1rem 0 0.5rem;font-weight:600}
        .prose-drishti p{margin:0.5rem 0;line-height:1.7}
        .prose-drishti ul,.prose-drishti ol{padding-left:1.5rem;margin:0.5rem 0}
        .prose-drishti li{margin:0.25rem 0}
        .prose-drishti code{background:#1e1e2e;padding:0.15rem 0.4rem;border-radius:4px;font-size:0.85em;font-family:monospace}
        .prose-drishti pre{background:#0d0d1a;border:1px solid #1e1e2e;border-radius:8px;padding:1rem;overflow-x:auto;margin:0.75rem 0}
        .prose-drishti pre code{background:none;padding:0}
        .prose-drishti a{color:#818cf8;text-decoration:underline}
        .prose-drishti strong{color:#f1f5f9;font-weight:600}
        .prose-drishti blockquote{border-left:3px solid #6366f1;padding-left:1rem;color:#94a3b8;margin:0.75rem 0}
        .prose-drishti table{width:100%;border-collapse:collapse;margin:0.75rem 0}
        .prose-drishti th{background:#1e1e2e;padding:0.5rem 0.75rem;text-align:left;font-weight:600}
        .prose-drishti td{padding:0.5rem 0.75rem;border-top:1px solid #1e1e2e}
      `}</style>
    </div>
  );
}
