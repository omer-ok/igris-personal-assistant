"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { isChatResponse, isHealthResponse } from "../lib/contracts";

type Connection = "checking" | "connected" | "offline";
type Message = { role: "you" | "igris"; text: string };

export function Dashboard() {
  const [connection, setConnection] = useState<Connection>("checking");
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function checkHealth() {
      try {
        const response = await fetch("/api/v1/health", { signal: controller.signal, cache: "no-store" });
        const data: unknown = await response.json();
        if (!response.ok || !isHealthResponse(data)) throw new Error("Invalid health response");
        setConnection("connected");
      } catch {
        if (!controller.signal.aborted) setConnection("offline");
      }
    }
    void checkHealth();
    return () => { controller.abort(); request.current?.abort(); };
  }, []);

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = message.trim();
    if (!trimmed || sending) return;
    const controller = new AbortController();
    request.current = controller;
    setSending(true);
    setError("");
    try {
      const response = await fetch("/api/v1/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed }), signal: controller.signal,
      });
      const data: unknown = await response.json();
      if (!response.ok || !isChatResponse(data)) throw new Error("Invalid chat response");
      setMessages((current) => [...current, { role: "you", text: trimmed }, { role: "igris", text: data.message }]);
      setMessage("");
      setConnection("connected");
    } catch {
      if (!controller.signal.aborted) setError("Could not reach the backend. Check that both local services are running and try again.");
    } finally {
      if (!controller.signal.aborted) setSending(false);
      if (request.current === controller) request.current = null;
    }
  }

  const statusText = connection === "checking" ? "Checking connection" : connection === "connected" ? "Backend connected" : "Backend offline";
  return (
    <div className="shell">
      <aside className="sidebar" aria-label="Workspace">
        <div className="brand"><span className="brand-mark" aria-hidden="true">I</span><span>IGRIS<small>PERSONAL ASSISTANT</small></span></div>
        <div className="side-section"><span className="section-label">WORKSPACE</span><div className="nav-active"><span aria-hidden="true">◈</span> Overview</div></div>
        <div className="side-bottom"><span className="status-dot" aria-hidden="true" /> Local workspace <small>Running on your machine</small></div>
      </aside>
      <main className="main">
        <header className="topbar"><span className="breadcrumb">Workspace <span>/</span> Overview</span><span className={`connection ${connection}`} role="status"><span aria-hidden="true" />{statusText}</span></header>
        <div className="content">
          <section className="welcome" aria-labelledby="welcome-title"><p className="eyebrow">YOUR PERSONAL WORKSPACE</p><h1 id="welcome-title">Welcome to Igris<span>.</span></h1><p>A quieter place to bring your day together.</p></section>
          <div className="workspace-grid">
            <section className="chat-card" aria-labelledby="chat-title">
              <div className="card-heading"><div><span className="eyebrow">CONVERSATION</span><h2 id="chat-title">Talk to Igris</h2></div><span className="phase-badge">FOUNDATION</span></div>
              <div className="chat-body" aria-live="polite" aria-relevant="additions text">
                {messages.length === 0 ? <div className="empty-state"><div className="empty-icon" aria-hidden="true">✦</div><h3>Start a conversation</h3><p>The chat connection is ready to test. Assistant responses will be available in a later phase.</p></div> : <div className="messages">{messages.map((item, index) => <article className={`message ${item.role}`} key={index}><span>{item.role === "you" ? "YOU" : "IGRIS"}</span><p>{item.text}</p></article>)}</div>}
              </div>
              <form className="composer" onSubmit={send}><label htmlFor="message">Your message</label><div className="composer-row"><textarea id="message" rows={2} maxLength={4000} placeholder="Write a message…" value={message} onChange={(event) => setMessage(event.target.value)} disabled={sending} /><button type="submit" disabled={sending || !message.trim()}>{sending ? "Sending…" : "Send"}<span aria-hidden="true"> ↗</span></button></div><div className="composer-footer"><span>Messages stay in this session.</span><span>{message.length}/4000</span></div>{error && <p className="error" role="alert">{error}</p>}</form>
            </section>
            <aside className="info-card"><span className="eyebrow">GETTING STARTED</span><h2>A foundation for your day.</h2><p>Igris is being built in phases. For now, you can check the connection and try the chat interface.</p><div className="divider" /><div className="info-item"><span className="info-icon" aria-hidden="true">↗</span><div><strong>Connected locally</strong><p>Your interface communicates with the backend on this machine.</p></div></div><div className="info-item"><span className="info-icon" aria-hidden="true">✦</span><div><strong>Assistant coming next</strong><p>Agent capabilities and integrations are not yet active.</p></div></div></aside>
          </div>
          <footer>IGRIS <span>·</span> YOUR PERSONAL ASSISTANT</footer>
        </div>
      </main>
    </div>
  );
}
