"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  isChatResponse,
  isHealthResponse,
  type ChatAuthorizationAction,
  type ChatLocation,
  type ChatResponse,
  type SupervisorProgress as SupervisorProgressData,
} from "../lib/contracts";
import type { PlaceMapResponse } from "../lib/places";
import type { EmailWorkspaceResult } from "../lib/email";
import { readOAuthReturn, rememberPendingRequest } from "../lib/oauth-callback";
import { SupervisorProgress } from "./supervisor-progress";
import { PlacesExplorer } from "./places-explorer";
import { EmailWorkspace } from "./email-workspace";

type Connection = "checking" | "connected" | "offline";
type Workspace = "conversation" | "email" | "calendar" | "documents" | "places" | "activity" | "settings";
type Message = {
  role: "you" | "igris";
  text: string;
  authorizationActions?: ChatAuthorizationAction[];
  locationRequest?: boolean;
  places?: PlaceMapResponse | null;
  placeSelectionToken?: string | null;
};

export function Dashboard() {
  const [connection, setConnection] = useState<Connection>("checking");
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [execution, setExecution] = useState<ChatResponse | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [pendingLocationMessage, setPendingLocationMessage] = useState<string | null>(null);
  const [manualLocation, setManualLocation] = useState("");
  const [authorizationNotice, setAuthorizationNotice] = useState("");
  const [selectedPlace, setSelectedPlace] = useState<{ id: string; token: string } | null>(null);
  const [workspace, setWorkspace] = useState<Workspace>("conversation");
  const [placeResult, setPlaceResult] = useState<PlaceMapResponse | null>(null);
  const [emailResult, setEmailResult] = useState<EmailWorkspaceResult | null>(null);
  const [emailTokens, setEmailTokens] = useState<Record<string, string>>({});
  const [selectedEmailId, setSelectedEmailId] = useState<string | null>(null);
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

  useEffect(() => {
    const restore = window.setTimeout(() => {
      let storage: Storage | null = null;
      try {
        storage = window.sessionStorage;
      } catch {
        // Some browsers deny even access to the sessionStorage property. The
        // fixed notice still needs to be displayed in this case.
      }
      const result = readOAuthReturn(window.location.search, storage);
      if (!result) return;
      if (result.pending) setMessage(result.pending);
      setAuthorizationNotice(result.notice);
      window.history.replaceState({}, "", window.location.pathname);
    }, 0);
    return () => window.clearTimeout(restore);
  }, []);

  async function sendMessage(text: string, options: { location?: ChatLocation; locationHint?: string; emailSelection?: { id: string; token: string } } = {}) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    const controller = new AbortController();
    request.current = controller;
    setSending(true);
    setError("");
    try {
      const response = await fetch("/api/v1/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          ...(conversationId ? { conversation_id: conversationId } : {}),
          ...(messages.length > 0 ? { history: messages.slice(-6).map((item) => ({ role: item.role === "you" ? "user" : "assistant", content: item.text.slice(0, 1000) })) } : {}),
          ...(options.location ? { location: options.location } : {}),
          ...(options.locationHint ? { location_hint: options.locationHint } : {}),
          ...(selectedPlace && (/\b(this|selected|that)\b/i.test(trimmed) || Boolean(placeResult?.search.places.find((place) => place.place_id === selectedPlace.id && place.display_name?.text && trimmed.toLowerCase().includes(place.display_name.text.toLowerCase()))) && /\b(place|hours|open|details?|near|nearby|around|coffee|restaurant|mosque)\b/i.test(trimmed)
            ? { selected_place_id: selectedPlace.id, place_selection_token: selectedPlace.token } : {}),
          ...((options.emailSelection || (selectedEmailId && emailTokens[selectedEmailId] && /\b(this|that|selected|sender|previous)\b/i.test(trimmed) && /\b(email|message|sender|summari[sz]e|important|action)\b/i.test(trimmed) ? { id: selectedEmailId, token: emailTokens[selectedEmailId] } : null)) ? (() => { const selected = options.emailSelection || { id: selectedEmailId!, token: emailTokens[selectedEmailId!] }; return { selected_email_id: selected.id, email_selection_token: selected.token }; })() : {}),
        }), signal: controller.signal,
      });
      const data: unknown = await response.json();
      if (!response.ok || !isChatResponse(data)) throw new Error("Invalid chat response");
      setMessages((current) => [...current,
        { role: "you", text: trimmed },
        {
          role: "igris",
          text: data.status === "needs_revision" && /revision limit/i.test(data.message) ? "I couldn’t verify a complete result this time. Try narrowing your request or providing a location." : data.message,
          authorizationActions: data.authorization_actions,
          locationRequest: Boolean(data.location_request),
          places: data.places,
          placeSelectionToken: data.place_selection_token,
        },
      ]);
      setExecution(data);
      setConversationId(data.conversation_id);
      if (data.places && data.place_selection_token) {
        const id = data.places.selected_place_id || data.places.search.places[0]?.place_id;
        setSelectedPlace(id ? { id, token: data.place_selection_token } : null);
        setPlaceResult(data.places);
        setWorkspace("places");
      }
      if (data.status === "completed" && data.email && data.email_selection_token) {
        const token = data.email_selection_token;
        setEmailTokens((current) => ({ ...current, ...Object.fromEntries(data.email!.messages.map((item) => [item.message_id, token])) }));
        setEmailResult((current) => {
          if (!options.emailSelection || !current) return data.email!;
          const updated = new Map(data.email!.messages.map((item) => [item.message_id, item]));
          return { ...current, messages: current.messages.map((item) => updated.get(item.message_id) ?? item) };
        });
        setSelectedEmailId((current) => options.emailSelection?.id ?? current ?? data.email!.messages[0]?.message_id ?? null);
        setWorkspace("email");
      }
      setPendingLocationMessage(data.location_request ? trimmed : null);
      setMessage("");
      setConnection("connected");
    } catch {
      if (!controller.signal.aborted) setError("Could not reach the backend. Check that both local services are running and try again.");
    } finally {
      if (!controller.signal.aborted) setSending(false);
      if (request.current === controller) request.current = null;
    }
  }

  function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage(message);
  }

  function connectGoogle(action: ChatAuthorizationAction, sourceMessage: string) {
    let saved = false;
    try { saved = rememberPendingRequest(window.sessionStorage, sourceMessage); } catch { /* Storage access can be denied. */ }
    if (!saved) {
      setMessage(sourceMessage);
      setError("Could not preserve your request in this browser. Enable session storage and try connecting again.");
      return;
    }
    window.location.assign(action.url);
  }

  function useBrowserLocation() {
    if (!pendingLocationMessage || !navigator.geolocation) {
      setError("Location is unavailable in this browser. Enter a city or neighborhood instead.");
      return;
    }
    setError("");
    navigator.geolocation.getCurrentPosition(
      (position) => {
        void sendMessage(pendingLocationMessage, {
          location: { latitude: position.coords.latitude, longitude: position.coords.longitude },
        });
      },
      () => setError("Location was not shared. Enter a city or neighborhood instead."),
      { enableHighAccuracy: false, maximumAge: 0, timeout: 10_000 },
    );
  }

  function useManualLocation() {
    if (!pendingLocationMessage || !manualLocation.trim()) return;
    void sendMessage(pendingLocationMessage, { locationHint: manualLocation.trim() });
  }

  const statusText = connection === "checking" ? "Connecting" : connection === "connected" ? "Connected" : "Offline";
  const nav: { id: Workspace; label: string; icon: string }[] = [
    { id: "conversation", label: "Conversations", icon: "◌" }, { id: "email", label: "Email", icon: "✉" },
    { id: "calendar", label: "Calendar", icon: "▦" }, { id: "documents", label: "Documents", icon: "▤" },
    { id: "places", label: "Places", icon: "⌖" }, { id: "activity", label: "Recent activity", icon: "◷" },
    { id: "settings", label: "Settings", icon: "⚙" },
  ];
  const activeLabel = nav.find((item) => item.id === workspace)?.label || "Conversations";
  const hasWorkspace = workspace !== "conversation";
  return <div className="shell">
    <aside className="sidebar" aria-label="Workspace navigation">
      <div className="brand"><span className="brand-mark" aria-hidden="true">✦</span><span>igris<small>PERSONAL ASSISTANT</small></span></div>
      <div className="side-section"><span className="section-label">WORKSPACE</span><nav className="side-nav">{nav.map((item) => <button key={item.id} type="button" className={workspace === item.id ? "nav-active" : ""} aria-current={workspace === item.id ? "page" : undefined} onClick={() => setWorkspace(item.id)}><span aria-hidden="true">{item.icon}</span>{item.label}</button>)}</nav></div>
      <div className="side-bottom"><span className="status-dot" aria-hidden="true" /> Your local workspace <small>Private by design</small></div>
    </aside>
    <main className="main">
      <header className="topbar"><div><span className="breadcrumb">Workspace <span>/</span> {activeLabel}</span></div><span className={`connection ${connection}`} role="status"><span aria-hidden="true" />{statusText}</span></header>
      <nav className="mobile-nav" aria-label="Workspace navigation">{nav.slice(0, 5).map((item) => <button key={item.id} type="button" aria-current={workspace === item.id ? "page" : undefined} onClick={() => setWorkspace(item.id)}>{item.label}</button>)}</nav>
      <div className={`content ${hasWorkspace ? "workspace-open" : ""}`}>
        <div className="workspace-grid">
          <section className="chat-card" aria-labelledby="chat-title">
            <div className="card-heading"><div><span className="eyebrow">YOUR SPACE TO THINK AND DO</span><h1 id="chat-title">Conversation</h1></div><span className="chat-heading-icon" aria-hidden="true">✧</span></div>
            <div className="chat-body" aria-live="polite" aria-relevant="additions text">
              {messages.length === 0 ? <div className="empty-state"><div className="empty-icon" aria-hidden="true">✦</div><p className="eyebrow">YOUR PERSONAL ASSISTANT</p><h2>What can I help you with?</h2><p>Ask anything, or bring your email, schedule and places into the conversation.</p><div className="suggestions"><button type="button" onClick={() => setMessage("Check my last 5 emails")}>Check my email <span>↗</span></button><button type="button" onClick={() => setMessage("Find coffee shops in Karachi")}>Find a place <span>↗</span></button></div></div> : <div className="messages">{messages.map((item, index) => <article className={`message ${item.role}`} key={index}><span>{item.role === "you" ? "YOU" : "IGRIS"}</span><p>{item.text}</p>{item.authorizationActions && item.authorizationActions.length > 0 && <div className="chat-actions">{item.authorizationActions.map((action) => <button type="button" key={action.integration} onClick={() => connectGoogle(action, messages[index - 1]?.text || "")}>{action.label}</button>)}</div>}{item.locationRequest && index === messages.length - 1 && <div className="location-choice"><p>Choose a location for this search. Igris does not access it automatically.</p><div className="chat-actions"><button type="button" onClick={useBrowserLocation} disabled={sending}>Use my location</button></div><label htmlFor="manual-location">Or enter a city or neighborhood</label><div className="manual-location"><input id="manual-location" value={manualLocation} maxLength={160} placeholder="e.g. Gulshan-e-Iqbal, Karachi" onChange={(event) => setManualLocation(event.target.value)} disabled={sending} /><button type="button" onClick={useManualLocation} disabled={sending || !manualLocation.trim()}>Search</button></div></div>}{item.places && <button className="result-link" type="button" onClick={() => { setPlaceResult(item.places || null); if (item.placeSelectionToken) { const id = item.places?.selected_place_id || item.places?.search.places[0]?.place_id; if (id) setSelectedPlace({ id, token: item.placeSelectionToken }); } setWorkspace("places"); }}>⌖ View places on map <span>↗</span></button>}</article>)}{sending && <p className="working" role="status"><span aria-hidden="true">✦</span> Igris is working on it…</p>}</div>}
            </div>
            <form className="composer" onSubmit={send}><label htmlFor="message">Message Igris</label><div className="composer-row"><textarea id="message" rows={2} maxLength={4000} placeholder="Ask Igris anything…" value={message} onChange={(event) => setMessage(event.target.value)} disabled={sending} /><button type="submit" disabled={sending || !message.trim()}>{sending ? "Working…" : "Send"}<span aria-hidden="true"> ↗</span></button></div><div className="composer-footer"><span>Read-only tools · Your conversation stays in this session</span><span>{message.length}/4000</span></div>{authorizationNotice && <p className="places-notice" role="status">{authorizationNotice}</p>}{error && <p className="error" role="alert">{error}</p>}</form>
          </section>
          {hasWorkspace && <section className="context-workspace" aria-label={`${activeLabel} workspace`}>
            {workspace === "email" && emailResult ? <EmailWorkspace result={emailResult} selectedId={selectedEmailId} onBack={() => setWorkspace("conversation")} onSearch={(query) => void sendMessage(`Search my emails for ${query}`)} onSelect={(id) => { setSelectedEmailId(id); const item = emailResult.messages.find((entry) => entry.message_id === id); const token = emailTokens[id]; if (item && item.body_text === null && token && !sending) void sendMessage("Open this email", { emailSelection: { id, token } }); }} /> :
            workspace === "places" ? <><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><PlacesExplorer result={placeResult} selectedPlaceId={selectedPlace?.id} onSelectPlace={(id) => { if (execution?.place_selection_token) setSelectedPlace({ id, token: execution.place_selection_token }); }} onSearch={(query) => void sendMessage(query)} /></> :
            workspace === "activity" ? <><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><div className="workspace-intro"><span className="eyebrow">THIS SESSION</span><h2>Recent activity</h2><p>Review the latest verified task activity from this conversation.</p></div><ExecutionDetails execution={execution} progress={execution?.progress ?? null} />{!execution?.progress && !execution?.tools?.length && <p className="workspace-note">There is no task activity to show yet.</p>}</> :
            <div className="workspace-intro"><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><span className="eyebrow">YOUR WORKSPACE</span><h2>{activeLabel}</h2><p>{workspace === "email" ? "Ask Igris to check your email to see verified messages here." : workspace === "calendar" ? "Ask Igris about upcoming events or your availability in the conversation." : workspace === "documents" ? "Ask Igris to find or read a connected Google document in the conversation." : "Integrations connect when a request needs them. Data stays in this local session."}</p><button type="button" className="workspace-action" onClick={() => setWorkspace("conversation")}>Go to conversation ↗</button></div>}
          </section>}
        </div>
      </div>
    </main>
  </div>;
}

function ExecutionDetails({ execution, progress }: { execution: ChatResponse | null; progress: SupervisorProgressData | null }) {
  const hasToolActivity = Boolean(execution?.tools?.length || execution?.evidence?.length);
  return <>{progress && <SupervisorProgress progress={progress} />}{execution && hasToolActivity && <section className="progress-card" aria-label="Execution details"><div className="progress-heading"><div><span className="eyebrow">EXECUTION</span><h2>{execution.status.replaceAll("_", " ")}</h2></div></div>{execution.tools && execution.tools.length > 0 && <p className="progress-detail">Tools: {execution.tools.map((tool) => `${tool.tool_name} (${tool.status})`).join(", ")}</p>}{execution.evidence && execution.evidence.length > 0 && <p className="progress-detail">Checked evidence: {execution.evidence.map((item) => item.source_type).join(", ")}.</p>}{execution.error && <p className="todo-blocker" role="status">{execution.error.message}</p>}</section>}</>;
}
