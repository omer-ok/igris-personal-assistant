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
import type { Place, PlaceMapResponse } from "../lib/places";
import type { EmailWorkspaceResult } from "../lib/email";
import { chatFailureNotice } from "../lib/chat-errors";
import { healthRetryDelay, isLocalAuthenticationFailure } from "../lib/connection";
import { emailListConfirmation, workspaceForResponse } from "../lib/context-workspace";
import { readOAuthReturn, rememberPendingRequest } from "../lib/oauth-callback";
import { SupervisorProgress } from "./supervisor-progress";
import { PlacesExplorer } from "./places-explorer";
import { EmailWorkspace } from "./email-workspace";
import { consumeChatStream, type ActivityEvent } from "../lib/activity-stream";
import { ActivityTimeline } from "./activity-timeline";
import { LocationError, locationFailureMessage, needsDeviceLocation, refersToSelectedPlace, requestDeviceLocation } from "../lib/location";

type Connection = "checking" | "connected" | "offline" | "auth";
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
  const [activity, setActivity] = useState<ActivityEvent[]>([]);
  const [error, setError] = useState("");
  const [execution, setExecution] = useState<ChatResponse | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [pendingLocationMessage, setPendingLocationMessage] = useState<string | null>(null);
  const [manualLocation, setManualLocation] = useState("");
  const [authorizationNotice, setAuthorizationNotice] = useState("");
  const [selectedPlace, setSelectedPlace] = useState<{ id: string; token: string } | null>(null);
  const [workspace, setWorkspace] = useState<Workspace>("conversation");
  const [placeResult, setPlaceResult] = useState<PlaceMapResponse | null>(null);
  const [placeAnchor, setPlaceAnchor] = useState<Place | null>(null);
  const [currentLocation, setCurrentLocation] = useState<ChatLocation | null>(null);
  const [locating, setLocating] = useState(false);
  const [emailResult, setEmailResult] = useState<EmailWorkspaceResult | null>(null);
  const [emailTokens, setEmailTokens] = useState<Record<string, string>>({});
  const [selectedEmailId, setSelectedEmailId] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const retryHealth = useRef<() => void>(() => {});

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let attempts = 0;
    let checking = false;
    async function checkHealth() {
      if (checking || controller.signal.aborted) return;
      checking = true;
      try {
        const response = await fetch("/api/v1/health", { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(6000)]), cache: "no-store" });
        const data: unknown = await response.json();
        if (!response.ok && isLocalAuthenticationFailure(data)) {
          setConnection("auth");
          timer = setTimeout(checkHealth, 30_000);
          return;
        }
        if (!response.ok || !isHealthResponse(data)) throw new Error("Invalid health response");
        attempts = 0;
        setConnection("connected");
        // A low-frequency authenticated check detects an idle backend restart;
        // no request or provider work is triggered by this heartbeat.
        timer = setTimeout(checkHealth, 30_000);
      } catch {
        if (!controller.signal.aborted) {
          setConnection(attempts < 4 ? "checking" : "offline");
          timer = setTimeout(checkHealth, healthRetryDelay(attempts));
          attempts = Math.min(attempts + 1, 5);
        }
      } finally {
        checking = false;
      }
    }
    const reconnect = () => { if (timer) clearTimeout(timer); setConnection("checking"); void checkHealth(); };
    retryHealth.current = reconnect;
    window.addEventListener("online", reconnect);
    window.addEventListener("focus", reconnect);
    void checkHealth();
    return () => { controller.abort(); if (timer) clearTimeout(timer); window.removeEventListener("online", reconnect); window.removeEventListener("focus", reconnect); request.current?.abort(); };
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

  async function sendMessage(text: string, options: { location?: ChatLocation; locationHint?: string; forceDeviceLocation?: boolean; emailSelection?: { id: string; token: string } } = {}) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    const selectedPlaceRecord = selectedPlace
      ? placeResult?.search.places.find((place) => place.place_id === selectedPlace.id) ?? null
      : null;
    const includePlaceSelection = Boolean(selectedPlace && refersToSelectedPlace(trimmed, selectedPlaceRecord?.display_name?.text));
    const contextualEmailSelection = options.emailSelection || (
      selectedEmailId && emailTokens[selectedEmailId] &&
      /\b(this|that|selected|sender|previous)\b/i.test(trimmed) &&
      /\b(email|message|sender|summari[sz]e|important|action)\b/i.test(trimmed)
        ? { id: selectedEmailId, token: emailTokens[selectedEmailId] }
        : null
    );
    const controller = new AbortController();
    request.current = controller;
    setSending(true);
    setActivity([]);
    setError("");
    try {
      let actualLocation = options.location;
      if (!actualLocation && !options.locationHint && (options.forceDeviceLocation || needsDeviceLocation(trimmed))) {
        setLocating(true);
        try {
          // The explicit nearby request is the user gesture; the browser itself
          // presents its native permission prompt when required.
          actualLocation = await requestDeviceLocation(navigator.geolocation, controller.signal);
        } finally {
          setLocating(false);
        }
      }
      const response = await fetch("/api/v1/chat/stream", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          ...(conversationId ? { conversation_id: conversationId } : {}),
          ...(messages.length > 0 ? { history: messages.slice(-6).map((item) => ({ role: item.role === "you" ? "user" : "assistant", content: item.text.slice(0, 1000) })) } : {}),
          ...(actualLocation ? { location: actualLocation } : {}),
          ...(options.locationHint ? { location_hint: options.locationHint } : {}),
          ...(includePlaceSelection && selectedPlace
            ? { selected_place_id: selectedPlace.id, place_selection_token: selectedPlace.token }
            : {}),
          ...(contextualEmailSelection
            ? { selected_email_id: contextualEmailSelection.id, email_selection_token: contextualEmailSelection.token }
            : {}),
        }), signal: controller.signal,
      });
      if (!response.ok) {
        const data: unknown = await response.json();
        if (!controller.signal.aborted) { setError(chatFailureNotice(data)); retryHealth.current(); }
        return;
      }
      const data = await consumeChatStream(response, (event) => setActivity((current) => [...current, event]));
      if (!isChatResponse(data)) throw new Error("Invalid chat response");
      const isEmailList = data.status === "completed" && Boolean(data.email && data.email_selection_token) && !contextualEmailSelection;
      setMessages((current) => [...current,
        { role: "you", text: trimmed },
        {
          role: "igris",
          text: isEmailList ? emailListConfirmation(data.email!.messages.length) : data.status === "needs_revision" && /revision limit/i.test(data.message) ? "I couldn’t verify a complete result this time. Try narrowing your request or providing a location." : data.message,
          authorizationActions: data.authorization_actions,
          locationRequest: Boolean(data.location_request),
          places: data.places,
          placeSelectionToken: data.place_selection_token,
        },
      ]);
      setExecution(data);
      setConversationId(data.conversation_id);
      const contextualWorkspace = workspaceForResponse(data);
      if (data.status === "completed" && data.places) {
        const id = data.places.selected_place_id || data.places.search.places[0]?.place_id;
        setSelectedPlace(id && data.place_selection_token ? { id, token: data.place_selection_token } : null);
        setPlaceAnchor(includePlaceSelection && selectedPlaceRecord?.location ? selectedPlaceRecord : null);
        setCurrentLocation(actualLocation ?? null);
        setPlaceResult(data.places);
      }
      if (data.status === "completed" && data.email && data.email_selection_token) {
        const token = data.email_selection_token;
        setEmailTokens((current) => ({ ...current, ...Object.fromEntries(data.email!.messages.map((item) => [item.message_id, token])) }));
        setEmailResult((current) => {
          if (!contextualEmailSelection || !current) return data.email!;
          const updated = new Map(data.email!.messages.map((item) => [item.message_id, item]));
          return { ...current, messages: current.messages.map((item) => updated.get(item.message_id) ?? item) };
        });
        setSelectedEmailId((current) => contextualEmailSelection?.id ?? current ?? data.email!.messages[0]?.message_id ?? null);
      }
      if (contextualWorkspace || (data.status === "completed" && data.places && data.places.search.places.length === 0)) setWorkspace(contextualWorkspace || "places");
      setPendingLocationMessage(data.location_request ? trimmed : null);
      setMessage("");
      setConnection("connected");
    } catch (failure) {
      if (failure instanceof LocationError && failure.reason !== "cancelled") {
        setWorkspace("conversation");
        setPendingLocationMessage(trimmed);
        setMessages((current) => [...current, { role: "you", text: trimmed }, { role: "igris", text: locationFailureMessage(failure.reason), locationRequest: true }]);
        setMessage("");
      }
      else if (controller.signal.aborted) setError("The request was cancelled. Any operation already completed cannot be undone automatically.");
      else { setError("The request was interrupted. Check the connection and retry when ready."); retryHealth.current(); }
    } finally {
      setSending(false);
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
    if (!pendingLocationMessage) {
      setError("Location is unavailable in this browser. Enter a city or neighborhood instead.");
      return;
    }
    void sendMessage(pendingLocationMessage, { forceDeviceLocation: true });
  }

  function useManualLocation() {
    if (!pendingLocationMessage || !manualLocation.trim()) return;
    void sendMessage(pendingLocationMessage, { locationHint: manualLocation.trim() });
  }

  const statusText = connection === "checking" ? "Connecting" : connection === "connected" ? "Connected" : connection === "auth" ? "Local authentication required" : "Offline";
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
        {locating && <p className="places-notice" role="status">Requesting location permission and finding your current location…</p>}
        <ActivityTimeline events={activity} running={sending} onCancel={() => request.current?.abort()} />
        {hasWorkspace && error && <p className="error" role="alert">{error}</p>}
        {sending && activity.length === 0 && <button type="button" className="workspace-back" onClick={() => request.current?.abort()}>Cancel request</button>}
        <div className="workspace-grid">
          <section className="chat-card" aria-labelledby="chat-title">
            <div className="card-heading"><div><span className="eyebrow">YOUR SPACE TO THINK AND DO</span><h1 id="chat-title">Conversation</h1></div><span className="chat-heading-icon" aria-hidden="true">✧</span></div>
            <div className="chat-body" aria-live="polite" aria-relevant="additions text">
              {messages.length === 0 ? <div className="empty-state"><div className="empty-icon" aria-hidden="true">✦</div><p className="eyebrow">YOUR PERSONAL ASSISTANT</p><h2>What can I help you with?</h2><p>Ask anything, or bring your email, schedule and places into the conversation.</p><div className="suggestions"><button type="button" onClick={() => setMessage("Check my last 5 emails")}>Check my email <span>↗</span></button><button type="button" onClick={() => setMessage("Find coffee shops in Karachi")}>Find a place <span>↗</span></button></div></div> : <div className="messages">{messages.map((item, index) => <article className={`message ${item.role}`} key={index}><span>{item.role === "you" ? "YOU" : "IGRIS"}</span><p>{item.text}</p>{item.authorizationActions && item.authorizationActions.length > 0 && <div className="chat-actions">{item.authorizationActions.map((action) => <button type="button" key={action.integration} onClick={() => connectGoogle(action, messages[index - 1]?.text || "")}>{action.label}</button>)}</div>}{item.locationRequest && index === messages.length - 1 && <div className="location-choice"><p>Retry your device location or enter a city or neighborhood.</p><div className="chat-actions"><button type="button" onClick={useBrowserLocation} disabled={sending}>Use my location</button></div><label htmlFor="manual-location">Or enter a city or neighborhood</label><div className="manual-location"><input id="manual-location" value={manualLocation} maxLength={160} placeholder="e.g. Gulshan-e-Iqbal, Karachi" onChange={(event) => setManualLocation(event.target.value)} disabled={sending} /><button type="button" onClick={useManualLocation} disabled={sending || !manualLocation.trim()}>Search</button></div></div>}{item.places && <button className="result-link" type="button" onClick={() => { setPlaceResult(item.places || null); setPlaceAnchor(null); setCurrentLocation(null); if (item.placeSelectionToken) { const id = item.places?.selected_place_id || item.places?.search.places[0]?.place_id; if (id) setSelectedPlace({ id, token: item.placeSelectionToken }); } setWorkspace("places"); }}>⌖ View places on map <span>↗</span></button>}</article>)}{sending && <p className="working" role="status"><span aria-hidden="true">✦</span> Igris is working on it…</p>}</div>}
            </div>
            <form className="composer" onSubmit={send}><label htmlFor="message">Message Igris</label><div className="composer-row"><textarea id="message" rows={2} maxLength={4000} placeholder="Ask Igris anything…" value={message} onChange={(event) => setMessage(event.target.value)} disabled={sending} /><button type="submit" disabled={sending || !message.trim()}>{sending ? "Working…" : "Send"}<span aria-hidden="true"> ↗</span></button></div><div className="composer-footer"><span>Read-only tools · Your conversation stays in this session</span><span>{message.length}/4000</span></div>{authorizationNotice && <p className="places-notice" role="status">{authorizationNotice}</p>}{error && <p className="error" role="alert">{error}</p>}</form>
          </section>
          {hasWorkspace && <section className="context-workspace" aria-label={`${activeLabel} workspace`}>
            {workspace === "email" && emailResult ? <EmailWorkspace result={emailResult} selectedId={selectedEmailId} onBack={() => setWorkspace("conversation")} onSearch={(query) => void sendMessage(`Search my emails for ${query}`)} onSelect={(id) => { setSelectedEmailId(id); const item = emailResult.messages.find((entry) => entry.message_id === id); const token = emailTokens[id]; if (item && item.body_text === null && token && !sending) void sendMessage("Open this email", { emailSelection: { id, token } }); }} /> :
            workspace === "places" ? <><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><PlacesExplorer result={placeResult} selectedPlaceId={selectedPlace?.id} anchor={placeAnchor} currentLocation={currentLocation} onSelectPlace={(id) => { if (selectedPlace?.token) setSelectedPlace({ id, token: selectedPlace.token }); }} onSearch={(query) => void sendMessage(query)} /></> :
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
