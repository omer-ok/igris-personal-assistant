"use client";

import { useEffect, useEffectEvent, useRef, useState, type FormEvent } from "react";
import {
  isChatResponse,
  isHealthResponse,
  type ChatAuthorizationAction,
  type ChatRequest,
  type ChatLocation,
  type ChatLocationContext,
  type ChatResponse,
} from "../lib/contracts";
import type { PlaceMapResponse, PlaceDetailsResponse, PlaceHoursResponse, PlacePhotosResponse } from "../lib/places";
import type { EmailWorkspaceResult } from "../lib/email";
import { chatFailureNotice } from "../lib/chat-errors";
import { healthRetryDelay, isLocalAuthenticationFailure } from "../lib/connection";
import { clearGmailResume, rememberGmailResume, takeGmailResume } from "../lib/gmail-resume";
import { readOAuthReturn, rememberPendingRequest } from "../lib/oauth-callback";
import { PlacesExplorer } from "./places-explorer";
import { EmailResults } from "./email-results";
import { consumeChatStream, type ActivityEvent } from "../lib/activity-stream";
import { ActivityTimeline } from "./activity-timeline";
import { LocationError, locationFailureMessage, locationPermission, explicitPlaceLocation, needsDeviceLocation, refersToSelectedPlace, requestDeviceLocation, shouldRefreshStaleLocation } from "../lib/location";
import { forgetLocationCapability, readLocationCapability, rememberLocationCapability } from "../lib/location-session";

type Connection = "checking" | "connected" | "offline" | "auth";
type Workspace = "conversation" | "calendar" | "documents" | "activity" | "settings";
type Message = {
  role: "you" | "igris";
  text: string;
  authorizationActions?: ChatAuthorizationAction[];
  pendingGmailRequest?: ChatRequest;
  locationRequest?: boolean;
  email?: EmailWorkspaceResult | null;
  places?: PlaceMapResponse | null;
  placeDetails?: PlaceDetailsResponse | null;
  placeHours?: PlaceHoursResponse | null;
  placePhotos?: PlacePhotosResponse | null;
  placeSelectionToken?: string | null;
  locationContext?: ChatLocationContext | null;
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
  const [gmailDisconnecting, setGmailDisconnecting] = useState(false);
  const [gmailConnectionNotice, setGmailConnectionNotice] = useState("");
  const [selectedPlace, setSelectedPlace] = useState<{ id: string; token: string } | null>(null);
  const [workspace, setWorkspace] = useState<Workspace>("conversation");
  const [placeResult, setPlaceResult] = useState<PlaceMapResponse | null>(null);
  const [locationCapabilityToken, setLocationCapabilityToken] = useState<string | null>(null);
  const [lastPlaceRequest, setLastPlaceRequest] = useState<string | null>(null);
  const [locating, setLocating] = useState(false);
  const [locationActivity, setLocationActivity] = useState("");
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
    try {
      const saved = readLocationCapability(window.sessionStorage);
      if (saved) {
        setConversationId(saved.conversationId);
        setLocationCapabilityToken(saved.token);
      }
    } catch { /* Session storage can be unavailable. */ }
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
      const search = window.location.search;
      let gmailResume: { id: string; message: string } | null = null;
      try { if (storage) gmailResume = takeGmailResume(storage, search); } catch { /* Server still expires the pending entry. */ }
      const result = readOAuthReturn(search, storage);
      if (!result) return;
      if (result.pending) setMessage(result.pending);
      setAuthorizationNotice(result.notice);
      window.history.replaceState({}, "", window.location.pathname);
      if (gmailResume) { setAuthorizationNotice("Verifying Gmail access and resuming your request…"); resumeGmail(gmailResume); }
    }, 0);
    return () => window.clearTimeout(restore);
  }, []);

  async function sendMessage(text: string, options: { resumeId?: string; location?: ChatLocation; locationHint?: string; forceDeviceLocation?: boolean; placeSelection?: { id: string; token: string }; emailSelection?: { id: string; token: string } } = {}) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    const activePlaceSelection = options.placeSelection || selectedPlace;
    const selectedPlaceRecord = activePlaceSelection
      ? placeResult?.search.places.find((place) => place.place_id === activePlaceSelection.id) ?? null
      : null;
    const includePlaceSelection = Boolean(activePlaceSelection && (options.placeSelection || refersToSelectedPlace(trimmed, selectedPlaceRecord?.display_name?.text)));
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
      let activeLocationToken = locationCapabilityToken;
      if (!actualLocation && !options.locationHint && (options.forceDeviceLocation || (needsDeviceLocation(trimmed) && !includePlaceSelection))) {
        setLocating(true);
        setLocationActivity("Checking location permission…");
        try {
          const permission = await locationPermission(navigator.permissions, Boolean(navigator.geolocation));
          if (controller.signal.aborted) throw new LocationError("cancelled");
          if (permission === "denied" || permission === "unsupported") throw new LocationError(permission);
          if (permission === "prompt" && !options.forceDeviceLocation) {
            setPendingLocationMessage(trimmed);
            setMessages(current => [...current, { role: "you", text: trimmed }, { role: "igris", text: "To find places near you, Igris needs access to your precise location. Your location will be used to search nearby places.", locationRequest: true }]);
            setMessage("");
            return;
          }
          setLocationActivity("Requesting your precise location…");
          actualLocation = await requestDeviceLocation(navigator.geolocation, controller.signal);
        } finally { setLocating(false); setLocationActivity(""); }
      }
      let data: ChatResponse | null = null;
      let sentRequest: ChatRequest | undefined;
      for (let attempt = 0; attempt < 2; attempt += 1) {
        sentRequest = {
          message: trimmed,
          ...(conversationId ? { conversation_id: conversationId } : {}),
          ...(messages.length > 0 ? { history: messages.slice(-6).map((item) => ({ role: item.role === "you" ? "user" as const : "assistant" as const, content: item.text.slice(0, 1000) })) } : {}),
          ...(contextualEmailSelection ? { selected_email_id: contextualEmailSelection.id, email_selection_token: contextualEmailSelection.token } : {}),
        };
        const response = await fetch(options.resumeId ? "/api/v1/integrations/google/gmail/resume" : "/api/v1/chat/stream", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(options.resumeId ? { resume_id: options.resumeId } : {
            message: trimmed,
            ...(conversationId ? { conversation_id: conversationId } : {}),
            ...(messages.length > 0 ? { history: messages.slice(-6).map((item) => ({ role: item.role === "you" ? "user" : "assistant", content: item.text.slice(0, 1000) })) } : {}),
            ...(actualLocation ? { location: actualLocation } : {}),
            ...(activeLocationToken && conversationId && !explicitPlaceLocation(trimmed) ? { location_capability_token: activeLocationToken } : {}),
            ...(options.locationHint ? { location_hint: options.locationHint } : {}),
            ...(includePlaceSelection && activePlaceSelection
              ? { selected_place_id: activePlaceSelection.id, place_selection_token: activePlaceSelection.token }
              : {}),
            ...(contextualEmailSelection
              ? { selected_email_id: contextualEmailSelection.id, email_selection_token: contextualEmailSelection.token }
              : {}),
          }), signal: controller.signal,
        });
        if (!response.ok) {
          const failure: unknown = await response.json();
          if (options.resumeId) setAuthorizationNotice("The Gmail request could not resume. Review the original request and retry.");
          if (!controller.signal.aborted) { setError(chatFailureNotice(failure)); retryHealth.current(); }
          return;
        }
        const candidate = await consumeChatStream(response, (event) => setActivity((current) => [...current, event]));
        if (!isChatResponse(candidate)) throw new Error("Invalid chat response");
        if (shouldRefreshStaleLocation({
          message: trimmed,
          errorCode: candidate.error?.code,
          hasCapability: Boolean(activeLocationToken),
          hasLocation: Boolean(actualLocation),
          hasLocationHint: Boolean(options.locationHint),
          alreadyRetried: attempt > 0,
        })) {
          activeLocationToken = null;
          setLocationCapabilityToken(null);
          setActivity([]);
          try { forgetLocationCapability(window.sessionStorage); } catch { /* Storage access can be denied. */ }
          setLocating(true);
          try {
            const permission = await locationPermission(navigator.permissions, Boolean(navigator.geolocation));
            if (permission !== "granted") throw new LocationError(permission === "denied" ? "denied" : "unavailable");
            actualLocation = await requestDeviceLocation(navigator.geolocation, controller.signal);
          } finally {
            setLocating(false);
          }
          continue;
        }
        data = candidate;
        break;
      }
      if (data === null) throw new Error("No chat result");
      if (options.resumeId) setAuthorizationNotice(data.authorization_actions?.length ? "Gmail needs to be reconnected." : data.status === "completed" ? "Gmail connected. Your request resumed successfully." : "Your request resumed but could not complete. Review the result below.");
      setMessages((current) => [...current,
        { role: "you", text: trimmed },
        {
          role: "igris",
          text: data.message,
          email: data.status === "completed" ? data.email : null,
          authorizationActions: data.authorization_actions,
          pendingGmailRequest: data.authorization_actions?.some((action) => action.integration === "gmail") ? sentRequest : undefined,
          locationRequest: Boolean(data.location_request),
          places: data.status === "completed" ? data.places : null,
          placeDetails: data.place_details,
          placeHours: data.place_hours,
          placePhotos: data.place_photos,
          placeSelectionToken: data.place_selection_token,
          locationContext: data.location_context,
        },
      ]);
      setExecution(data);
      setConversationId(data.conversation_id);
      if (data.location_capability_token) {
        setLocationCapabilityToken(data.location_capability_token);
        try { rememberLocationCapability(window.sessionStorage, { conversationId: data.conversation_id, token: data.location_capability_token }); } catch { /* Storage access can be denied. */ }
      } else if (data.error?.code === "LOCATION_SESSION_INVALID") {
        setLocationCapabilityToken(null);
        try { forgetLocationCapability(window.sessionStorage); } catch { /* Storage access can be denied. */ }
      }
      if (data.status === "completed" && data.places) {
        const id = data.places.selected_place_id || data.places.search.places[0]?.place_id;
        setSelectedPlace(id && data.place_selection_token ? { id, token: data.place_selection_token } : null);
        setLastPlaceRequest(trimmed);
        setPlaceResult(data.places);
      }
      if (data.status === "completed" && data.email && data.email_selection_token) {
        const token = data.email_selection_token;
        setEmailTokens((current) => ({ ...current, ...Object.fromEntries(data.email!.messages.map((item) => [item.message_id, token])) }));
        setSelectedEmailId((current) => contextualEmailSelection?.id ?? current ?? data.email!.messages[0]?.message_id ?? null);
      }
      if (data.places) setWorkspace("conversation");
      setPendingLocationMessage(data.location_request ? trimmed : null);
      setMessage(options.resumeId && data.status !== "completed" ? trimmed : "");
      setConnection("connected");
    } catch (failure) {
      if (options.resumeId) setAuthorizationNotice("The Gmail request did not finish. Review the original request before retrying.");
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

  const resumeGmail = useEffectEvent((pending: { id: string; message: string }) => {
    void sendMessage(pending.message, { resumeId: pending.id });
  });

  function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage(message);
  }

  async function disconnectGmail() {
    if (gmailDisconnecting || sending) return;
    setGmailDisconnecting(true);
    setGmailConnectionNotice("Removing the saved Gmail connection…");
    try {
      const response = await fetch("/api/v1/integrations/google/gmail/disconnect", { method: "POST" });
      const value: unknown = await response.json();
      if (!response.ok || typeof value !== "object" || value === null || !("status" in value) || value.status !== "disconnected") throw new Error("Disconnect failed");
      try { clearGmailResume(window.sessionStorage); } catch { /* Server pending state is cleared independently. */ }
      setEmailTokens({});
      setSelectedEmailId(null);
      setMessages((current) => current.map((item) => ({ ...item, email: null, pendingGmailRequest: undefined })));
      setGmailConnectionNotice("Gmail disconnected. Its saved Keychain credential was removed. Ask for email to connect again.");
    } catch {
      setGmailConnectionNotice("Gmail disconnect could not be confirmed. Unlock macOS Keychain, use the original browser session, and retry.");
    } finally {
      setGmailDisconnecting(false);
    }
  }

  async function connectGoogle(action: ChatAuthorizationAction, sourceMessage: string, pendingRequest?: ChatRequest) {
    let saved = false;
    try { saved = rememberPendingRequest(window.sessionStorage, sourceMessage); } catch { /* Storage access can be denied. */ }
    if (!saved) {
      setMessage(sourceMessage);
      setError("Could not preserve your request in this browser. Enable session storage and try connecting again.");
      return;
    }
    if (action.integration === "gmail") {
      try {
        const response = await fetch("/api/v1/integrations/google/gmail/pending", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(pendingRequest ?? { message: sourceMessage, ...(conversationId ? { conversation_id: conversationId } : {}) }),
        });
        const pending = await response.json();
        if (!response.ok) throw new Error("Could not prepare Gmail connection");
        rememberGmailResume(window.sessionStorage, pending.resume_id, sourceMessage);
      } catch {
        setError("Could not preserve the Gmail request securely. Please retry connecting.");
        return;
      }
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

  function refreshBrowserLocation() {
    void sendMessage(lastPlaceRequest || "Find restaurants near me", { forceDeviceLocation: true });
  }

  async function forgetCurrentLocation() {
    if (!locationCapabilityToken || !conversationId) {
      setSelectedPlace(null);
      return;
    }
    try {
      const response = await fetch("/api/v1/location/revoke", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId, location_capability_token: locationCapabilityToken }),
      });
      const result: unknown = await response.json();
      if (!response.ok || typeof result !== "object" || result === null || typeof (result as { revoked?: unknown }).revoked !== "boolean") throw new Error("Invalid revocation response");
      setLocationCapabilityToken(null);
      setSelectedPlace(null);
      setPlaceResult(null);
      setMessages(current => current.map(item => ({ ...item, locationContext: null, placeSelectionToken: null })));
      try { forgetLocationCapability(window.sessionStorage); } catch { /* Storage access can be denied. */ }
    } catch {
      setError("Igris could not forget the saved location on the backend. Check the connection and try again.");
    }
  }

  async function downloadEmailAttachment(messageId: string, attachmentId: string, filename: string) {
    const token = emailTokens[messageId];
    if (!token || !conversationId) {
      setError("This attachment is no longer authorized. Retrieve the email again and retry.");
      return;
    }
    try {
      const response = await fetch("/api/v1/email/attachment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId, email_selection_token: token, message_id: messageId, attachment_id: attachmentId }),
      });
      if (!response.ok) throw new Error("Attachment download failed");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename.replace(/[\\/:*?"<>|\u0000-\u001f]/g, "_").slice(0, 120) || "gmail-attachment";
      link.rel = "noopener";
      link.click();
      URL.revokeObjectURL(url);
    } catch {
      setError("The attachment could not be downloaded. Retrieve the email again or reconnect Gmail and retry.");
    }
  }

  const statusText = connection === "checking" ? "Connecting" : connection === "connected" ? "Connected" : connection === "auth" ? "Local authentication required" : "Offline";
  const nav: { id: Workspace; label: string; icon: string }[] = [
    { id: "conversation", label: "Conversations", icon: "◌" },
    { id: "calendar", label: "Calendar", icon: "▦" }, { id: "documents", label: "Documents", icon: "▤" },
    { id: "activity", label: "Recent activity", icon: "◷" },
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
        {locating && <p className="places-notice" role="status">{locationActivity || "Requesting your location…"}</p>}
        {hasWorkspace && error && <p className="error" role="alert">{error}</p>}
        {sending && activity.length === 0 && <button type="button" className="workspace-back" onClick={() => request.current?.abort()}>Cancel request</button>}
        <div className="workspace-grid">
          <section className="chat-card" aria-labelledby="chat-title">
            <div className="card-heading"><div><span className="eyebrow">YOUR SPACE TO THINK AND DO</span><h1 id="chat-title">Conversation</h1></div><span className="chat-heading-icon" aria-hidden="true">✧</span></div>
            <div className="chat-body" aria-live="polite" aria-relevant="additions text">
              {messages.length === 0 ? <div className="empty-state"><div className="empty-icon" aria-hidden="true">✦</div><p className="eyebrow">YOUR PERSONAL ASSISTANT</p><h2>What can I help you with?</h2><p>Ask anything, or bring your email, schedule and places into the conversation.</p><div className="suggestions"><button type="button" onClick={() => setMessage("Check my last 5 emails")}>Check my email <span>↗</span></button><button type="button" onClick={() => setMessage("Find coffee shops in Karachi")}>Find a place <span>↗</span></button></div></div> : <div className="messages">{messages.map((item, index) => <article className={`message ${item.role}`} key={index}><span>{item.role === "you" ? "YOU" : "IGRIS"}</span><p>{item.text}</p>{item.email && <EmailResults result={item.email} onMore={messages.slice(index + 1).some((later) => later.email) ? undefined : () => void sendMessage("Show more emails")} onThread={(id) => { const token = emailTokens[id]; if (token) void sendMessage("Read this email conversation thread", { emailSelection: { id, token } }); }} onSelect={setSelectedEmailId} onDownload={(id, attachmentId, filename) => void downloadEmailAttachment(id, attachmentId, filename)} />}{item.authorizationActions && item.authorizationActions.length > 0 && <div className="chat-actions">{item.authorizationActions.map((action) => <button type="button" key={action.integration} onClick={() => connectGoogle(action, messages[index - 1]?.text || "", item.pendingGmailRequest)}>{action.label}</button>)}</div>}{item.locationRequest && index === messages.length - 1 && <div className="location-choice"><p>Share a neighbourhood or location instead if you prefer.</p><div className="chat-actions"><button type="button" onClick={useBrowserLocation} disabled={sending}>Share precise location</button></div><label htmlFor="manual-location">Or enter a city or neighborhood</label><div className="manual-location"><input id="manual-location" value={manualLocation} maxLength={160} placeholder="e.g. Gulshan-e-Iqbal, Karachi" onChange={(event) => setManualLocation(event.target.value)} disabled={sending} /><button type="button" onClick={useManualLocation} disabled={sending || !manualLocation.trim()}>Search</button></div></div>}{item.places && <PlacesExplorer embedded result={item.places} details={item.placeDetails} hours={item.placeHours} photos={item.placePhotos} currentLocation={item.locationContext?.coordinate} originSource={item.locationContext?.source} onSelectPlace={(id) => { if (item.placeSelectionToken) { setSelectedPlace({ id, token: item.placeSelectionToken }); setPlaceResult(item.places || null); } }} onAction={item.placeSelectionToken ? (action, id) => { void sendMessage(action, { placeSelection: { id, token: item.placeSelectionToken! } }); } : undefined} busy={sending} />}</article>)}{sending && <p className="working" role="status"><span aria-hidden="true">✦</span> Igris is working on it…</p>}</div>}
            </div>
            <ActivityTimeline events={activity} running={sending} onCancel={() => request.current?.abort()} />
            <form className="composer" onSubmit={send}><label htmlFor="message">Message Igris</label><div className="composer-row"><textarea id="message" rows={2} maxLength={4000} placeholder="Ask Igris anything…" value={message} onChange={(event) => setMessage(event.target.value)} disabled={sending} /><button type="submit" disabled={sending || !message.trim()}>{sending ? "Working…" : "Send"}<span aria-hidden="true"> ↗</span></button></div><div className="composer-footer"><span>Read-only tools · Your conversation stays in this session</span><span>{message.length}/4000</span></div>{authorizationNotice && <p className="places-notice" role="status">{authorizationNotice}</p>}{error && <p className="error" role="alert">{error}</p>}</form>
          </section>
          {hasWorkspace && <section className="context-workspace" aria-label={`${activeLabel} workspace`}>
            {workspace === "activity" ? <><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><div className="workspace-intro"><span className="eyebrow">THIS SESSION</span><h2>Recent activity</h2><p>Review the latest verified task activity from this conversation.</p></div><ExecutionDetails execution={execution} />{!execution?.progress && !execution?.tools?.length && <p className="workspace-note">There is no task activity to show yet.</p>}</> :
            workspace === "settings" ? <div className="workspace-intro"><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><span className="eyebrow">SESSION PRIVACY</span><h2>Settings</h2><p>{locationCapabilityToken ? "A device location is available for Places searches in this browser session. Only an opaque token is stored in the browser." : "No device location is saved for this browser session."}</p><div className="chat-actions"><button type="button" onClick={refreshBrowserLocation}>Refresh current location</button>{locationCapabilityToken && <button type="button" onClick={() => void forgetCurrentLocation()}>Forget current location</button>}</div><button type="button" disabled={sending || !selectedPlace} onClick={() => { setSelectedPlace(null); setPlaceResult(null); setMessages(current => current.map(item => ({ ...item, placeSelectionToken: null, locationContext: null }))); }}>Clear Places search context</button><h3>Gmail connection</h3><p>Gmail uses macOS Keychain to remember a connection after you grant consent. Disconnect removes the saved credential from this Mac.</p><button type="button" disabled={sending || gmailDisconnecting} onClick={() => void disconnectGmail()}>{gmailDisconnecting ? "Disconnecting Gmail…" : "Disconnect Gmail"}</button>{gmailConnectionNotice && <p role="status">{gmailConnectionNotice}</p>}</div> :
            <div className="workspace-intro"><button className="workspace-back" type="button" onClick={() => setWorkspace("conversation")}>← Back to conversation</button><span className="eyebrow">YOUR WORKSPACE</span><h2>{activeLabel}</h2><p>{workspace === "calendar" ? "Ask Igris about upcoming events or your availability in the conversation." : workspace === "documents" ? "Ask Igris to find or read a connected Google document in the conversation." : "Integrations connect when a request needs them. Data stays in this local session."}</p><button type="button" className="workspace-action" onClick={() => setWorkspace("conversation")}>Go to conversation ↗</button></div>}
          </section>}
        </div>
      </div>
    </main>
  </div>;
}

function ExecutionDetails({ execution }: { execution: ChatResponse | null }) {
  const hasToolActivity = Boolean(execution?.tools?.length || execution?.evidence?.length);
  return <>{execution && hasToolActivity && <section className="progress-card" aria-label="Execution details"><div className="progress-heading"><div><span className="eyebrow">EXECUTION</span><h2>{execution.status.replaceAll("_", " ")}</h2></div></div>{execution.tools && execution.tools.length > 0 && <p className="progress-detail">Tools: {execution.tools.map((tool) => `${tool.tool_name} (${tool.status})`).join(", ")}</p>}{execution.evidence && execution.evidence.length > 0 && <p className="progress-detail">Checked evidence: {execution.evidence.map((item) => item.source_type).join(", ")}.</p>}{execution.error && <p className="todo-blocker" role="status">{execution.error.message}</p>}</section>}</>;
}
