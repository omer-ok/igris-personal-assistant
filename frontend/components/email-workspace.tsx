"use client";

import { useState, type FormEvent } from "react";
import {
  emailHasLabels,
  visibleEmails,
  type EmailFilter,
  type EmailMessage,
  type EmailWorkspaceResult,
} from "../lib/email";

type EmailWorkspaceProps = {
  result: EmailWorkspaceResult;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onSearch: (query: string) => void;
  onDownload?: (messageId: string, attachmentId: string, filename: string) => void;
  onBack: () => void;
};

const filters: { id: EmailFilter; label: string }[] = [
  { id: "all", label: "All results" },
  { id: "inbox", label: "Inbox" },
  { id: "unread", label: "Unread" },
  { id: "important", label: "Important" },
  { id: "sent", label: "Sent" },
  { id: "drafts", label: "Drafts" },
];

export function EmailWorkspace({ result, selectedId, onSelect, onSearch, onDownload, onBack }: EmailWorkspaceProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<EmailFilter>("all");
  const labelsAvailable = emailHasLabels(result);
  const activeFilter = labelsAvailable ? filter : "all";
  const messages = visibleEmails(result, activeFilter, query);
  const selected = result.messages.find((message) => message.message_id === selectedId) ?? null;
  const selectedIndex = messages.findIndex((message) => message.message_id === selectedId);

  function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (query.trim()) onSearch(query.trim());
  }

  return <section className="email-workspace" aria-labelledby="email-workspace-title">
    <header className="email-header">
      <div><button type="button" className="workspace-back" onClick={onBack}>← Back to conversation</button>
        <p className="email-kicker">READ-ONLY GMAIL</p><h2 id="email-workspace-title">Email</h2>
        <p>Messages retrieved for this conversation</p></div>
    </header>
    <div className="email-layout">
      <nav className="email-folders" aria-label="Email filters">
        {filters.map((item) => <button key={item.id} type="button" className={activeFilter === item.id ? "active" : ""}
          aria-pressed={activeFilter === item.id} disabled={item.id !== "all" && !labelsAvailable}
          title={item.id !== "all" && !labelsAvailable ? "Labels were not retrieved for these messages" : undefined}
          onClick={() => setFilter(item.id)}>{item.label}</button>)}
        {!labelsAvailable && result.messages.length > 0 && <p>Folder labels were not retrieved for these results.</p>}
      </nav>
      <div className="email-list-panel">
        <form className="email-search" onSubmit={submitSearch}>
          <label htmlFor="email-search">Filter these results</label>
          <input id="email-search" type="search" value={query} maxLength={512} placeholder="Search sender or subject"
            onChange={(event) => setQuery(event.target.value)} />
          <button type="submit" disabled={!query.trim()}>Search Gmail</button>
        </form>
        <div className="email-list-heading"><strong>{messages.length} {messages.length === 1 ? "message" : "messages"}</strong>
          {result.has_more && <span>More messages may be available</span>}</div>
        <div className="email-list" aria-label="Retrieved messages">
          {messages.length === 0 && <p className="email-empty" role="status">{result.messages.length ? "No returned messages match this filter." : "No messages were returned."}</p>}
          {messages.map((item) => <button type="button" key={item.message_id}
            className={`email-list-item${item.message_id === selectedId ? " selected" : ""}`}
            aria-pressed={item.message_id === selectedId} onClick={() => onSelect(item.message_id)}>
            <span className="email-list-top"><strong>{item.sender || "Sender unavailable"}</strong>{item.date && <time>{item.date}</time>}</span>
            <span className="email-subject">{item.subject === null ? "Subject unavailable" : item.subject || "(No subject)"}</span>
            {item.snippet !== null && <span className="email-snippet">{item.snippet || "No preview text"}</span>}
            <span className="email-list-meta">{item.labels?.includes("UNREAD") ? "Unread" : item.labels ? "Read" : "Read status unavailable"}
              {item.attachments && item.attachments.length > 0 ? ` · ${item.attachments.length} attachment${item.attachments.length === 1 ? "" : "s"}` : ""}</span>
          </button>)}
        </div>
      </div>
      <div className="email-reading-panel">
        {selected ? <EmailReadingPane message={selected} selectedIndex={selectedIndex} count={messages.length} onDownload={onDownload}
          onPrevious={() => onSelect(messages[selectedIndex - 1].message_id)}
          onNext={() => onSelect(messages[selectedIndex + 1].message_id)} /> :
          <div className="email-empty"><h3>Select a message</h3><p>Choose one of the returned messages to read its available details.</p></div>}
      </div>
    </div>
  </section>;
}

function EmailReadingPane({ message, selectedIndex, count, onPrevious, onNext, onDownload }: {
  message: EmailMessage; selectedIndex: number; count: number; onPrevious: () => void; onNext: () => void;
  onDownload?: (messageId: string, attachmentId: string, filename: string) => void;
}) {
  return <article className="email-reading" aria-label="Selected email">
    <div className="email-reading-actions">
      <span>{selectedIndex >= 0 ? `${selectedIndex + 1} of ${count}` : "Selected message"}</span>
      <div><button type="button" aria-label="Previous message" disabled={selectedIndex <= 0} onClick={onPrevious}>←</button>
        <button type="button" aria-label="Next message" disabled={selectedIndex < 0 || selectedIndex >= count - 1} onClick={onNext}>→</button></div>
    </div>
    <h3>{message.subject === null ? "Subject unavailable" : message.subject || "(No subject)"}</h3>
    <a href={`https://mail.google.com/mail/u/0/#all/${encodeURIComponent(message.message_id)}`} target="_blank" rel="noreferrer noopener">Open original message in Gmail ↗</a>
    <dl className="email-metadata">
      <div><dt>From</dt><dd>{message.sender === null ? "Unavailable" : message.sender || "Empty"}</dd></div>
      <div><dt>To</dt><dd>{message.recipients === null ? "Unavailable" : message.recipients || "Empty"}</dd></div>
      <div><dt>Date</dt><dd>{message.date === null ? "Unavailable" : message.date || "Empty"}</dd></div>
    </dl>
    <div className="email-body">{message.body_html ?
      <iframe title="Formatted email content" sandbox="" referrerPolicy="no-referrer" style={{ width: "100%", minHeight: 300, border: 0, background: "white" }} srcDoc={`<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'none'; form-action 'none'; base-uri 'none'"></head><body>${message.body_html}</body></html>`} /> : message.body_text === null ?
      <p className="email-unavailable">The message body was not retrieved. Ask Igris to read this email for more details.</p> :
      message.body_text ? <p>{message.body_text}</p> : <p>This message has no text body.</p>}
      {message.body_truncated && <p className="email-unavailable">Only part of this message was retrieved.</p>}</div>
    <div className="email-attachments"><h4>Attachments</h4>{message.attachments === null ?
      <p>Attachment information was not retrieved.</p> : message.attachments.length === 0 ? <p>No attachments.</p> :
      <ul>{message.attachments.map((attachment, index) => <li key={`${attachment.filename}-${index}`}>
        {attachment.filename || "Unnamed attachment"} <span>({attachment.mime_type}{attachment.size_bytes !== null ? ` · ${attachment.size_bytes} bytes` : ""})</span>
        {attachment.attachment_id && onDownload && <button type="button" onClick={() => onDownload(message.message_id, attachment.attachment_id!, attachment.filename)}>Download safely</button>}
      </li>)}</ul>}</div>
  </article>;
}
