"use client";

import type { EmailWorkspaceResult } from "../lib/email";

/** Returned content stays with its chat turn; expanding it makes no API call. */
export function EmailResults({ result, onSelect, onDownload, onMore, onThread }: {
  result: EmailWorkspaceResult;
  onMore?: () => void;
  onThread: (id: string) => void;
  onSelect: (id: string) => void;
  onDownload: (messageId: string, attachmentId: string, filename: string) => void;
}) {
  return <section className="email-inline" aria-label="Retrieved emails">
    {Boolean(result.failures?.length) && <p role="status">{result.failures!.length} matching message(s) could not be retrieved. The successfully retrieved messages are shown below.</p>}
    {Boolean(result.failures?.length) && <ul aria-label="Unavailable messages">{result.failures!.map((failure, index) => <li key={`${failure.message_id}-${index}`}><a href={`https://mail.google.com/mail/u/0/#all/${encodeURIComponent(failure.message_id)}`} target="_blank" rel="noreferrer noopener">Open unavailable message {index + 1} in Gmail ↗</a></li>)}</ul>}
    {!result.messages.length && <p>No matching messages were returned.</p>}
    {result.messages.map((message) => <article key={message.message_id} className="email-inline-message">
      <h3>{message.subject ?? "Subject unavailable"}</h3>
      <p>{message.sender ?? "Sender unavailable"}{message.date && <> · <time>{message.date}</time></>}</p>
      {message.snippet && <p>{message.snippet}</p>}
      <details onToggle={(event) => { if (event.currentTarget.open) onSelect(message.message_id); }}>
        <summary>Read available email content</summary>
        <button type="button" onClick={() => onThread(message.message_id)}>Read conversation thread</button>
        {message.recipients && <p>To: {message.recipients}</p>}
        {message.body_html ? <iframe title={`Email: ${message.subject || "No subject"}`} sandbox="" referrerPolicy="no-referrer"
          style={{ width: "100%", minHeight: 300, border: 0, background: "white" }}
          srcDoc={`<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'none'; form-action 'none'; base-uri 'none'"></head><body>${message.body_html}</body></html>`} /> :
          <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{message.body_text ?? "The provider did not return a body."}</p>}
        {message.body_truncated && <p role="status">This message exceeds the retrieval limit; only part is shown.</p>}
        <a href={`https://mail.google.com/mail/u/0/#all/${encodeURIComponent(message.message_id)}`} target="_blank" rel="noreferrer noopener">Open original in Gmail ↗</a>
      </details>
      {message.attachments === null ? <p>Attachment metadata unavailable.</p> : message.attachments.length > 0 && <ul>
        {message.attachments.map((attachment, index) => <li key={index}>{attachment.filename || "Unnamed attachment"} · {attachment.mime_type}
          {attachment.size_bytes !== null && <> · {attachment.size_bytes} bytes</>}
          {attachment.attachment_id && <button type="button" onClick={() => onDownload(message.message_id, attachment.attachment_id!, attachment.filename)}>Download attachment</button>}
        </li>)}
      </ul>}
    </article>)}
    {result.has_more && onMore && <button type="button" onClick={onMore}>Show more emails</button>}
  </section>;
}
