import type { ChatResponse } from "./contracts.ts";

export type ContextWorkspace = "email" | "places";

/** Summarize a verified email list without duplicating private message data in chat. */
export function emailListConfirmation(count: number): string {
  return `I found ${count} ${count === 1 ? "email" : "emails"}. You can view ${count === 1 ? "it" : "them"} in your Email workspace.`;
}

/**
 * A workspace is a view of an accepted server result, never a frontend
 * completion state. Tokens prove that a selected item may be used for a
 * bounded follow-up; their presence also prevents opening an empty shell.
 */
export function workspaceForResponse(response: ChatResponse): ContextWorkspace | null {
  if (response.status !== "completed") return null;
  if (response.email && response.email_selection_token) return "email";
  if (response.places && response.place_selection_token) return "places";
  return null;
}
