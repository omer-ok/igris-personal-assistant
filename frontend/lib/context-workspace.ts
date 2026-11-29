/** Summarize a verified email list without duplicating private message data in chat. */
export function emailListConfirmation(count: number): string {
  return `I found ${count} ${count === 1 ? "email" : "emails"}. Read the available content below.`;
}
