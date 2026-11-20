import "server-only";

import { backendUrl } from "./server";

const AUTHORIZE_PATHS = {
  gmail: "/api/v1/integrations/google/gmail/authorize",
  calendar: "/api/v1/integrations/google/calendar/authorize",
  documents: "/api/v1/integrations/google/documents/authorize",
} as const;

/** Redirect only to one server-owned incremental authorization endpoint. */
export function googleAuthorizationRedirect(integration: keyof typeof AUTHORIZE_PATHS): Response {
  return Response.redirect(backendUrl(AUTHORIZE_PATHS[integration]), 302);
}
