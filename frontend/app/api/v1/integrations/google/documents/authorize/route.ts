import { googleAuthorizationRedirect } from "../../../../../../../lib/google-oauth";

export async function GET(): Promise<Response> {
  return googleAuthorizationRedirect("documents");
}
