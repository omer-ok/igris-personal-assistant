import { gmailResumeProxy } from "../../../../../../../lib/gmail-resume-proxy";
export async function POST(request: Request) { return gmailResumeProxy(request, "pending"); }
