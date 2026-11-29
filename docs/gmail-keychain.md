# Gmail Keychain persistence — 27 November 2026

Implementation and native Keychain verification are complete locally. Live
Gmail consent, real-account retrieval after restart, reboot, and browser
disconnect/reconnect acceptance remain unverified. Do not treat this report as
Milestone 1 acceptance.

## Audit and design

The old path was OAuth callback → `OAuthCredential` → `InMemoryTokenStore` →
authorization preflight → expiry refresh → Gmail MCP. All credentials and refresh
tokens disappeared when the backend exited. The session cookie was also a
session-only cookie. A working refresh method could not recover an erased token.

The existing OAuth service, state/PKCE checks, Gmail service and MCP tools remain.
`GoogleOAuthService.from_settings` now injects `MacOSKeychainStore` for Gmail.
Calendar and Documents continue to use `TokenStore` in memory. Tests can inject
the small typed `GmailCredentialStore` protocol. `save_credentials` supports both
creation and update with an expected revision; deletion checks both account and
revision. This avoids a second OAuth implementation or a database.

The explicitly selected backend is `keyring.backends.macOS.Keyring`. Its native
Security API availability and priority are checked; no configured plaintext,
chained, or alternative backend is accepted. See the official [keyring
documentation](https://keyring.readthedocs.io/en/latest/) and [native backend
implementation](https://github.com/jaraco/keyring/blob/main/keyring/backends/macOS/__init__.py).

The service namespace is `com.igris.gmail.oauth.v1.<OAuth-client fingerprint>`;
the Keychain account label is `local-profile`. One protected item atomically
stores the active verified mailbox, hashed browser ownership binding, actual
scopes, revision and refresh token. The mailbox is not placed in the visible
Keychain account label. Access tokens and client secrets are never serialized.
No credential JSON is written to ordinary files. A mode-0600 advisory lock file
under `~/Library/Caches/Igris` contains no data and serializes native read/check/
write operations across processes. The application remains a single-user,
single-backend deployment; do not run multiple workers against one profile.

## Connection, restore and disconnect

1. The actual Gmail OAuth callback verifies scopes and reads the authenticated
   `users/me/profile`; user-provided email addresses never determine ownership.
2. The record must belong to the authorizing browser. Switching mailboxes in
   that browser requires a new verified refresh grant. A missing refresh token
   can reuse an existing record only for the same verified mailbox/scopes, after
   a successful refresh verifies that the old grant is still valid.
3. Keychain save completes before the cache is updated or connection success is
   reported. Explicit Gmail Connect requests offline consent. Missing refresh
   credentials and storage failures never produce a persistence-success response.
4. A successful persistent Gmail callback sets the existing HttpOnly, SameSite
   cookie with a one-year lifetime (Secure on HTTPS). Other authorization routes
   preserve an existing cookie instead of downgrading it to session-only.
5. FastAPI starts a background restoration task. It reads Keychain, refreshes
   access, checks actual scopes and mailbox identity, and saves rotations before
   caching access. Other routes remain usable while restoration waits or fails.
   Gmail preflight uses the same serialized restore path and checks the browser
   ownership hash. An arbitrary new browser session cannot inherit a saved account.
6. An asyncio lock serializes callback commits, refreshes and disconnect. Native
   I/O runs off the event loop. Cancellation waits for an outstanding native
   operation to settle before releasing ownership; it cannot pretend to undo a
   completed Keychain write. Revision checks reject stale writes.
7. Settings → **Disconnect Gmail** calls the protected same-origin BFF and backend
   endpoint. It deletes only the owned Keychain item, clears the Gmail access
   cache and pending OAuth/resumption state, and prevents a late callback from
   restoring it. It leaves the session cookie for other integrations. Disconnect
   does not revoke the combined Google grant, which could also revoke Calendar
   or Documents access. Full Google consent revocation remains available through
   the user's Google account settings.

Google's [offline web-server OAuth flow](https://developers.google.com/identity/protocols/oauth2/web-server#offline)
defines refresh behavior. Revoked/invalid refresh grants remove the local Gmail
record and require reconnecting; missing scopes require reauthorization.
Temporary network/provider failures retain the saved grant. An inaccessible or
malformed Keychain record fails closed with a fixed storage message. No OS error
details, tokens, mailbox bodies or credential objects are returned or logged.

## Setup and recovery

Install locked dependencies with `(cd backend && uv sync --locked)`. Start with
`python3 dev.py`. If npm is not on PATH, use the installed Node environment:

```sh
PATH="/Users/omer/.nvm/versions/node/v22.19.0/bin:$PATH" python3 dev.py
```

Connect Gmail once after this update; old process-memory credentials cannot be
recovered after their process has exited. Keep using the same browser profile
and localhost origin. macOS may request access to the login Keychain: unlock it
and allow the trusted Python/Igris process. Declining leaves Gmail unavailable;
Igris does not choose a less secure store. A native OS permission dialog may
require a response before an in-flight Keychain operation can finish shutdown.

Clearing cookies, using a private window, changing OAuth client configuration,
or losing the owning browser profile is outside restart persistence. Another
session cannot silently adopt or overwrite the saved profile. Disconnect using
the original profile; if that profile is lost, remove only Igris's matching
`com.igris.gmail.oauth.v1.*` item in Keychain Access, then reconnect. Do not view,
copy, screenshot, or report the item's secret. Do not delete unrelated entries.

Browser session retention lasts one year; eventual cookie expiry also requires
the same ownership recovery. Keychain protection is tied to the logged-in macOS
user and its Keychain access controls, not to a multi-user web authentication
system. General deployment/persistent storage remains outside this task.

## Verification

Native command executed:

```sh
cd backend
uv run --locked python -m scripts.keychain_smoke
```

Actual results: native backend available; create/read PASS; new-process read/
update PASS; delete/absence PASS. The script used a unique disposable namespace
and generated non-OAuth test values, printed only outcomes, and removed its item.
It did not touch production credentials or call Google. This proves native
Keychain operation and cross-process retention, not real Gmail or reboot acceptance.

Automated tests cover initial save, restarted service restore, token expiry,
rotation, missing refresh preservation, invalid refresh rejection, different
mailboxes/sessions, denied/unavailable storage, partial scopes, identity mismatch,
timeouts, failed persistence, concurrent refresh, refresh/disconnect races,
cancelled native work, persistent-cookie behavior, pending-request invalidation,
and existing Gmail MCP sender/list/full-message/pagination/thread operations after
restore. Existing Calendar/Docs/Places regression tests remain in the full suite.

Final checks executed:

| Command | Result |
| --- | --- |
| `uv run --locked pytest -q` | 422 passed, including 18 new persistence regressions |
| `uv run --locked ruff check .` | Passed |
| `uv run --locked ruff format --check .` | Passed, 102 files formatted |
| `uv lock --check` | Passed, 83 resolved packages |
| `uv pip check` | Passed, 76 installed packages compatible |
| Frontend `npm test` | 40 passed |
| Frontend `npm run typecheck` | Passed |
| Frontend `npm run lint` | Passed |
| Frontend `npm run build` | Passed |
| `git diff --check` | Passed |

Frontend commands used Node 22.19.0 via the existing nvm installation. Generated
`next-env.d.ts` build-only path changes were restored after verification.

## Live acceptance still required

| Check | Result |
| --- | --- |
| Native Keychain create/read/update/delete | PASS — real macOS Keychain |
| Native storage read/update in a fresh process | PASS — separate Python process |
| OAuth save/restore/refresh/isolation | PASS — fake Google and injected store tests |
| Real Gmail sender and latest-five retrieval | BLOCKED — needs interactive account consent/testing |
| Backend/frontend restart with real Gmail | BLOCKED — requires the connected account |
| Mac reboot and Gmail reuse | BLOCKED — requires user reboot and verification |
| Browser disconnect/reconnect with real Gmail | BLOCKED — requires connected account/browser testing |

To finish live acceptance: connect Gmail, request an email from Nazi Omer and the
latest five emails, stop/restart using Ctrl+C and the launcher, and request more
mail in the same browser without reconnecting. After saving other work, reboot
the Mac and repeat. In Settings disconnect Gmail, verify its Keychain item is
gone, confirm a new email request offers Connect Gmail, and reconnect. Do not
include message bodies or credential values in acceptance reports.

## Dependencies and changed files

Added `keyring>=25.7,<26`, locked at **25.7.0** using `uv add`. New installed macOS
dependencies: `jaraco-classes 3.4.0`, `jaraco-context 6.1.2`,
`jaraco-functools 4.6.0`, `more-itertools 11.2.1`. Cross-platform lock entries:
`jeepney 0.9.0`, `secretstorage 3.5.0`, `pywin32-ctypes 0.2.3`; these are not active
storage backends in Igris. Existing dependencies were not upgraded.

Files changed for this task, separate from the earlier dirty worktree:

- `backend/app/integrations/google/auth/keychain_store.py` (new)
- `backend/app/integrations/google/auth/oauth.py`
- `backend/app/main.py`, `backend/app/agent_runtime.py`, `backend/app/gmail_pending.py`
- `backend/pyproject.toml`, `backend/uv.lock`
- `backend/scripts/keychain_smoke.py` (new)
- `backend/tests/test_gmail_keychain.py` (new)
- `frontend/app/api/v1/integrations/google/gmail/disconnect/route.ts` (new)
- `frontend/components/dashboard.tsx`, `frontend/lib/oauth-callback.ts`
- `frontend/lib/gmail-resume.ts`, `frontend/tests/gmail-resume.test.ts`
- `AGENTS.md`, `README.md`, `docs/google-oauth.md`, `docs/gmail-chat-remediation.md`
- This report.

Branch `main`, existing HEAD `1c91b24`. Existing modified/untracked files were
preserved. No commit, credential/environment edit, unrelated integration change,
database, or Milestone 2 work was performed.
