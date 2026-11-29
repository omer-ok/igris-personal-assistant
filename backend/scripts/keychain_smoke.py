"""Real native Keychain round-trip using disposable, generated test credentials.

Run from backend: uv run --locked python -m scripts.keychain_smoke
Never touches the production service namespace or prints credential values.
"""

import asyncio
import secrets
import sys

from pydantic import SecretStr

from app.integrations.google.auth.keychain_store import (
    CredentialStorageError,
    MacOSKeychainStore,
    SavedGmailCredential,
    session_owner,
)


async def run() -> None:
    child = len(sys.argv) == 3 and sys.argv[1] == "--child"
    namespace = sys.argv[2] if child else f"com.igris.keychain-smoke.{secrets.token_hex(12)}"
    if not namespace.startswith("com.igris.keychain-smoke."):
        raise RuntimeError("Invalid test namespace")
    store = MacOSKeychainStore(client_id="disposable-smoke-client", namespace=namespace)
    if child:
        saved = await store.get_credentials()
        if saved is None:
            raise RuntimeError("Cross-process restore failed")
        changed = SavedGmailCredential(
            account=saved.account,
            owner=saved.owner,
            refresh_token=SecretStr(secrets.token_urlsafe(32)),
            scopes=saved.scopes,
        )
        await store.save_credentials(changed, expected_revision=saved.revision)
        if await store.get_credentials() != changed:
            raise RuntimeError("Update verification failed")
        print("Native Keychain: new-process read/update PASS")
        return
    try:
        if await store.has_credentials():
            raise RuntimeError("Unexpected existing smoke item")
        saved = SavedGmailCredential(
            account="disposable@example.test",
            owner=session_owner(secrets.token_urlsafe(32)),
            refresh_token=SecretStr(secrets.token_urlsafe(32)),
            scopes=frozenset({"fixture"}),
        )
        await store.save_credentials(saved, expected_revision=None)
        if await store.get_credentials() != saved:
            raise RuntimeError("Read verification failed")
        print("Native Keychain: create/read PASS", flush=True)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "scripts.keychain_smoke",
            "--child",
            namespace,
        )
        if await process.wait() != 0:
            raise RuntimeError("Child verification failed")
    finally:
        saved = await store.get_credentials()
        if saved:
            await store.delete_credentials(account=saved.account, expected_revision=saved.revision)
        if await store.has_credentials():
            raise RuntimeError("Cleanup verification failed")
        print("Native Keychain: delete/absence PASS")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except CredentialStorageError:
        print("Native Keychain unavailable or denied. No plaintext fallback.")
        raise SystemExit(1) from None
