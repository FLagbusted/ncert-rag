"""The gate in front of the admin surface: one machine-generated secret per box, not one
per person.

Teachers never sign in (DECISIONS 37). This module exists only for the other surface — the
flagged answers, the "what the book doesn't cover" report, clearing a full flag log — which
is read or mutated by whoever administers the box, and which must not be reachable by
anything that merely sits on the staffroom LAN. There is deliberately no account, no name,
no email and no recovery path other than the CLI: a box that holds no personal data stays
outside s.3 of the DPDP Act, and the one thing that would put it back in scope is a user
table. The design and its evidence are in `reports/Offline school server auth design.md`;
the parameters below are that document's table, and the comments say which reasoning each
one carries so it cannot be "simplified" by someone who has not read it.

Nothing here touches HTTP. The handler owns cookies, headers and status codes; this owns
the secret, the hash, the sessions, the lockout and the audit trail, so all of it can be
tested without a socket.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

# --- the stored hash -------------------------------------------------------------------
# 603 ms measured on this Jetson, inside OWASP's one-second budget. `maxmem` is not
# optional: without it hashlib raises "memory limit exceeded", because scrypt at n=2**17
# and r=8 asks for 128 * n * r = 128 MiB and the default ceiling is far below that.
SCRYPT_N = 2 ** 17
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MAXMEM = 2 ** 28
# The fallback for a board whose Python was built without scrypt (it needs OpenSSL 1.1+).
# 371 ms measured. A record is parsed by its prefix, so a box can hold either.
PBKDF2_ROUNDS = 600_000
DKLEN = 32
SALT_BYTES = 16

# A secret is 43 characters of base64url. Anything longer is a client trying to make the
# KDF do the work of a denial of service, and is refused before it reaches scrypt.
SECRET_MAX = 128
# 128 MiB per concurrent hash, on a box with 5-6 GB free: four at once is the ceiling that
# keeps a login storm from taking the index down with it.
KDF_SLOTS = 4

# --- sessions --------------------------------------------------------------------------
# Both enforced server-side on every request, and both on `time.monotonic()`: a Jetson that
# boots without NTP steps its wall clock, and a stepped clock must not extend a session.
IDLE_SECONDS = 30 * 60
ABSOLUTE_SECONDS = 8 * 60 * 60

# --- lockout ---------------------------------------------------------------------------
# 10 failures in 15 minutes locks for 15 minutes; 50 in total needs `rag admin-secret
# --rotate` at the box. Well inside NIST SP 800-63B's "no more than 100 consecutive failed
# attempts" SHALL, and the delay ladder makes an online guess cost more than it is worth.
LOCK_WINDOW = 15 * 60
LOCK_AFTER = 10
LOCK_SECONDS = 15 * 60
DEAD_AFTER = 50
DELAY_LADDER = (1.0, 2.0, 4.0, 8.0)

# The audit log is the only file this module writes besides the record itself, and it is
# capped for the same reason the flag log is: filling a school box's disk is the one
# failure that takes the index with it.
AUDIT_MAX_BYTES = 2 * 1024 * 1024

# One generic message for every failure mode, so a client cannot tell a wrong secret from
# an unset one from a locked box.
REFUSED = "that is not the secret for this box"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _has_scrypt() -> bool:
    return hasattr(hashlib, "scrypt")


def hash_secret(secret: str, *, salt: bytes | None = None) -> str:
    """`scrypt$131072$8$1$<salt>$<dk>`, or the pbkdf2 record where scrypt is missing.

    The parameters are in the record rather than in this file so that a box can still read
    a record written before they were raised — which is what makes the rehash-on-login in
    `verify_secret` possible rather than a lockout.
    """
    salt = salt or secrets.token_bytes(SALT_BYTES)
    if _has_scrypt():
        dk = hashlib.scrypt(secret.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                            p=SCRYPT_P, maxmem=SCRYPT_MAXMEM, dklen=DKLEN)
        return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(dk)}"
    dk = hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, PBKDF2_ROUNDS, dklen=DKLEN)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${_b64(salt)}${_b64(dk)}"


def verify_secret(secret: str, record: str) -> tuple[bool, bool]:
    """(the secret is right, the record should be rewritten).

    The second half is how a box moves to stronger parameters without anyone being locked
    out: the only moment the plaintext exists is a successful login, so that is the only
    moment a rehash is possible.
    """
    try:
        parts = record.split("$")
        if parts[0] == "scrypt" and _has_scrypt():
            n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
            salt, want = _unb64(parts[4]), _unb64(parts[5])
            got = hashlib.scrypt(secret.encode(), salt=salt, n=n, r=r, p=p,
                                 maxmem=SCRYPT_MAXMEM, dklen=len(want))
            stale = (n, r, p) != (SCRYPT_N, SCRYPT_R, SCRYPT_P)
        elif parts[0] == "pbkdf2_sha256":
            rounds, salt, want = int(parts[1]), _unb64(parts[2]), _unb64(parts[3])
            got = hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, rounds,
                                      dklen=len(want))
            # A pbkdf2 record on a box that has scrypt is itself stale: it was written
            # before an upgrade, or copied from a board that lacked it.
            stale = rounds < PBKDF2_ROUNDS or _has_scrypt()
        else:
            return False, False
    except (IndexError, ValueError, TypeError):
        return False, False       # a truncated or hand-edited record is not a crash
    return hmac.compare_digest(got, want), stale


def origin_ok(origin: str | None, allowed: set[str]) -> bool:
    """An exact match against an allowlist the operator wrote, never against `Host` or
    `X-Forwarded-Host`: both are client-controlled, so trusting them turns the CSRF check
    into a formality. A request with no `Origin` at all is accepted only because a
    same-origin form POST from an older browser omits it, and `SameSite=Strict` plus the
    `X-CSRF-Token` header are what actually carry the defence — a cross-site page cannot
    set that header without CORS, and no CORS header is ever sent.
    """
    if origin is None or origin == "" or origin == "null":
        return True
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    normal = f"{parts.scheme}://{parts.netloc}".lower()
    return normal in {o.rstrip("/").lower() for o in allowed}


@dataclass
class Session:
    """Opaque to the client: the token is a random string that means nothing off this box,
    and it is never written to a log or a page."""

    token: str
    csrf: str
    born: float
    seen: float

    def expired(self, now: float) -> str | None:
        if now - self.seen > IDLE_SECONDS:
            return "idle"
        if now - self.born > ABSOLUTE_SECONDS:
            return "absolute"
        return None


class Admin:
    """The secret, the sessions and the lockout for one tenant.

    Sessions live in this process and nowhere else, so a restart is a free mass logout —
    which is the behaviour a school box wants: the one recovery action anybody will
    remember is turning it off and on again.
    """

    def __init__(self, tenant, log=None):
        self.tenant = tenant
        self.path = tenant.dir("auth") / "admin.json"
        self.keys_path = tenant.dir("auth") / "keys.json"
        self.audit_path = tenant.dir("logs") / "admin-audit.log"
        self._log = log or (lambda *a: None)
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._kdf = threading.BoundedSemaphore(KDF_SLOTS)
        # The sliding window is in memory on purpose: it is bounded by LOCK_WINDOW, and
        # the only way to clear it early is to restart the process, which needs the box.
        # What has to survive a restart is the cumulative count behind DEAD_AFTER, and
        # that is in the record.
        self._recent: list[float] = []
        self._locked_until = 0.0

    # --- the record --------------------------------------------------------------------

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write(self, data: dict) -> None:
        """0600 from the moment the file exists, not after: a world-readable window is
        still a window, and `os.open` with the mode is the only way to close it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def configured(self) -> bool:
        return bool(self._read().get("record"))

    def new_secret(self) -> str:
        """A fresh secret, printed once by the CLI and never stored. 32 bytes is passed
        explicitly because `secrets.DEFAULT_ENTROPY` is free to change in a maintenance
        release, and a box's secret strength should not."""
        secret = secrets.token_urlsafe(32)
        self.set_secret(secret)
        return secret

    def set_secret(self, secret: str) -> None:
        record = hash_secret(secret)
        self._write({"record": record,
                     "set_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "failures_total": 0, "dead": False})
        with self._lock:
            self._recent.clear()
            self._locked_until = 0.0
            self._sessions.clear()     # a rotated secret ends every session it let in
        self.audit("secret-set")

    def unlock(self) -> None:
        """The local reset behind the permanent lock. `rag admin-secret --rotate` is the
        documented route, and it comes through here."""
        data = self._read()
        data.update(failures_total=0, dead=False)
        self._write(data)
        with self._lock:
            self._recent.clear()
            self._locked_until = 0.0
        self.audit("unlocked")

    # --- the keys ----------------------------------------------------------------------

    def handle_key(self) -> bytes:
        """The HMAC key behind the audit log's session handle, created on first boot. It
        exists so two audit lines can be tied to one session without the log ever holding
        the token itself — a log that holds live tokens is a credential store."""
        try:
            with open(self.keys_path, encoding="utf-8") as f:
                raw = json.load(f).get("handle_key")
            if raw:
                return _unb64(raw)
        except (FileNotFoundError, json.JSONDecodeError, ValueError, AttributeError):
            pass
        key = secrets.token_bytes(32)
        self.keys_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.keys_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"handle_key": _b64(key)}, f)
        return key

    def handle(self, token: str) -> str:
        """Ten characters of HMAC over the token: enough to correlate two lines, useless
        to anyone who finds the log."""
        return hmac.new(self.handle_key(), token.encode(), hashlib.sha256).hexdigest()[:10]

    # --- the audit log -----------------------------------------------------------------

    def audit(self, event: str, **fields) -> None:
        """Authentication outcomes and lockouts, and nothing attributable. No secret, no
        token, no CSRF token, no key, no IP: the box holds no personal data and the audit
        log is not the exception that would end that.
        """
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "event": event, **fields}
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        self._log(f"admin: {line}")
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            if self.audit_path.exists() and self.audit_path.stat().st_size >= AUDIT_MAX_BYTES:
                return      # the cap is the point; losing a line beats losing the index
            fd = os.open(self.audit_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass            # a full or read-only disk must not take the server with it

    # --- logging in --------------------------------------------------------------------

    def _delay(self, failures: int) -> float:
        if failures <= 0:
            return 0.0
        return DELAY_LADDER[min(failures, len(DELAY_LADDER)) - 1]

    def login(self, secret: str) -> dict:
        """`{"ok": True, "token", "csrf"}` or `{"ok": False, "error", "delay"}`.

        The caller waits `delay` seconds before answering. The wait is the caller's because
        it must happen with no lock held — a sleep inside the lock would turn the delay
        ladder into a way to stall every other request on the box.
        """
        now = time.monotonic()
        data = self._read()
        record = data.get("record")

        with self._lock:
            self._recent = [t for t in self._recent if now - t < LOCK_WINDOW]
            if data.get("dead"):
                locked, why = True, "dead"
            elif now < self._locked_until:
                locked, why = True, "locked"
            else:
                locked, why = False, ""
            failures = len(self._recent)

        if locked:
            self.audit("login-refused", reason=why)
            return {"ok": False, "error": REFUSED, "delay": self._delay(failures + 1)}
        if not record:
            # Not configured is a refusal, not a 500 and not a free pass: a box whose
            # secret was never generated must behave exactly like a wrong guess.
            self.audit("login-refused", reason="no-secret")
            return {"ok": False, "error": REFUSED, "delay": self._delay(failures + 1)}
        if not isinstance(secret, str) or not secret or len(secret.encode()) > SECRET_MAX:
            self.audit("login-refused", reason="malformed")
            return {"ok": False, "error": REFUSED, "delay": self._delay(failures + 1)}

        with self._kdf:         # four concurrent hashes, 128 MiB each
            ok, stale = verify_secret(secret, record)

        if not ok:
            with self._lock:
                self._recent.append(now)
                failures = len(self._recent)
                if failures >= LOCK_AFTER:
                    self._locked_until = now + LOCK_SECONDS
            total = int(data.get("failures_total") or 0) + 1
            data.update(failures_total=total, dead=total >= DEAD_AFTER)
            self._write(data)
            self.audit("login-failed", failures=failures, failures_total=total,
                       locked=failures >= LOCK_AFTER, dead=total >= DEAD_AFTER)
            return {"ok": False, "error": REFUSED, "delay": self._delay(failures)}

        if stale:
            data["record"] = hash_secret(secret)
            self.audit("record-rehashed")
        data.update(failures_total=0, dead=False)
        self._write(data)

        session = Session(token=secrets.token_urlsafe(32), csrf=secrets.token_urlsafe(32),
                          born=now, seen=now)
        with self._lock:
            self._recent.clear()
            self._locked_until = 0.0
            self._sweep(now)
            self._sessions[session.token] = session
        self.audit("login-ok", session=self.handle(session.token))
        return {"ok": True, "token": session.token, "csrf": session.csrf, "delay": 0.0}

    # --- sessions ----------------------------------------------------------------------

    def _sweep(self, now: float) -> None:
        """Called under the lock, on every login and every lookup. A dedicated sweeper
        thread would wake every minute to walk a table that holds one entry on a box with
        one administrator; what matters is that expiry is enforced on every request, and
        that is below, not here."""
        for token, session in list(self._sessions.items()):
            if session.expired(now):
                del self._sessions[token]

    def session(self, token: str | None) -> Session | None:
        """The session this token names, or None — expired, unknown, or absent. Touches
        `seen`, so the idle window is since the last request and not since login."""
        if not token:
            return None
        now = time.monotonic()
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None
            why = session.expired(now)
            if why:
                del self._sessions[token]
                handle = self.handle(token)
                self.audit("session-expired", reason=why, session=handle)
                return None
            session.seen = now
            return session

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            gone = self._sessions.pop(token, None)
        if gone is not None:
            self.audit("logout", session=self.handle(token))

    def check_csrf(self, session: Session, header: str | None) -> bool:
        return bool(header) and hmac.compare_digest(session.csrf, header)

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)
