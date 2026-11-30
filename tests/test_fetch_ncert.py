"""The book downloader's one security-relevant decision.

ncert.nic.in sends only its own certificate and expects the client to fetch the rest of
the chain from the AIA URL inside it. `fetch_ncert` does that, because without it a school
box downloads no books at all — but a certificate is not trusted by having been fetched,
and the one thing that must never happen is a quiet fall back to an unverified download.
"""
from __future__ import annotations

import ssl
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fetch_ncert  # noqa: E402


def test_an_unverifiable_chain_stops_the_download_rather_than_skipping_the_check(monkeypatch):
    """When the chain cannot be anchored in the system store, `_aia_context` returns None
    and the download must fail loudly, pointing at the routes that do not need it."""
    refused = urllib.error.URLError(ssl.SSLCertVerificationError("unable to get issuer"))

    def always_refused(*a, **kw):
        raise refused

    monkeypatch.setattr(fetch_ncert.urllib.request, "urlopen", always_refused)
    monkeypatch.setattr(fetch_ncert, "_aia_context", lambda: None)
    monkeypatch.setattr(fetch_ncert, "_CTX", "unset")
    monkeypatch.setattr(fetch_ncert.time, "sleep", lambda *_: None)

    with pytest.raises(RuntimeError) as e:
        fetch_ncert.fetch("jesc1")
    assert "Dataset/" in str(e.value), "the message must give a route that works"


class _Body:
    """The tiny part of an HTTP response `fetch` uses."""

    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.data


def test_a_completed_chain_is_still_verified(monkeypatch):
    """A context built from fetched certificates keeps hostname checking and verification
    on; the fetched certs are extra intermediates, never a reason to stop checking."""
    calls = {}

    def urlopen(url, timeout=None, context=None):
        if "first" not in calls:
            calls["first"] = context
            raise urllib.error.URLError(ssl.SSLCertVerificationError("missing issuer"))
        calls["retry"] = context
        return _Body(b"zip-bytes")

    monkeypatch.setattr(fetch_ncert.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch_ncert, "_aia_context", ssl.create_default_context)
    monkeypatch.setattr(fetch_ncert, "_CTX", "unset")

    assert fetch_ncert.fetch("jesc1") == b"zip-bytes"
    used = calls["retry"]
    assert used.verify_mode == ssl.CERT_REQUIRED and used.check_hostname
