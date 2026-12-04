"""Authentication and CORS regression tests for the local gateway (server/local_api/server.py)."""

import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import server.local_api.server as gateway
from server.local_api.server import app, build_cors_options, unload_native_models

KEY = "test-key-123"
EVIL = "https://evil.example"
CHAT_BODY = {"model": "qerlio-unloaded-stub", "messages": [{"role": "user", "content": "hi"}]}

client = TestClient(app)


@pytest.fixture
def keyed(monkeypatch):
    unload_native_models()
    monkeypatch.setattr(gateway, "SERVER_API_KEY", KEY)
    return client


def _route_requests():
    """(method, path) for every route the app serves, so new routes are covered automatically."""
    out = []
    for route in app.routes:
        methods = sorted(m for m in getattr(route, "methods", None) or [] if m not in ("HEAD", "OPTIONS"))
        if methods:
            out.append((methods[0], route.path.replace("{arch_id}", "x")))
    return out


PROTECTED = [r for r in _route_requests() if r[1] not in gateway.UNAUTHENTICATED_PATHS]


def test_route_enumeration_sees_the_real_routes():
    paths = {p for _, p in _route_requests()}
    assert {"/v1/chat/completions", "/v1/messages", "/api/chat", "/api/tags", "/dashboard",
            "/v1/architectures", "/v1/telemetry/hud", "/v1/models/load"} <= paths
    assert any(isinstance(r, APIRoute) for r in app.routes)


def test_no_key_configured_keeps_gateway_open(monkeypatch):
    unload_native_models()
    monkeypatch.setattr(gateway, "SERVER_API_KEY", "")
    assert client.post("/v1/chat/completions", json=CHAT_BODY).status_code == 200
    assert client.get("/api/tags").status_code == 200


@pytest.mark.parametrize("method,path", PROTECTED)
def test_missing_key_is_rejected_on_every_route(keyed, method, path):
    res = keyed.request(method, path, json={})
    assert res.status_code == 401
    assert res.json() == {"detail": "Unauthorized"}
    assert res.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("method,path", PROTECTED)
def test_right_key_passes_auth_on_every_route(keyed, method, path):
    # Empty bodies fail validation (422) on write routes, which is fine: they got past auth.
    res = keyed.request(method, path, json={}, headers={"Authorization": f"Bearer {KEY}"})
    assert res.status_code != 401


def test_unknown_route_is_not_probeable_without_key(keyed):
    assert keyed.get("/definitely-not-a-route").status_code == 401


def test_bypass_without_authorization_header_returns_401(keyed):
    # Regression: this used to return 200 whenever the header was absent.
    assert keyed.post("/v1/chat/completions", json=CHAT_BODY).status_code == 401


@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer wrong-key"},
    {"Authorization": f"Bearer {KEY}x"},
    {"Authorization": f"Bearer {KEY[:-1]}"},
    {"Authorization": "Bearer"},
    {"Authorization": "Bearer "},
    {"Authorization": KEY},  # no scheme
    {"Authorization": f"Basic {KEY}"},
    {"x-api-key": "wrong-key"},
    {"x-api-key": ""},
    {"Authorization": "Bearer wrong-key", "x-api-key": "also-wrong"},
    {"Authorization": "Bearer \u00e9\u00e9\u00e9".encode("latin-1")},  # non-ASCII: 401, never a 500
])
def test_wrong_or_malformed_key_is_rejected(keyed, headers):
    assert keyed.post("/v1/chat/completions", json=CHAT_BODY, headers=headers).status_code == 401


@pytest.mark.parametrize("headers", [
    {"Authorization": f"Bearer {KEY}"},
    {"Authorization": f"bearer {KEY}"},
    {"x-api-key": KEY},
    {"x-api-key": KEY, "anthropic-version": "2023-06-01"},
])
def test_right_key_is_accepted_via_bearer_or_x_api_key(keyed, headers):
    res = keyed.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
    assert res.status_code == 200
    assert res.json()["simulated"] is True


def test_anthropic_route_accepts_x_api_key(keyed):
    body = {"model": "qerlio-unloaded-stub", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
    assert keyed.post("/v1/messages", json=body).status_code == 401
    assert keyed.post("/v1/messages", json=body, headers={"x-api-key": KEY}).status_code == 200


def test_key_comparison_is_constant_time(keyed, monkeypatch):
    calls = []
    real = gateway.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(gateway.hmac, "compare_digest", spy)
    keyed.get("/api/tags", headers={"Authorization": "Bearer nope"})
    assert calls and calls[0][1] == KEY.encode()


HEALTH_PATHS = ("/health", "/healthz", "/v1/health")
DASHBOARD_PATHS = ("/", "/dashboard")


@pytest.mark.parametrize("path", HEALTH_PATHS)
def test_health_is_minimal_without_the_key(keyed, path):
    res = keyed.get(path)
    assert res.status_code == 200
    assert res.json() == {"status": "healthy"}
    assert path in gateway.UNAUTHENTICATED_PATHS


def test_unauthenticated_paths_are_only_health_and_the_dashboard_shell():
    assert gateway.UNAUTHENTICATED_PATHS == frozenset(HEALTH_PATHS + DASHBOARD_PATHS)


def test_health_gives_full_details_with_the_key(keyed):
    data = keyed.get("/health", headers={"x-api-key": KEY}).json()
    assert data["status"] == "healthy"
    assert "loaded_models" in data and "gateways" in data


def test_cors_evil_origin_gets_no_allow_headers(keyed):
    res = keyed.get("/v1/models", headers={"Origin": EVIL, "Authorization": f"Bearer {KEY}"})
    assert "access-control-allow-origin" not in res.headers
    assert "access-control-allow-credentials" not in res.headers


def test_cors_evil_origin_preflight_is_refused(keyed):
    res = keyed.options("/v1/chat/completions", headers={
        "Origin": EVIL,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    })
    assert res.status_code == 400
    assert "access-control-allow-origin" not in res.headers


@pytest.mark.parametrize("origin", [
    "http://localhost",
    "http://localhost:5173",
    "https://localhost:3000",
    "http://127.0.0.1:8787",
    "http://[::1]:1420",
])
def test_cors_loopback_origins_are_allowed_without_credentials(keyed, origin):
    res = keyed.get("/v1/models", headers={"Origin": origin, "Authorization": f"Bearer {KEY}"})
    assert res.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-credentials" not in res.headers

    pre = keyed.options("/v1/chat/completions", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type,x-api-key",
    })
    assert pre.status_code == 200  # preflight needs no key
    assert pre.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize("origin", [
    "http://localhost.evil.example",
    "http://127.0.0.1.evil.example",
    "http://evil.example/localhost",
    "http://localhost:80:80",
    "http://notlocalhost:3000",
    "null",
])
def test_cors_lookalike_origins_are_refused(keyed, origin):
    res = keyed.get("/v1/models", headers={"Origin": origin, "Authorization": f"Bearer {KEY}"})
    assert "access-control-allow-origin" not in res.headers


def test_cors_allowed_origin_also_sees_cors_headers_on_401(keyed):
    res = keyed.get("/v1/models", headers={"Origin": "http://localhost:5173"})
    assert res.status_code == 401
    assert res.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_options_default_to_loopback_only():
    opts = build_cors_options("")
    assert opts["allow_origins"] == []
    assert opts["allow_credentials"] is False
    assert "*" not in opts["allow_origins"]


def test_cors_allowlist_env_value_is_parsed_and_wildcard_ignored():
    opts = build_cors_options(" https://app.example.com/ , *, ,https://other.example:8443 ")
    assert opts["allow_origins"] == ["https://app.example.com", "https://other.example:8443"]


def test_cors_allowlist_origin_is_allowed_and_others_are_not():
    mini = FastAPI()
    mini.add_middleware(CORSMiddleware, **build_cors_options("https://app.example.com"))

    @mini.get("/ping")
    def ping():
        return {"ok": True}

    c = TestClient(mini)
    ok = c.get("/ping", headers={"Origin": "https://app.example.com"})
    assert ok.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "access-control-allow-credentials" not in ok.headers
    assert "access-control-allow-origin" not in c.get("/ping", headers={"Origin": EVIL}).headers


@pytest.mark.parametrize("path", DASHBOARD_PATHS)
def test_dashboard_html_is_served_without_a_key(keyed, path):
    res = keyed.get(path)
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    html = res.text
    assert 'id="api-key-input"' in html
    assert "sessionStorage" in html
    assert "Authorization" in html and "Bearer" in html
    assert "qerlio.apiKey" in html


def test_dashboard_html_contains_auth_helpers_and_no_bare_api_fetches(keyed):
    html = keyed.get("/dashboard").text
    # Every API call from the page must go through apiFetch so the Bearer header is attached.
    assert "async function apiFetch(" in html
    assert "function saveApiKey(" in html
    assert "function clearApiKey(" in html
    assert 'id="auth-banner"' in html
    assert "UNAUTHORIZED" in html
    # The only raw fetch() is the one inside apiFetch itself.
    assert html.count("await fetch(") == 1
    assert html.count("await apiFetch(") >= 4
    # The key must not be written to durable storage.
    assert "localStorage" not in html


def test_dashboard_api_routes_still_need_the_key(keyed):
    assert keyed.get("/v1/architectures").status_code == 401
    assert keyed.get("/v1/telemetry/hud").status_code == 401
    assert keyed.post("/v1/agents/run", json={"prompt": "hi"}).status_code == 401
    headers = {"Authorization": f"Bearer {KEY}"}
    assert keyed.get("/v1/architectures", headers=headers).status_code == 200
    assert keyed.get("/v1/telemetry/hud", headers=headers).status_code == 200
