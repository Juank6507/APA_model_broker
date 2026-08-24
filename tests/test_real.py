#!/usr/bin/env python3
# model_broker/tests/test_real.py
#
# Validacion REAL de full_scan.py y app.py
# Sin mocks, sin shims: ejecuta contra providers reales.
#
# Requisitos:
#   - API keys configuradas (env vars o .env)
#   - pip install fastapi uvicorn httpx
#
# Ejecucion:
#   python model_broker/tests/test_real.py

import sys
import os
import time
import json

_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)
_root_dir = os.path.dirname(_pkg_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} — {detail}")


# ============================================================================
# PARTE 1: full_scan.py — Fase 1 (catalogo real, sin llamadas LLM)
# ============================================================================
print("=" * 70)
print("  PARTE 1: full_scan.py — Fase 1 (catalogo real)")
print("=" * 70)

from model_broker.full_scan import FullScanner

scanner = FullScanner(probe_delay=0.0)  # sin delay para tests

print("\n  Ejecutando Fase 1 (lee catálogos de providers reales)...")
t0 = time.time()
try:
    summary = scanner.run_phase1()
except Exception as e:
    print(f"\n  ERROR en Fase 1: {e}")
    print("  Verifica que las API keys estén configuradas.")
    sys.exit(1)

elapsed = time.time() - t0
print(f"  Fase 1 completada en {elapsed:.1f}s")

print("\n  --- Resumen Fase 1 ---")
check("summary es PhaseSummary",
      hasattr(summary, 'phase') and summary.phase == 1)
check(f"total_models > 0 (got {summary.total_models})",
      summary.total_models > 0)
check(f"available >= 0 (got {summary.available})",
      summary.available >= 0)
check(f"unknown >= 0 (got {summary.unknown})",
      summary.unknown >= 0)
check("elapsed_seconds > 0",
      summary.elapsed_seconds > 0)
check("results no vacia",
      len(scanner.results) > 0)

# Verificar que hay modelos de al menos 1 provider real
providers_seen = set(r.provider for r in scanner.results)
print(f"\n  Providers encontrados: {providers_seen}")
check("al menos 1 provider con modelos",
      len(providers_seen) > 0,
      f"providers: {providers_seen}")

# Verificar estructura de resultados
if scanner.results:
    r0 = scanner.results[0]
    check("resultado tiene model_id", bool(r0.model_id))
    check("resultado tiene provider", bool(r0.provider))
    check("resultado tiene status", bool(r0.status))
    check("resultado tiene phase == 1", r0.phase == 1)
    check("resultado tiene context_length (int)",
          isinstance(r0.context_length, int))
    check("resultado tiene is_free (bool)",
          isinstance(r0.is_free, bool))

# Verificar archivo de resultados en disco
from pathlib import Path
scan_file = Path(_pkg_dir) / "data" / "full_scan_results.json"
check("archivo full_scan_results.json existe",
      scan_file.exists(),
      f"path: {scan_file}")
if scan_file.exists():
    try:
        with open(scan_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
        check("JSON tiene 'results'",
              "results" in saved and isinstance(saved["results"], list))
        check("JSON tiene 'phase1_summary'",
              "phase1_summary" in saved)
        if saved.get("results"):
            check("JSON results no vacio",
                  len(saved["results"]) > 0)
    except Exception as e:
        check(f"JSON válido: {e}", False)


# ============================================================================
# PARTE 2: app.py — Endpoints API reales
# ============================================================================
print("\n" + "=" * 70)
print("  PARTE 2: app.py — Endpoints API (FastAPI real)")
print("=" * 70)

try:
    from fastapi.testclient import TestClient
    from model_broker.app import app
except ImportError as e:
    print(f"\n  ERROR: falta dependencia — {e}")
    print("  Ejecuta: pip install fastapi uvicorn httpx")
    sys.exit(1)

print("\n  Iniciando FastAPI con broker real...")
t0 = time.time()
client = TestClient(app)
startup_time = time.time() - t0
print(f"  App iniciada en {startup_time:.1f}s")

# --- Pre-cargar pool (necesario en TestClient) ---
print("\n  --- Precargando pool ---")
client.post("/api/pool/refresh")

# --- 2.1 /api/status ---
print("\n  --- 2.1 GET /api/status ---")
resp = client.get("/api/status")
check(f"/api/status status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    status = resp.json()
    check("status es dict", isinstance(status, dict))
    check("tiene 'pool_size'",
          "pool_size" in status,
          f"keys: {list(status.keys())}")
    check("tiene 'top_models'",
          "top_models" in status)
    check(f"pool_size > 0 (got {status.get('pool_size', 0)})",
          status.get("pool_size", 0) > 0)
    check("tiene 'providers_count'",
          "providers_count" in status)
    check(f"providers_count > 0 (got {status.get('providers_count', 0)})",
          status.get("providers_count", 0) > 0)

# --- 2.2 /api/models ---
print("\n  --- 2.2 GET /api/models ---")
resp = client.get("/api/models")
check(f"/api/models status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    models = resp.json()
    check("models es lista", isinstance(models, list))
    check(f"models no vacia (got {len(models)})",
          len(models) > 0)
    if models:
        m0 = models[0]
        for key in ["model_id", "provider", "health_status",
                     "context_length", "arena_score", "is_free"]:
            check(f"modelo tiene '{key}'",
                  key in m0,
                  f"missing: {key}, got keys: {list(m0.keys())}")

# --- 2.3 /api/models con filtros ---
print("\n  --- 2.3 GET /api/models?free_only=true ---")
resp = client.get("/api/models?free_only=true")
if resp.status_code == 200:
    free = resp.json()
    check("free_only: todos son gratis",
          all(m.get("is_free") for m in free),
          f"got {len(free)} models, some not free")
    check(f"free_only: hay modelos (got {len(free)})",
          len(free) > 0)

print("\n  --- 2.4 GET /api/models?health=available ---")
resp = client.get("/api/models?health=available")
if resp.status_code == 200:
    avail = resp.json()
    check("health=available: todos available",
          all(m.get("health_status") == "available" for m in avail))

print("\n  --- 2.5 GET /api/models?search=claude ---")
resp = client.get("/api/models?search=claude")
if resp.status_code == 200:
    claude = resp.json()
    check("search=claude: resultados contienen 'claude'",
          all("claude" in m.get("model_id", "").lower()
              for m in claude),
          f"got {len(claude)} results")

# --- 2.6 /api/providers ---
print("\n  --- 2.6 GET /api/providers ---")
resp = client.get("/api/providers")
check(f"/api/providers status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    providers = resp.json()
    check("providers es lista", isinstance(providers, list))
    check(f"providers no vacia (got {len(providers)})",
          len(providers) > 0)
    if providers:
        p0 = providers[0]
        for key in ["name", "available", "confidence", "model_count"]:
            check(f"provider tiene '{key}'",
                  key in p0,
                  f"missing: {key}")

# --- 2.7 /api/health ---
print("\n  --- 2.7 GET /api/health ---")
resp = client.get("/api/health")
check(f"/api/health status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    health = resp.json()
    check("health tiene 'pool_summary'",
          "pool_summary" in health)
    check("health tiene 'all_health'",
          "all_health" in health)

# --- 2.8 /api/arena/categories ---
print("\n  --- 2.8 GET /api/arena/categories ---")
resp = client.get("/api/arena/categories")
check(f"/api/arena/categories status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    cats = resp.json()
    check("categories tiene lista",
          "categories" in cats and isinstance(cats["categories"], list))

# --- 2.9 /api/notifications ---
print("\n  --- 2.9 GET /api/notifications ---")
resp = client.get("/api/notifications?n=5")
check(f"/api/notifications status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    notifs = resp.json()
    check("notifications es lista", isinstance(notifs, list))

# --- 2.10 /api/pool/refresh ---
print("\n  --- 2.10 POST /api/pool/refresh ---")
resp = client.post("/api/pool/refresh")
check(f"/api/pool/refresh status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    refresh = resp.json()
    check("refresh tiene 'ok'=True",
          refresh.get("ok") == True)
    check(f"refresh pool_size > 0 (got {refresh.get('pool_size', 0)})",
          refresh.get("pool_size", 0) > 0)

# --- 2.11 /api/arena/refresh ---
print("\n  --- 2.11 POST /api/arena/refresh ---")
resp = client.post("/api/arena/refresh")
check(f"/api/arena/refresh status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    arena = resp.json()
    check("arena refresh tiene 'ok'=True",
          arena.get("ok") == True)
    check("arena refresh tiene 'updated'",
          "updated" in arena)

# --- 2.12 /api/health/flush ---
print("\n  --- 2.12 POST /api/health/flush ---")
resp = client.post("/api/health/flush")
check(f"/api/health/flush status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    flush = resp.json()
    check("flush tiene 'ok'=True",
          flush.get("ok") == True)

# --- 2.13 Página HTML ---
print("\n  --- 2.13 GET / (dashboard HTML) ---")
resp = client.get("/")
check(f"/ status code = 200",
      resp.status_code == 200,
      f"got {resp.status_code}")
if resp.status_code == 200:
    html = resp.text
    check("HTML contiene 'Model Broker'",
          "Model Broker" in html)
    check("HTML contiene <table o class=",
          "<table" in html or "class=" in html,
          "HTML no parece tener estructura")


# ============================================================================
# RESULTADO
# ============================================================================
print()
print("=" * 70)
total = PASS + FAIL
print(f"  RESULTADO: {PASS}/{total} tests PASARON")
print("=" * 70)

if FAIL == 0:
    print("\n  TODOS LOS TESTS PASARON")
else:
    print(f"\n  {FAIL} tests FALLARON")
    sys.exit(1)