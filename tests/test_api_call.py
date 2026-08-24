# apa/tests/test_api_call.py
# Tests de contrato HTTP para POST /api/call
# Ejecutar desde apa/tests/: python test_api_call.py
#
# Validan que el endpoint HTTP cumple el contrato descrito en
# Handoff_APA_MB___Endpoint_api_call.pdf, incluyendo escalado
# y desescalado automatico (delegado a broker.call()).

import sys
import os
import time
import concurrent.futures

# ============================================================================
# Path setup
# ============================================================================
_test_dir = os.path.dirname(os.path.abspath(__file__))
_apa_dir = os.path.dirname(_test_dir)
_project_root = os.path.dirname(_apa_dir)
for _p in [_project_root, _apa_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi.testclient import TestClient
from model_broker.app import app

client = TestClient(app)


# ============================================================================
# Helpers
# ============================================================================

def _post(path, json_data, **kwargs):
    """POST helper con assertion de status code."""
    r = client.post(path, json=json_data, **kwargs)
    return r.status_code, r.json()


def _get(path):
    """GET helper con assertion de status code."""
    r = client.get(path)
    return r.status_code, r.json()


# Response contract fields
_RESPONSE_FIELDS = [
    "content", "success", "error", "model_used", "provider",
    "arena_score", "latency_ms", "cost_usd", "tokens_input",
    "tokens_output", "http_status",
]


# ============================================================================
# Test 1: Llamada con task_type — valida campos del contrato
# ============================================================================
def test_1_call_with_task_type():
    status, data = _post("/api/call", {
        "task_type": "chat",
        "system_prompt": "Eres util.",
        "user_prompt": "Hola mundo",
    })
    assert status == 200, f"Expected 200, got {status}"
    assert isinstance(data, dict)
    assert data.get("success") == False  # Pool vacio en tests
    assert data.get("error") is not None
    for field in _RESPONSE_FIELDS:
        assert field in data, f"Missing field '{field}'"


# ============================================================================
# Test 2: Llamada con model_id prefijado
# ============================================================================
def test_2_call_with_model_id():
    status, data = _post("/api/call", {
        "model_id": "openrouter:anthropic/claude-3-5-sonnet",
        "user_prompt": "Test",
    })
    assert status == 200, f"Expected 200, got {status}"
    assert "model_used" in data
    assert "provider" in data


# ============================================================================
# Test 3: Parametros opcionales se pasan correctamente
# ============================================================================
def test_3_optional_params():
    status, data = _post("/api/call", {
        "task_type": "coding",
        "user_prompt": "Escribe un hola mundo en Python",
        "max_tokens": 500,
        "temperature": 0.9,
        "max_fallbacks": 0,
    })
    assert status == 200, f"Expected 200, got {status}"
    assert isinstance(data, dict)
    # Sin providers reales, success=False es esperado
    assert data.get("success") == False


# ============================================================================
# Test 4: estimated_tokens y priority v7.1 no causan error
# ============================================================================
def test_4_v71_params():
    status, data = _post("/api/call", {
        "task_type": "generation",
        "user_prompt": "Genera algo",
        "estimated_tokens": 16000,
        "priority": "latency",
    })
    assert status == 200, f"Expected 200, got {status}"
    # No debe causar error interno
    assert data.get("error") is not None or data.get("success") is not None


# ============================================================================
# Test 5: Pool vacio — success=False con HTTP 200
# ============================================================================
def test_5_empty_pool():
    status, data = _post("/api/call", {
        "task_type": "planning",
        "user_prompt": "Planifica algo",
    })
    assert status == 200, f"Pool vacio debe retornar 200, got {status}"
    assert data.get("success") == False
    assert len(data.get("error", "")) > 0, "Error debe ser descriptivo"


# ============================================================================
# Test 6: Body invalido — HTTP 400/422
# ============================================================================
def test_6_invalid_body():
    # 6a: JSON invalido
    r = client.post("/api/call",
                     data="no es json",
                     headers={"Content-Type": "application/json"})
    assert r.status_code == 400, f"JSON invalido debe ser 400, got {r.status_code}"

    # 6b: Sin campos requeridos
    r = client.post("/api/call", json={"user_prompt": "hola"})
    assert r.status_code == 400, f"Sin task_type debe ser 400, got {r.status_code}"
    data = r.json()
    assert "task_type" in data.get("error", ""), \
        f"Error debe mencionar task_type: {data.get('error')}"


# ============================================================================
# Test 7: Concurrencia — 3 llamadas simultaneas
# ============================================================================
def test_7_concurrency():
    def _post_call(idx):
        r = client.post("/api/call", json={
            "task_type": "chat", "user_prompt": f"Concurrent {idx}",
        })
        return r.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futures = [ex.submit(_post_call, i) for i in range(3)]
        results = [f.result() for f in futures]

    assert len(results) == 3
    assert all(s == 200 for s in results), f"Not all 200: {results}"


# ============================================================================
# Test 8: Timeout — no bloquea FastAPI
# ============================================================================
def test_8_timeout():
    t0 = time.time()
    r = client.post("/api/call", json={
        "task_type": "chat", "user_prompt": "timeout test",
        "max_fallbacks": 0,
    }, timeout=5.0)
    elapsed = time.time() - t0
    assert elapsed < 3.0, f"Took too long: {elapsed:.2f}s"
    assert r.status_code == 200


# ============================================================================
# Test 9: Escalado y desescalado documentados
# ============================================================================
def test_9_escalation_documented():
    """Verifica que el endpoint documenta que delega escalado/desescalado
    a broker.call(). El consumer no necesita implementar logica de
    reintentos — MB lo hace internamente."""
    from model_broker.app import api_call
    doc = api_call.__doc__ or ""
    assert "escalado" in doc.lower(), "Endpoint debe documentar escalado"
    assert "desescalado" in doc.lower(), "Endpoint debe documentar desescalado"
    # Verificar que broker.call() tambien lo documenta
    from model_broker.broker import ModelBroker
    call_doc = ModelBroker.call.__doc__ or ""
    assert "reintent" in call_doc.lower() or "fallback" in call_doc.lower(), \
        "broker.call() debe documentar reintentos/fallback"


# ============================================================================
# Test 10: Response fields coinciden con contrato del Handoff
# ============================================================================
def test_10_response_contract():
    """Valida que todos los campos del contrato de respuesta estan presentes
    y tienen el tipo correcto."""
    status, data = _post("/api/call", {
        "task_type": "evaluation",
        "user_prompt": "Evalua esto",
    })
    assert status == 200
    # Tipos
    assert isinstance(data.get("content"), str)
    assert isinstance(data.get("success"), bool)
    assert isinstance(data.get("model_used"), str)
    assert isinstance(data.get("latency_ms"), int)
    assert isinstance(data.get("tokens_input"), int)
    assert isinstance(data.get("tokens_output"), int)
    # Nullable
    assert data.get("error") is None or isinstance(data.get("error"), str)
    assert data.get("provider") is None or isinstance(data.get("provider"), str)
    assert data.get("arena_score") is None or isinstance(data.get("arena_score"), (int, float))
    assert data.get("http_status") is None or isinstance(data.get("http_status"), int)


# ============================================================================
# Runner standalone
# ============================================================================

def run_all_tests():
    """Ejecuta todos los tests y reporta resultados."""
    tests = [
        ("Test 1: Llamada con task_type", test_1_call_with_task_type),
        ("Test 2: Llamada con model_id", test_2_call_with_model_id),
        ("Test 3: Parametros opcionales", test_3_optional_params),
        ("Test 4: estimated_tokens/priority v7.1", test_4_v71_params),
        ("Test 5: Pool vacio", test_5_empty_pool),
        ("Test 6: Body invalido", test_6_invalid_body),
        ("Test 7: Concurrencia", test_7_concurrency),
        ("Test 8: Timeout/no bloqueo", test_8_timeout),
        ("Test 9: Escalado documentado", test_9_escalation_documented),
        ("Test 10: Response contract", test_10_response_contract),
    ]

    passed = 0
    failed = 0

    print("=" * 60)
    print("  test_api_call.py — Tests de contrato HTTP POST /api/call")
    print("  10 tests")
    print("=" * 60)

    for name, test_fn in tests:
        try:
            test_fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name} — {e}")
            failed += 1

    print()
    print("=" * 60)
    total = passed + failed
    print(f"  RESULTADO: {passed}/{total} tests PASARON")
    print("=" * 60)

    if failed > 0:
        print(f"\n  {failed} tests FALLARON")
        return False
    else:
        print("\n  TODOS LOS TESTS PASARON")
        return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
