#!/usr/bin/env python3
# model_broker/tests/test_pool.py
#
# Tests reutilizables para model_broker/pool.py
# Cubre: PoolEntry, composite keys, HealthStatus, 3-layer ranking,
#        get_ranked_entries, mark_* operations, free_first,
#        get_best_for_context, reset_transient_statuses,
#        mark_provider_paid_models, mark_provider_rate_limited,
#        get_context_report, get_entries_by_status.
#
# Reutiliza logica de:
#   - apa/tests/test_pool_armeses_diagnostico.py (logica de pool)
#   - apa/tests/test_pool_refresh.py (estructura de verificacion)
#
# Modo: 100% mock (sin APIs, sin red).
#
# Ejecucion:
#   python -m model_broker.tests.test_pool
#   python model_broker/tests/test_pool.py

import sys
import os
import time

# Asegurar que model_broker es importable
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

from model_broker.pool import (
    Pool,
    PoolEntry,
    HealthStatus,
    VALID_HEALTH_STATUSES,
    pool,
)

# ============================================================================
# Infraestructura de test
# ============================================================================
PASS = 0
FAIL = 0
RESULTS = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        RESULTS.append((name, True, ""))
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        RESULTS.append((name, False, detail))
        print(f"  [FAIL] {name} -- {detail}")


def _make_entry(provider: str, model_id: str, **kwargs) -> PoolEntry:
    """Factory helper para crear PoolEntry de prueba."""
    defaults = {
        "context_length": 8192,
        "is_free": False,
        "arena_score": 70.0,
        "provider_confidence": 70.0,
        "health_status": "unknown",
    }
    defaults.update(kwargs)
    return PoolEntry(provider=provider, model_id=model_id, **defaults)


# ============================================================================
# 1. PoolEntry y composite key
# ============================================================================
def test_pool_entry_composite_key():
    """P-1: Composite key (provider, model_id) funciona correctamente."""
    print("\n  --- 1. PoolEntry y composite key ---")

    e1 = _make_entry("openrouter", "anthropic/claude-opus-4-6")
    e2 = _make_entry("anthropic", "claude-opus-4-6")
    e3 = _make_entry("openrouter", "openai/gpt-4o")

    check("e1 composite_key = ('openrouter', 'anthropic/claude-opus-4-6')",
          e1.composite_key == ("openrouter", "anthropic/claude-opus-4-6"))

    check("e1 != e2 (mismo modelo, distinto provider)",
          e1.composite_key != e2.composite_key)

    check("e1 != e3 (mismo provider, distinto modelo)",
          e1.composite_key != e3.composite_key)

    check("PoolEntry dataclass se crea correctamente",
          e1.provider == "openrouter" and e1.model_id == "anthropic/claude-opus-4-6")


# ============================================================================
# 2. Pool CRUD basico
# ============================================================================
def test_pool_crud():
    """Pool: agregar, obtener, eliminar entries."""
    print("\n  --- 2. Pool CRUD basico ---")

    p = Pool()
    e1 = _make_entry("openrouter", "claude-opus-4-6", arena_score=90.0)
    e2 = _make_entry("anthropic", "claude-opus-4-6", arena_score=90.0)
    e3 = _make_entry("groq", "llama-3.1-8b", arena_score=60.0)

    check("Pool vacio al inicio", p.size() == 0)

    p.add_entry(e1)
    p.add_entry(e2)
    p.add_entry(e3)
    check("Pool tiene 3 entries tras agregar", p.size() == 3)

    got = p.get_entry("openrouter", "claude-opus-4-6")
    check("get_entry retorna la entry correcta",
          got is not None and got.arena_score == 90.0)

    got_none = p.get_entry("inexistente", "modelo")
    check("get_entry retorna None para inexistente", got_none is None)

    removed = p.remove_entry("groq", "llama-3.1-8b")
    check("remove_entry retorna True y elimina", removed and p.size() == 2)

    removed_again = p.remove_entry("groq", "llama-3.1-8b")
    check("remove_entry retorna False para ya eliminado", not removed_again)

    all_entries = p.get_all_entries()
    check("get_all_entries retorna lista de PoolEntry",
          len(all_entries) == 2 and all(isinstance(e, PoolEntry) for e in all_entries))


# ============================================================================
# 3. HealthStatus enum
# ============================================================================
def test_health_status():
    """HealthStatus enum tiene los estados correctos."""
    print("\n  --- 3. HealthStatus enum ---")

    check("AVAILABLE existe", hasattr(HealthStatus, "AVAILABLE"))
    check("RATE_LIMITED existe", hasattr(HealthStatus, "RATE_LIMITED"))
    check("FAILED existe", hasattr(HealthStatus, "FAILED"))
    check("PAYMENT_REQUIRED existe", hasattr(HealthStatus, "PAYMENT_REQUIRED"))
    check("TEMPORARILY_UNAVAILABLE existe", hasattr(HealthStatus, "TEMPORARILY_UNAVAILABLE"))
    check("UNKNOWN existe", hasattr(HealthStatus, "UNKNOWN"))

    check("HealthStatus.AVAILABLE.value == 'available'",
          HealthStatus.AVAILABLE.value == "available")

    check("VALID_HEALTH_STATUSES tiene 6 estados",
          len(VALID_HEALTH_STATUSES) == 6)


# ============================================================================
# 4. Operaciones de salud (mark_*)
# ============================================================================
def test_mark_operations():
    """mark_available, mark_failed, mark_rate_limited, mark_payment_required."""
    print("\n  --- 4. Operaciones de salud ---")

    p = Pool()
    e1 = _make_entry("openrouter", "model-a")
    e2 = _make_entry("openrouter", "model-b")
    e3 = _make_entry("anthropic", "model-c")
    p.add_entry(e1)
    p.add_entry(e2)
    p.add_entry(e3)

    # mark_available
    p.mark_available("openrouter", "model-a")
    got = p.get_entry("openrouter", "model-a")
    check("mark_available: status = 'available'",
          got.health_status == "available" and got.verified_at is not None)

    # mark_failed no sobreescribe available
    p.mark_failed("openrouter", "model-a")
    got = p.get_entry("openrouter", "model-a")
    check("mark_failed NO sobreescribe 'available'",
          got.health_status == "available")

    # mark_failed en unknown
    p.mark_failed("openrouter", "model-b")
    got = p.get_entry("openrouter", "model-b")
    check("mark_failed: unknown -> 'failed'",
          got.health_status == "failed")

    # mark_rate_limited en unknown
    p.mark_rate_limited("anthropic", "model-c")
    got = p.get_entry("anthropic", "model-c")
    check("mark_rate_limited: unknown -> 'rate_limited'",
          got.health_status == "rate_limited")

    # mark_payment_required en unknown
    p2 = Pool()
    e4 = _make_entry("anthropic", "model-d")
    p2.add_entry(e4)
    p2.mark_payment_required("anthropic", "model-d")
    got = p2.get_entry("anthropic", "model-d")
    check("mark_payment_required: unknown -> 'payment_required'",
          got.health_status == "payment_required")


# ============================================================================
# 5. mark_provider_paid_models (cascada 402)
# ============================================================================
def test_mark_provider_paid_models():
    """v1.2: Marcar todos los modelos de pago de un provider."""
    print("\n  --- 5. mark_provider_paid_models ---")

    p = Pool()
    p.add_entry(_make_entry("anthropic", "claude-opus-4-6", is_free=False, health_status="unknown"))
    p.add_entry(_make_entry("anthropic", "claude-sonnet-4", is_free=False, health_status="unknown"))
    p.add_entry(_make_entry("anthropic", "claude-haiku", is_free=False, health_status="available"))
    p.add_entry(_make_entry("openrouter", "free-model", is_free=True, health_status="unknown"))

    marked = p.mark_provider_paid_models("anthropic")
    check("Se marcaron 2 modelos de pago (no el available ni el free)",
          marked == 2)

    check("claude-opus-4-6 -> payment_required",
          p.get_entry("anthropic", "claude-opus-4-6").health_status == "payment_required")

    check("claude-sonnet-4 -> payment_required",
          p.get_entry("anthropic", "claude-sonnet-4").health_status == "payment_required")

    check("claude-haiku sigue available (no se sobreescribe)",
          p.get_entry("anthropic", "claude-haiku").health_status == "available")

    check("free-model de otro provider no afectado",
          p.get_entry("openrouter", "free-model").health_status == "unknown")


# ============================================================================
# 6. mark_provider_rate_limited (cascada 429)
# ============================================================================
def test_mark_provider_rate_limited():
    """v1.3: Marcar modelos FREE de un provider como temporarily_unavailable."""
    print("\n  --- 6. mark_provider_rate_limited ---")

    p = Pool()
    p.add_entry(_make_entry("openrouter", "free-1", is_free=True, health_status="unknown"))
    p.add_entry(_make_entry("openrouter", "free-2", is_free=True, health_status="unknown"))
    p.add_entry(_make_entry("openrouter", "paid-1", is_free=False, health_status="unknown"))
    p.add_entry(_make_entry("openrouter", "available-free", is_free=True, health_status="available"))

    marked = p.mark_provider_rate_limited("openrouter", cooldown_seconds=120)
    check("Se marcaron 2 modelos free (no el paid ni el available)",
          marked == 2)

    check("free-1 -> temporarily_unavailable",
          p.get_entry("openrouter", "free-1").health_status == "temporarily_unavailable")

    check("free-2 -> temporarily_unavailable",
          p.get_entry("openrouter", "free-2").health_status == "temporarily_unavailable")

    check("paid-1 no afectado",
          p.get_entry("openrouter", "paid-1").health_status == "unknown")

    check("available-free no afectado",
          p.get_entry("openrouter", "available-free").health_status == "available")


# ============================================================================
# 7. reset_transient_statuses
# ============================================================================
def test_reset_transient_statuses():
    """v1.4: Resetear rate_limited y temporarily_unavailable a unknown."""
    print("\n  --- 7. reset_transient_statuses ---")

    p = Pool()
    p.add_entry(_make_entry("p", "m1", health_status="rate_limited"))
    p.add_entry(_make_entry("p", "m2", health_status="temporarily_unavailable"))
    p.add_entry(_make_entry("p", "m3", health_status="failed"))
    p.add_entry(_make_entry("p", "m4", health_status="payment_required"))
    p.add_entry(_make_entry("p", "m5", health_status="available"))

    reset_count = p.reset_transient_statuses()
    check("Se resetearon 2 entries (rate_limited + temporarily_unavailable)",
          reset_count == 2)

    check("m1 -> unknown", p.get_entry("p", "m1").health_status == "unknown")
    check("m2 -> unknown", p.get_entry("p", "m2").health_status == "unknown")
    check("m3 sigue failed (permanente)",
          p.get_entry("p", "m3").health_status == "failed")
    check("m4 sigue payment_required (permanente)",
          p.get_entry("p", "m4").health_status == "payment_required")
    check("m5 sigue available",
          p.get_entry("p", "m5").health_status == "available")


# ============================================================================
# 8. 3-Layer Ranking (P-3)
# ============================================================================
def test_3_layer_ranking():
    """P-3: Ranking por composite_score (APA > Arena > Confidence)."""
    print("\n  --- 8. 3-Layer Ranking ---")

    p = Pool()
    p.add_entry(_make_entry("openrouter", "model-a", arena_score=90.0, provider_confidence=70.0))
    p.add_entry(_make_entry("anthropic", "model-b", arena_score=80.0, provider_confidence=90.0))
    p.add_entry(_make_entry("groq", "model-c", arena_score=60.0, provider_confidence=60.0))

    ranked = p.get_ranked_entries()
    check("3 entries rankeadas", len(ranked) == 3)

    # composite_score: model-a = 0.6*90 + 0.4*70 = 82.0
    #                   model-b = 0.6*80 + 0.4*90 = 84.0
    #                   model-c = 0.6*60 + 0.4*60 = 60.0
    check("Orden: model-b (84) > model-a (82) > model-c (60)",
          ranked[0].model_id == "model-b" and
          ranked[1].model_id == "model-a" and
          ranked[2].model_id == "model-c")


# ============================================================================
# 9. payment_required tiene score 0
# ============================================================================
def test_payment_required_score_zero():
    """payment_required no aparece en ranking (score=0)."""
    print("\n  --- 9. payment_required score=0 ---")

    p = Pool()
    p.add_entry(_make_entry("anthropic", "paid-model", arena_score=95.0, health_status="payment_required"))
    p.add_entry(_make_entry("groq", "free-model", arena_score=60.0, health_status="available"))

    ranked = p.get_ranked_entries()
    check("Ranked tiene 2 entries", len(ranked) == 2)
    check("free-model primero (score 60 > 0)",
          ranked[0].model_id == "free-model")
    check("paid-model ultimo (score=0 por payment_required)",
          ranked[-1].model_id == "paid-model")


# ============================================================================
# 10. free_first ranking (v1.5)
# ============================================================================
def test_free_first_ranking():
    """v1.5: free_first ordena modelos gratuitos antes que de pago."""
    print("\n  --- 10. free_first ranking ---")

    p = Pool()
    # Todos unknown: de pago con score alto, free con score bajo
    p.add_entry(_make_entry("anthropic", "opus", arena_score=95.0, is_free=False, health_status="unknown"))
    p.add_entry(_make_entry("groq", "llama3", arena_score=65.0, is_free=True, health_status="unknown"))
    p.add_entry(_make_entry("openrouter", "gpt4o", arena_score=90.0, is_free=False, health_status="unknown"))

    ranked_free_first = p.get_ranked_entries(free_first=True)
    check("free_first: primer modelo es gratuito (llama3)",
          ranked_free_first[0].model_id == "llama3" and ranked_free_first[0].is_free)

    # Sin free_first: ranking puro por score
    ranked_normal = p.get_ranked_entries(free_first=False)
    check("sin free_first: primer modelo es opus (score 95)",
          ranked_normal[0].model_id == "opus")


# ============================================================================
# 11. get_ranked_entries con filtros
# ============================================================================
def test_ranked_filters():
    """Filtros: only_available, exclude_statuses, min_context, max_context."""
    print("\n  --- 11. get_ranked_entries filtros ---")

    p = Pool()
    p.add_entry(_make_entry("p", "avail", arena_score=80.0, health_status="available", context_length=128000))
    p.add_entry(_make_entry("p", "unknown", arena_score=70.0, health_status="unknown", context_length=8192))
    p.add_entry(_make_entry("p", "failed", arena_score=90.0, health_status="failed", context_length=32000))
    p.add_entry(_make_entry("p", "small-ctx", arena_score=50.0, health_status="available", context_length=4000))

    # only_available
    avail = p.get_ranked_entries(only_available=True)
    check("only_available: 2 entries (avail + small-ctx)",
          len(avail) == 2)

    # exclude_statuses
    excl = p.get_ranked_entries(exclude_statuses=["failed", "unknown"])
    check("exclude failed+unknown: 2 entries",
          len(excl) == 2)

    # min_context
    min_ctx = p.get_ranked_entries(min_context=16000)
    check("min_context=16000: 2 entries (avail 128k + failed 32k)",
          len(min_ctx) == 2)

    # max_context
    max_ctx = p.get_ranked_entries(max_context=10000)
    check("max_context=10000: 2 entries (unknown 8k + small-ctx 4k)",
          len(max_ctx) == 2)

    # min_context por task_type
    planning = p.get_ranked_entries(task_type="planning")
    check("task_type='planning' aplica min_context=16000 implicitamente",
          len(planning) == 2)

    coding = p.get_ranked_entries(task_type="coding")
    check("task_type='coding' aplica min_context=4000 implicitamente",
          len(coding) == 4)


# ============================================================================
# 12. task_score por categoria Arena (v1.1)
# ============================================================================
def test_task_score():
    """task_score usa arena_scores por categoria si esta disponible."""
    print("\n  --- 12. task_score por categoria ---")

    e = _make_entry("openrouter", "coding-model",
                    arena_score=70.0, provider_confidence=70.0,
                    arena_scores={"coding": 92.0, "general": 70.0})

    # coding task: usa arena_scores["coding"] = 92.0
    # score = 0.6 * 92 + 0.4 * 70 = 55.2 + 28 = 83.2
    coding_score = e.task_score("coding")
    check("task_score('coding') usa categoria coding = 83.2",
          abs(coding_score - 83.2) < 0.01)

    # planning task: no tiene hard_prompts, usa composite_score
    # composite = 0.6 * 70 + 0.4 * 70 = 70.0
    planning_score = e.task_score("planning")
    check("task_score('planning') fallback a composite = 70.0",
          abs(planning_score - 70.0) < 0.01)

    # Sin task_type: usa composite_score
    default_score = e.task_score(None)
    check("task_score(None) = composite = 70.0",
          abs(default_score - 70.0) < 0.01)

# ============================================================================
# 13. get_best_for_context (v1.6)
# ============================================================================
def test_get_best_for_context():
    """v1.6: Seleccionar mejor modelo con capacidad de contexto suficiente."""
    print("\n  --- 13. get_best_for_context ---")

    # Test A: contexto suficiente — elige el de mayor score
    pa = Pool()
    pa.add_entry(_make_entry("t13a", "lo", arena_score=50.0, context_length=4000))
    pa.add_entry(_make_entry("t13a", "hi", arena_score=70.0, context_length=32000))
    best_a = pa.get_best_for_context(required_context=16000)
    check("ctx>=16k: elige hi (score 70, ctx 32k)",
          best_a is not None and best_a.context_length == 32000)

    # Test B: contexto insuficiente para todos — retorna mayor ctx
    pb = Pool()
    pb.add_entry(_make_entry("t13b", "sm", arena_score=80.0, context_length=8000))
    pb.add_entry(_make_entry("t13b", "lg", arena_score=60.0, context_length=128000))
    best_b = pb.get_best_for_context(required_context=999999)
    check("ctx excede todos: retorna lg (mayor ctx 128k)",
          best_b is not None and best_b.context_length == 128000)

    # Test C: exclude_entry de-escalado
    pc = Pool()
    pc.add_entry(_make_entry("t13c", "lo", arena_score=50.0, context_length=4000))
    pc.add_entry(_make_entry("t13c", "hi", arena_score=70.0, context_length=32000))
    pc.add_entry(_make_entry("t13c", "lg", arena_score=60.0, context_length=128000))
    best_c = pc.get_best_for_context(
        required_context=16000,
        exclude_entry=("t13c", "hi"))
    check("excluyendo hi: elige lg (ctx 128k, unico con ctx>=16k)",
          best_c is not None and best_c.context_length == 128000)



# ============================================================================
# 14. get_entries_by_status y get_working_entries
# ============================================================================
def test_queries():
    """Consultas por estado y entries funcionales."""
    print("\n  --- 14. Consultas por estado ---")

    p = Pool()
    p.add_entry(_make_entry("p", "a", health_status="available"))
    p.add_entry(_make_entry("p", "b", health_status="failed"))
    p.add_entry(_make_entry("p", "c", health_status="available"))
    p.add_entry(_make_entry("p", "d", health_status="unknown"))

    avail = p.get_available_entries()
    check("get_available_entries: 2 entries",
          len(avail) == 2)

    working = p.get_working_entries()
    check("get_working_entries: 2 entries (available)",
          len(working) == 2)

    failed = p.get_entries_by_status("failed")
    check("get_entries_by_status('failed'): 1 entry",
          len(failed) == 1 and failed[0].model_id == "b")


# ============================================================================
# 15. get_context_report
# ============================================================================
def test_context_report():
    """v1.6: Reporte de capacidades de contexto."""
    print("\n  --- 15. get_context_report ---")

    p = Pool()
    p.add_entry(_make_entry("p", "a", context_length=4000, health_status="available"))
    p.add_entry(_make_entry("p", "b", context_length=128000, health_status="unknown"))
    p.add_entry(_make_entry("p", "c", context_length=32000, health_status="available"))

    report = p.get_context_report()
    check("report['total'] == 3", report["total"] == 3)
    check("report['available'] == 2", report["available"] == 2)
    check("report['max_context'] == 128000", report["max_context"] == 128000)
    check("report['min_context'] == 4000", report["min_context"] == 4000)
    check("report tiene clave 'contexts'",
          "contexts" in report and isinstance(report["contexts"], dict))


# ============================================================================
# 16. get_entries_for_model (mismo modelo en multiples providers)
# ============================================================================
def test_entries_for_model():
    """P-1: Mismo modelo en varios providers retorna multiples entries."""
    print("\n  --- 16. get_entries_for_model ---")

    p = Pool()
    p.add_entry(_make_entry("openrouter", "claude-opus-4-6", arena_score=85.0))
    p.add_entry(_make_entry("anthropic", "claude-opus-4-6", arena_score=90.0))
    p.add_entry(_make_entry("groq", "llama-3.1-8b", arena_score=60.0))

    entries = p.get_entries_for_model("claude-opus-4-6")
    check("2 entries para claude-opus-4-6 (openrouter + anthropic)",
          len(entries) == 2)

    providers = {e.provider for e in entries}
    check("Providers son openrouter y anthropic",
          providers == {"openrouter", "anthropic"})


# ============================================================================
# 17. Pool singleton
# ============================================================================
def test_pool_singleton():
    """El pool es un singleton global."""
    print("\n  --- 17. Pool singleton ---")

    from model_broker.pool import pool as p1
    from model_broker.pool import pool as p2
    check("pool importado 2 veces es el mismo objeto",
          p1 is p2)


# ============================================================================
# 18. effective_apa_score fallback
# ============================================================================
def test_effective_apa_score():
    """effective_apa_score: APA > Arena > Confidence."""
    print("\n  --- 18. effective_apa_score fallback ---")

    e1 = _make_entry("p", "m1", apa_score=99.0, arena_score=80.0, provider_confidence=70.0)
    check("Con APA score: usa APA = 99.0",
          e1.effective_apa_score == 99.0)

    e2 = _make_entry("p", "m2", apa_score=None, arena_score=80.0, provider_confidence=70.0)
    check("Sin APA score: usa Arena = 80.0",
          e2.effective_apa_score == 80.0)

    e3 = _make_entry("p", "m3", apa_score=None, arena_score=None, provider_confidence=60.0)
    check("Sin Arena: usa Confidence = 60.0",
          e3.effective_apa_score == 60.0)


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  model_broker/tests/test_pool.py")
    print("  Tests de pool.py: CRUD, ranking, salud, free_first, contexto")
    print("=" * 70)

    test_pool_entry_composite_key()
    test_pool_crud()
    test_health_status()
    test_mark_operations()
    test_mark_provider_paid_models()
    test_mark_provider_rate_limited()
    test_reset_transient_statuses()
    test_3_layer_ranking()
    test_payment_required_score_zero()
    test_free_first_ranking()
    test_ranked_filters()
    test_task_score()
    test_get_best_for_context()
    test_queries()
    test_context_report()
    test_entries_for_model()
    test_pool_singleton()
    test_effective_apa_score()

    print("\n" + "=" * 70)
    total = PASS + FAIL
    print(f"  RESULTADO: {PASS}/{total} tests PASARON")
    if FAIL > 0:
        print(f"  {FAIL} tests FALLARON")
    print("=" * 70)

    if FAIL > 0:
        print("\n  DETALLE DE FALLOS:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"    - {name}: {detail}")
        sys.exit(1)
    else:
        print("\n  TODOS LOS TESTS PASARON")
        sys.exit(0)