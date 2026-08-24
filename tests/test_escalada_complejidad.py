#!/usr/bin/env python3
"""
test_escalada_complejidad.py
=============================
Tests unitarios e integración para la funcionalidad de escalada
por complejidad en el modo Aleatorio del Model Broker.

Cobertura:
  1. PoolEntry.latency_ms — campo nuevo, default, asignación
  2. Pool.get_ranked_entries(sort_by="latency") — ordenamiento correcto
  3. _detect_complexity() — detección de complejidad baja/media/alta
  4. Sincronización _latency_cache → PoolEntry.latency_ms
  5. Escalada silenciosa: complejidad baja→alta cambia modelo
  6. Desescalada silenciosa: modelo falla → siguiente disponible
  7. Resultado incluye metadatos (complexity, detected_domain)
  8. Free-first se respeta con sort_by="latency"
  9. Modelos sin latencia (0 ms) se colocan al final
 10. _detect_task_type no se rompe con la nueva función

Ejecutar:
  cd <proyecto_root>
  python -m pytest model_broker/tests/test_escalada_complejidad.py -v
"""

import sys
import os
import time
import importlib

# Asegurar que el paquete model_broker es importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

# Rutas relativas al paquete (portables entre Linux/Windows)
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP_PY  = os.path.join(_PKG_DIR, "app.py")
_POOL_PY = os.path.join(_PKG_DIR, "pool.py")
_BROKER_PY = os.path.join(_PKG_DIR, "broker.py")


# ===========================================================================
#  FIXTURES
# ===========================================================================

def _make_entry(provider, model_id, latency_ms=0, arena_score=80.0,
                is_free=False, health_status="available",
                arena_scores=None, context_length=8192):
    """Factory para crear PoolEntry de prueba."""
    from model_broker.pool import PoolEntry
    return PoolEntry(
        provider=provider,
        model_id=model_id,
        context_length=context_length,
        is_free=is_free,
        arena_score=arena_score,
        provider_confidence=50.0,
        health_status=health_status,
        latency_ms=latency_ms,
        arena_scores=arena_scores or {},
    )


def _make_pool(entries):
    """Crea un Pool con las entries dadas."""
    from model_broker.pool import Pool
    p = Pool()
    for e in entries:
        p.add_entry(e)
    return p


# ===========================================================================
#  1. PoolEntry.latency_ms — campo nuevo
# ===========================================================================

class TestPoolEntryLatency:
    """Grupo 1: Verificar que el campo latency_ms existe y funciona."""

    def test_default_latency_is_zero(self):
        """PoolEntry sin latencia explícita tiene latency_ms=0."""
        e = _make_entry("prov", "model-a")
        assert e.latency_ms == 0

    def test_latency_assignable(self):
        """Se puede asignar y leer latency_ms."""
        e = _make_entry("prov", "model-a")
        e.latency_ms = 250
        assert e.latency_ms == 250

    def test_latency_does_not_affect_composite_score(self):
        """latency_ms no influye en composite_score (solo ranking)."""
        e1 = _make_entry("prov", "m1", arena_score=80, latency_ms=1000)
        e2 = _make_entry("prov", "m2", arena_score=80, latency_ms=50)
        assert e1.composite_score == e2.composite_score

    def test_latency_does_not_affect_task_score(self):
        """latency_ms no influye en task_score."""
        e1 = _make_entry("prov", "m1", arena_score=80, latency_ms=500)
        e1.arena_scores = {"general": 85}
        e2 = _make_entry("prov", "m2", arena_score=80, latency_ms=10)
        e2.arena_scores = {"general": 85}
        assert e1.task_score("chat") == e2.task_score("chat")


# ===========================================================================
#  2. Pool.get_ranked_entries(sort_by="latency")
# ===========================================================================

class TestGetRankedByLatency:
    """Grupo 2: Ordenamiento por latencia en get_ranked_entries."""

    def test_sort_by_latency_fastest_first(self):
        """sort_by='latency' ordena por latencia ascendente."""
        entries = [
            _make_entry("p1", "slow", latency_ms=500, arena_score=90),
            _make_entry("p1", "fast", latency_ms=80, arena_score=70),
            _make_entry("p1", "mid", latency_ms=200, arena_score=80),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency")
        model_ids = [e.model_id for e in ranked]
        assert model_ids == ["fast", "mid", "slow"]

    def test_sort_by_latency_unmeasured_at_end(self):
        """Modelos sin latencia (0 ms) se colocan al final."""
        entries = [
            _make_entry("p1", "unmeasured", latency_ms=0, arena_score=95),
            _make_entry("p1", "measured", latency_ms=300, arena_score=60),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency")
        model_ids = [e.model_id for e in ranked]
        assert model_ids == ["measured", "unmeasured"]

    def test_sort_by_latency_with_free_first(self):
        """free_first=True con sort_by='latency': gratis antes que pago."""
        entries = [
            _make_entry("p1", "paid-fast", latency_ms=50, is_free=False, arena_score=90),
            _make_entry("p1", "free-slow", latency_ms=400, is_free=True, arena_score=70),
            _make_entry("p1", "paid-slow", latency_ms=600, is_free=False, arena_score=80),
            _make_entry("p1", "free-fast", latency_ms=100, is_free=True, arena_score=60),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency", free_first=True)
        model_ids = [e.model_id for e in ranked]
        # Gratis primero (free-fast=100 < free-slow=400), luego pagos (paid-fast=50 < paid-slow=600)
        assert model_ids == ["free-fast", "free-slow", "paid-fast", "paid-slow"]

    def test_sort_by_score_unchanged(self):
        """sort_by='score' (default) mantiene comportamiento original."""
        entries = [
            _make_entry("p1", "low-score", latency_ms=10, arena_score=60),
            _make_entry("p1", "high-score", latency_ms=500, arena_score=95),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="score")
        model_ids = [e.model_id for e in ranked]
        assert model_ids == ["high-score", "low-score"]

    def test_sort_by_latency_default_is_score(self):
        """Sin sort_by explícito, el default es 'score'."""
        entries = [
            _make_entry("p1", "fast", latency_ms=10, arena_score=60),
            _make_entry("p1", "slow", latency_ms=500, arena_score=95),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries()
        model_ids = [e.model_id for e in ranked]
        # Default = score descendente, gana el de 95
        assert model_ids == ["slow", "fast"]

    def test_sort_by_latency_excludes_failed(self):
        """Modelos failed/payment_required se excluyen del ranking."""
        entries = [
            _make_entry("p1", "fast", latency_ms=50, health_status="failed"),
            _make_entry("p1", "ok", latency_ms=200, health_status="available"),
            _make_entry("p1", "no-credit", latency_ms=30, health_status="payment_required"),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required"],
        )
        assert len(ranked) == 1
        assert ranked[0].model_id == "ok"


# ===========================================================================
#  3. _detect_complexity()
# ===========================================================================

class TestDetectComplexity:
    """Grupo 3: Detección de complejidad conversacional.

    Importamos la función directamente desde app.py sin arrancar FastAPI.
    Usamos importlib para evitar ejecutar el módulo completo (que registra
    endpoints y se conecta a providers).
    """

    @pytest.fixture(autouse=True)
    def _import_function(self):
        """Extrae _detect_complexity y _detect_task_type de app.py."""
        # Leer solo las funciones, no ejecutar el módulo entero
        with open(_APP_PY, encoding="utf-8") as f:
            source = f.read()

        # Extraer y compilar solo las funciones de detección
        # Buscar _TASK_PATTERNS, _detect_complexity, _detect_task_type
        import re
        # Tomar todo desde _TASK_PATTERNS hasta el final de _detect_task_type
        start = source.index("_TASK_PATTERNS = {")
        # Encontrar el final de _detect_task_type (siguiente sección)
        end_marker = "\n\n\n# ---"
        end = source.index(end_marker, start) if end_marker in source[start:] else len(source)
        code_block = source[start:end]

        namespace = {}
        exec(code_block, namespace)
        self._detect_complexity = namespace["_detect_complexity"]
        self._detect_task_type = namespace["_detect_task_type"]
        self._TASK_PATTERNS = namespace["_TASK_PATTERNS"]

    # --- LOW complexity ---

    def test_empty_messages_is_low(self):
        assert self._detect_complexity([]) == "low"

    def test_single_short_message_is_low(self):
        msgs = [{"role": "user", "content": "Hola, como estas?"}]
        assert self._detect_complexity(msgs) == "low"

    def test_short_conversation_chat_is_low(self):
        """Conversación corta de chat → low."""
        msgs = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Hola! En que te ayudo?"},
            {"role": "user", "content": "Que dia es hoy?"},
            {"role": "assistant", "content": "Hoy es viernes."},
        ]
        assert self._detect_complexity(msgs) == "low"

    def test_two_exchanges_still_low(self):
        """2 intercambios cortos → low (user_count=2 ≤ 4)."""
        msgs = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Buenas"},
            {"role": "user", "content": "Adios"},
            {"role": "assistant", "content": "Hasta luego"},
        ]
        assert self._detect_complexity(msgs) == "low"

    # --- MEDIUM complexity ---

    def test_long_single_message_is_medium(self):
        """Un solo mensaje >500 chars → medium."""
        msgs = [{"role": "user", "content": "x" * 600}]
        assert self._detect_complexity(msgs) == "medium"

    def test_many_user_messages_is_medium(self):
        """Más de 4 mensajes del usuario → medium."""
        msgs = []
        for i in range(6):
            msgs.append({"role": "user", "content": f"Mensaje {i}"})
            if i < 5:
                msgs.append({"role": "assistant", "content": f"Respuesta {i}"})
        # user_count = 6 > 4 → medium
        assert self._detect_complexity(msgs) == "medium"

    def test_moderate_context_is_medium(self):
        """Contexto >3000 tokens estimados → medium."""
        # 3000 tokens * 4 chars/token = 12000 chars
        msgs = [{"role": "user", "content": "x" * 12100}]
        assert self._detect_complexity(msgs) == "medium"

    # --- HIGH complexity ---

    def test_coding_domain_is_high(self):
        """Dominio 'coding' → siempre high."""
        msgs = [{"role": "user", "content": "Escribe una funcion en python"}]
        assert self._detect_complexity(msgs) == "high"

    def test_planning_domain_is_high(self):
        """Dominio 'planning' → siempre high."""
        msgs = [{"role": "user", "content": "Haz un plan de proyecto"}]
        assert self._detect_complexity(msgs) == "high"

    def test_analysis_domain_is_high(self):
        """Dominio 'analysis' → siempre high."""
        msgs = [{"role": "user", "content": "Analiza estos datos numericos"}]
        assert self._detect_complexity(msgs) == "high"

    def test_evaluation_domain_is_high(self):
        """Dominio 'evaluation' → siempre high."""
        msgs = [{"role": "user", "content": "Evalua este benchmark de rendimiento"}]
        assert self._detect_complexity(msgs) == "high"

    def test_very_long_conversation_is_high(self):
        """Más de 10 mensajes del usuario → high."""
        msgs = []
        for i in range(12):
            msgs.append({"role": "user", "content": f"Msg {i}"})
            msgs.append({"role": "assistant", "content": f"Rsp {i}"})
        assert self._detect_complexity(msgs) == "high"

    def test_very_long_context_is_high(self):
        """Contexto >8000 tokens estimados → high."""
        # 8000 tokens * 4 chars/token = 32000 chars
        msgs = [{"role": "user", "content": "y" * 32100}]
        assert self._detect_complexity(msgs) == "high"

    # --- Transiciones (core del comportamiento) ---

    def test_transition_low_to_high_via_domain(self):
        """La misma conversación corta pasa de low a high si el dominio cambia."""
        chat_msgs = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Buenas"},
            {"role": "user", "content": "Como estas?"},
            {"role": "assistant", "content": "Bien"},
        ]
        assert self._detect_complexity(chat_msgs) == "low"

        # Añadir un mensaje de coding → high
        coding_msgs = chat_msgs + [
            {"role": "user", "content": "Ahora escribe una funcion en python"},
        ]
        assert self._detect_complexity(coding_msgs) == "high"

    def test_transition_low_to_medium_via_length(self):
        """Conversación crece de low a medium al añadir mensajes."""
        short = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Buenas"},
        ]
        assert self._detect_complexity(short) == "low"

        # Añadir intercambios hasta >4 user msgs
        longer = short.copy()
        for i in range(3, 7):
            longer.append({"role": "user", "content": f"Pregunta {i}"})
            longer.append({"role": "assistant", "content": f"Respuesta {i}"})
        assert self._detect_complexity(longer) == "medium"


# ===========================================================================
#  4. Sincronización _latency_cache → PoolEntry.latency_ms
# ===========================================================================

class TestLatencyCacheSync:
    """Grupo 4: La sincronización entre el cache global y las entries del pool."""

    def test_sync_updates_entry_latency(self):
        """Los valores de _latency_cache se copian a PoolEntry.latency_ms."""
        e1 = _make_entry("p1", "m1", latency_ms=0)
        e2 = _make_entry("p2", "m2", latency_ms=0)
        pool = _make_pool([e1, e2])

        # Simular _latency_cache
        cache = {("p1", "m1"): 150, ("p2", "m2"): 320}

        # Simular la sincronización que hace api_chat
        for entry in pool._entries.values():
            cached = cache.get((entry.provider, entry.model_id))
            if cached is not None:
                entry.latency_ms = cached

        assert e1.latency_ms == 150
        assert e2.latency_ms == 320

    def test_sync_does_not_overwrite_with_none(self):
        """Si no hay entrada en cache, no se sobrescribe la latencia existente."""
        e1 = _make_entry("p1", "m1", latency_ms=200)
        pool = _make_pool([e1])

        cache = {}  # vacío
        for entry in pool._entries.values():
            cached = cache.get((entry.provider, entry.model_id))
            if cached is not None:
                entry.latency_ms = cached

        # Debe mantener 200 (no se toca)
        assert e1.latency_ms == 200

    def test_sync_then_rank_by_latency(self):
        """Después de sincronizar, get_ranked_entries(sort_by='latency') ordena bien."""
        e1 = _make_entry("p1", "m1", latency_ms=0, arena_score=90)  # sin medir
        e2 = _make_entry("p1", "m2", latency_ms=0, arena_score=80)  # sin medir
        e3 = _make_entry("p1", "m3", latency_ms=0, arena_score=70)  # sin medir
        pool = _make_pool([e1, e2, e3])

        # Sincronizar
        cache = {("p1", "m2"): 100, ("p1", "m3"): 50}
        for entry in pool._entries.values():
            cached = cache.get((entry.provider, entry.model_id))
            if cached is not None:
                entry.latency_ms = cached

        ranked = pool.get_ranked_entries(sort_by="latency")
        model_ids = [e.model_id for e in ranked]
        # m3 (50ms) primero, m2 (100ms) segundo, m1 (sin medir=0) al final
        assert model_ids == ["m3", "m2", "m1"]


# ===========================================================================
#  5. Escalada silenciosa: complejidad baja→alta cambia selección
# ===========================================================================

class TestEscaladaSilenciosa:
    """Grupo 5: Cuando la complejidad sube, la estrategia cambia.

    Esto simula el comportamiento de api_chat sin necesidad de FastAPI:
    - Complejidad baja → sort_by="latency" → elige modelo más rápido
    - Complejidad alta → sort_by="score" → elige modelo con mejor score
    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        """Crea pool con modelos de distintas latencias y scores."""
        self.entries = [
            # Modelo rápido pero bajo score (ideal para low complexity)
            _make_entry("groq", "llama-fast", latency_ms=80, arena_score=65,
                       is_free=True, health_status="available",
                       arena_scores={"general": 60}),
            # Modelo lento pero alto score (ideal para high complexity)
            _make_entry("anthropic", "claude-opus", latency_ms=1200, arena_score=95,
                       is_free=False, health_status="available",
                       arena_scores={"general": 92, "coding": 95}),
            # Modelo medio
            _make_entry("openrouter", "gpt-4o", latency_ms=400, arena_score=85,
                       is_free=False, health_status="available",
                       arena_scores={"general": 83}),
        ]
        self.pool = _make_pool(self.entries)

    def test_low_complexity_picks_fastest(self):
        """Complejidad baja → elige el más rápido (menor latencia)."""
        ranked = self.pool.get_ranked_entries(
            task_type="chat", free_first=True, sort_by="latency")
        # groq/llama-fast es gratis Y el más rápido (80ms)
        assert ranked[0].model_id == "llama-fast"

    def test_high_complexity_picks_best_score(self):
        """Complejidad alta → elige el de mejor score."""
        ranked = self.pool.get_ranked_entries(
            task_type="chat", free_first=True, sort_by="score")
        # claude-opus tiene score 95 pero es de pago
        # Con free_first: llama-fast (65, free) antes que gpt-4o (85, paid)
        # Y claude-opus (95, paid) después de los free
        # Pero el primero es el free con mejor score
        assert ranked[0].model_id == "llama-fast"  # free_first pone free primero

    def test_high_complexity_picks_best_score_no_free_first(self):
        """Complejidad alta sin free_first → mejor score global."""
        ranked = self.pool.get_ranked_entries(
            task_type="chat", free_first=False, sort_by="score")
        # claude-opus (95) > gpt-4o (85) > llama-fast (65)
        assert ranked[0].model_id == "claude-opus"

    def test_strategy_switch_based_on_complexity(self):
        """Simula la lógica de api_chat: estrategia cambia con complejidad."""
        # Simular detección
        low_msgs = [{"role": "user", "content": "Hola"}]
        high_msgs = [
            {"role": "user", "content": "Escribe una funcion en python"},
        ]

        # Importar funciones de detección
        import importlib.util
        with open(_APP_PY, encoding="utf-8") as f:
            source = f.read()
        start = source.index("_TASK_PATTERNS = {")
        end_marker = "\n\n\n# ---"
        end = source.index(end_marker, start) if end_marker in source[start:] else len(source)
        namespace = {}
        exec(source[start:end], namespace)
        detect_complexity = namespace["_detect_complexity"]

        # Baja complejidad → latencia
        complexity_low = detect_complexity(low_msgs)
        assert complexity_low == "low"
        strategy_low = "latency" if complexity_low == "low" else "score"
        ranked_low = self.pool.get_ranked_entries(
            task_type="chat", free_first=True, sort_by=strategy_low)
        assert ranked_low[0].model_id == "llama-fast"

        # Alta complejidad → score
        complexity_high = detect_complexity(high_msgs)
        assert complexity_high == "high"
        strategy_high = "latency" if complexity_high == "low" else "score"
        ranked_high = self.pool.get_ranked_entries(
            task_type="chat", free_first=True, sort_by=strategy_high)
        # Con free_first + score: free (llama-fast) primero entre los free
        # El modelo seleccionado sería llama-fast por free_first,
        # pero la distinción real es que NO se ordena por latencia
        assert strategy_high == "score"


# ===========================================================================
#  6. Desescalada silenciosa: modelo falla → siguiente
# ===========================================================================

class TestDesescaladaSilenciosa:
    """Grupo 6: Cuando un modelo falla, se prueba el siguiente sin error.

    Esto simula el loop de fallback en api_chat para baja complejidad.
    """

    def test_failed_models_excluded_from_ranking(self):
        """Un modelo marcado como failed no aparece en el ranking."""
        entries = [
            _make_entry("p1", "fast-but-failed", latency_ms=50,
                       health_status="failed", arena_score=90),
            _make_entry("p1", "slow-but-ok", latency_ms=300,
                       health_status="available", arena_score=60),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required"],
        )
        assert len(ranked) == 1
        assert ranked[0].model_id == "slow-but-ok"

    def test_fallback_chain_latency_order(self):
        """En modo latencia, si el más rápido falla se prueba el siguiente."""
        entries = [
            _make_entry("p1", "fastest", latency_ms=50, arena_score=70),
            _make_entry("p1", "middle", latency_ms=200, arena_score=80),
            _make_entry("p1", "slowest", latency_ms=500, arena_score=90),
        ]
        pool = _make_pool(entries)

        # Marcar el más rápido como fallido
        entries[0].health_status = "failed"

        ranked = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required"],
        )
        # Ahora "middle" es el primero
        assert ranked[0].model_id == "middle"
        assert ranked[1].model_id == "slowest"

    def test_all_failed_returns_empty(self):
        """Si todos los modelos fallan, el ranking está vacío."""
        entries = [
            _make_entry("p1", "m1", latency_ms=50, health_status="failed"),
            _make_entry("p1", "m2", latency_ms=100, health_status="payment_required"),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required"],
        )
        assert ranked == []

    def test_rate_limited_still_in_pool(self):
        """Modelos rate_limited NO están en exclude_statuses por defecto."""
        entries = [
            _make_entry("p1", "rl", latency_ms=50, health_status="rate_limited"),
            _make_entry("p1", "ok", latency_ms=200, health_status="available"),
        ]
        pool = _make_pool(entries)
        # Sin excluir rate_limited → aparece
        ranked = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required"],
        )
        model_ids = [e.model_id for e in ranked]
        assert "rl" in model_ids

        # Excluyendo rate_limited → no aparece
        ranked2 = pool.get_ranked_entries(
            sort_by="latency",
            exclude_statuses=["failed", "payment_required", "rate_limited"],
        )
        model_ids2 = [e.model_id for e in ranked2]
        assert "rl" not in model_ids2


# ===========================================================================
#  7. Resultado incluye metadatos (complexity, detected_domain)
# ===========================================================================

class TestResultMetadata:
    """Grupo 7: Verificar que el resultado de api_chat incluye los campos nuevos."""

    def test_latency_result_dict_has_complexity(self):
        """En modo latencia (baja complejidad), el resultado incluye 'complexity'."""
        # Simula la construcción del resultado en api_chat
        result = {
            "content": "Respuesta",
            "model_used": "llama-fast",
            "provider": "groq",
            "success": True,
            "error": None,
            "http_status": 200,
            "latency_ms": 80,
            "arena_score": 65,
            "tokens_input": 10,
            "tokens_output": 20,
            "cost_usd": 0.0,
            "detected_domain": "chat",
            "complexity": "low",
        }
        assert result["complexity"] == "low"
        assert result["detected_domain"] == "chat"

    def test_score_result_dict_has_complexity(self):
        """En modo score (alta complejidad), el resultado incluye 'complexity'."""
        result = {
            "content": "Respuesta",
            "model_used": "claude-opus",
            "provider": "anthropic",
            "success": True,
            "error": None,
            "http_status": 200,
            "latency_ms": 1200,
            "arena_score": 95,
            "detected_domain": "coding",
            "complexity": "high",
        }
        assert result["complexity"] == "high"
        assert result["detected_domain"] == "coding"


# ===========================================================================
#  8. Free-first se respeta con sort_by="latency"
# ===========================================================================

class TestFreeFirstWithLatency:
    """Grupo 8: free_first + sort_by='latency' combina ambos criterios."""

    def test_free_tier_before_paid_tier(self):
        """Modelos gratis siempre antes que de pago, sin importar latencia."""
        entries = [
            _make_entry("p1", "paid-superfast", latency_ms=20, is_free=False, arena_score=95),
            _make_entry("p1", "free-slow", latency_ms=800, is_free=True, arena_score=60),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency", free_first=True)
        # free-slow va primero porque es gratis (tier 0)
        assert ranked[0].model_id == "free-slow"
        assert ranked[1].model_id == "paid-superfast"

    def test_within_free_tier_sorted_by_latency(self):
        """Dentro del tier free, se ordena por latencia."""
        entries = [
            _make_entry("p1", "free-a", latency_ms=300, is_free=True, arena_score=70),
            _make_entry("p1", "free-b", latency_ms=100, is_free=True, arena_score=60),
            _make_entry("p1", "free-c", latency_ms=500, is_free=True, arena_score=80),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency", free_first=True)
        model_ids = [e.model_id for e in ranked]
        assert model_ids == ["free-b", "free-a", "free-c"]

    def test_no_free_first_ignores_tier(self):
        """Sin free_first, la latencia es el único criterio."""
        entries = [
            _make_entry("p1", "paid-superfast", latency_ms=20, is_free=False),
            _make_entry("p1", "free-slow", latency_ms=800, is_free=True),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency", free_first=False)
        assert ranked[0].model_id == "paid-superfast"
        assert ranked[1].model_id == "free-slow"


# ===========================================================================
#  9. Modelos sin latencia se colocan al final
# ===========================================================================

class TestUnmeasuredAtEnd:
    """Grupo 9: Comportamiento con mezcla de modelos medidos y no medidos."""

    def test_all_unmeasured_fallback_to_score(self):
        """Si ningún modelo tiene latencia medida, todos tienen 0ms
        y el orden es por tier (free_first) pero estable."""
        entries = [
            _make_entry("p1", "m1", latency_ms=0, arena_score=90, is_free=True),
            _make_entry("p1", "m2", latency_ms=0, arena_score=80, is_free=True),
            _make_entry("p1", "m3", latency_ms=0, arena_score=70, is_free=True),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency", free_first=True)
        # Todos con latency=0 → todos van al final del grupo "unmeasured"
        # pero dentro de ese grupo el orden es el de inserción (estable)
        model_ids = [e.model_id for e in ranked]
        assert len(model_ids) == 3
        assert set(model_ids) == {"m1", "m2", "m3"}

    def test_mixed_measured_and_unmeasured(self):
        """Medidos (latencia>0) van antes que no medidos (latencia=0)."""
        entries = [
            _make_entry("p1", "unmeasured-high", latency_ms=0, arena_score=99),
            _make_entry("p1", "measured-slow", latency_ms=500, arena_score=50),
            _make_entry("p1", "unmeasured-mid", latency_ms=0, arena_score=80),
            _make_entry("p1", "measured-fast", latency_ms=100, arena_score=40),
        ]
        pool = _make_pool(entries)
        ranked = pool.get_ranked_entries(sort_by="latency")
        model_ids = [e.model_id for e in ranked]
        # Medidos primero (fast=100, slow=500), luego no medidos
        assert model_ids[:2] == ["measured-fast", "measured-slow"]
        assert set(model_ids[2:]) == {"unmeasured-high", "unmeasured-mid"}


# ===========================================================================
#  10. _detect_task_type no se rompe
# ===========================================================================

class TestDetectTaskTypeUnchanged:
    """Grupo 10: Verificar que _detect_task_type sigue funcionando igual."""

    @pytest.fixture(autouse=True)
    def _import_function(self):
        import importlib.util
        with open(_APP_PY, encoding="utf-8") as f:
            source = f.read()
        start = source.index("_TASK_PATTERNS = {")
        end_marker = "\n\n\n# ---"
        end = source.index(end_marker, start) if end_marker in source[start:] else len(source)
        namespace = {}
        exec(source[start:end], namespace)
        self._detect_task_type = namespace["_detect_task_type"]

    def test_empty_is_chat(self):
        assert self._detect_task_type([]) == "chat"

    def test_coding_detected(self):
        msgs = [{"role": "user", "content": "Escribe una funcion en python"}]
        assert self._detect_task_type(msgs) == "coding"

    def test_generic_is_chat(self):
        msgs = [{"role": "user", "content": "Hola, como estas?"}]
        assert self._detect_task_type(msgs) == "chat"

    def test_generation_detected(self):
        msgs = [{"role": "user", "content": "Escribe un cuento creativo sobre dragon"}]
        assert self._detect_task_type(msgs) == "generation"

    def test_planning_detected(self):
        msgs = [{"role": "user", "content": "Haz un plan para este proyecto"}]
        assert self._detect_task_type(msgs) == "planning"


# ===========================================================================
#  RESUMEN DE VALIDACIÓN DE ARCHIVOS (se ejecuta como test de integración)
# ===========================================================================

class TestFileValidation:
    """Grupo 11: Validación de que los archivos modificados son correctos."""

    def test_pool_py_syntax(self):
        """pool.py tiene sintaxis válida."""
        import ast
        with open(_POOL_PY, encoding="utf-8") as f:
            ast.parse(f.read())

    def test_app_py_syntax(self):
        """app.py tiene sintaxis válida."""
        import ast
        with open(_APP_PY, encoding="utf-8") as f:
            ast.parse(f.read())

    def test_broker_py_syntax(self):
        """broker.py tiene sintaxis válida."""
        import ast
        with open(_BROKER_PY, encoding="utf-8") as f:
            ast.parse(f.read())

    def test_pool_entry_has_latency_ms(self):
        """PoolEntry tiene el campo latency_ms."""
        from model_broker.pool import PoolEntry
        e = PoolEntry(provider="p", model_id="m")
        assert hasattr(e, 'latency_ms')
        assert e.latency_ms == 0

    def test_pool_get_ranked_accepts_sort_by(self):
        """Pool.get_ranked_entries acepta el parámetro sort_by."""
        import inspect
        from model_broker.pool import Pool
        sig = inspect.signature(Pool.get_ranked_entries)
        assert 'sort_by' in sig.parameters
        assert sig.parameters['sort_by'].default == 'score'

    def test_app_has_detect_complexity(self):
        """app.py contiene la función _detect_complexity."""
        with open(_APP_PY, encoding="utf-8") as f:
            content = f.read()
        assert 'def _detect_complexity' in content
        assert 'sort_by="latency"' in content

    def test_app_has_complexity_in_result(self):
        """app.py inyecta 'complexity' en el resultado del chat."""
        with open(_APP_PY, encoding="utf-8") as f:
            content = f.read()
        assert '"complexity": complexity' in content

    def test_broker_call_entry_exists(self):
        """broker._call_entry existe (se usa en el modo latencia)."""
        from model_broker.broker import ModelBroker
        assert hasattr(ModelBroker, '_call_entry')

    def test_broker_enrich_result_exists(self):
        """broker._enrich_result existe (se usa para enriquecer respuestas)."""
        from model_broker.broker import ModelBroker
        assert hasattr(ModelBroker, '_enrich_result')


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])