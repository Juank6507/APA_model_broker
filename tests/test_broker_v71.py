# apa/tests/test_broker_v71.py
# Tests para broker.py v7.1: validate_models, get_model_for_task, latency tracking
# Ejecutar desde apa/tests/: python test_broker_v71.py
# O con pytest:        python -m pytest test_broker_v71.py -v

import sys
import os
import time
import threading
import enum
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Tuple
from pathlib import Path

# ============================================================================
# Path setup — compatible con desarrollo (model_broker/ bajo apa/) y
# producción (model_broker/ como hermano de apa/)
# ============================================================================
_test_dir = os.path.dirname(os.path.abspath(__file__))
_apa_dir = os.path.dirname(_test_dir)
_project_root = os.path.dirname(_apa_dir)
for _p in [_project_root, _apa_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_broker.pool import PoolEntry, Pool, pool
from model_broker.broker import ModelBroker


# ============================================================================
# Helpers
# ============================================================================

def _clear_pool():
    """Limpia el pool global para aislar cada test."""
    pool.clear()


def _add_entry(provider, model_id, context_length=8192, arena_score=None,
               health_status="available", is_free=False, latency_ms=0,
               provider_confidence=50.0):
    """Crea y añade una PoolEntry al pool global."""
    entry = PoolEntry(
        provider=provider,
        model_id=model_id,
        context_length=context_length,
        arena_score=arena_score,
        health_status=health_status,
        is_free=is_free,
        latency_ms=latency_ms,
        provider_confidence=provider_confidence,
    )
    pool.add_entry(entry)
    return entry


def _cleanup_entries(*entries):
    """Elimina entries del pool global."""
    for e in entries:
        pool.remove_entry(e.provider, e.model_id)


# ============================================================================
# Test 1: validate_models básico
# Mock de pool con 3 modelos (2 disponibles, 1 failed).
# Llamar validate_models con los 3. Verificar que retorna
# solo los 2 disponibles con campos correctos.
# ============================================================================
def test_1_validate_models_basico():
    _clear_pool()
    e1 = _add_entry("openai", "gpt-4o-mini", arena_score=85.0, health_status="available")
    e2 = _add_entry("anthropic", "claude-3-5-sonnet", arena_score=90.0, health_status="available")
    e3 = _add_entry("openai", "gpt-4-turbo", arena_score=88.0, health_status="failed")

    broker = ModelBroker()
    result = broker.validate_models([
        {"model": "gpt-4o-mini", "provider": "openai"},
        {"model": "claude-3-5-sonnet", "provider": "anthropic"},
        {"model": "gpt-4-turbo", "provider": "openai"},
    ])

    assert len(result) == 2, f"Expected 2, got {len(result)}"
    models = {r["model"] for r in result}
    assert "gpt-4o-mini" in models, f"gpt-4o-mini missing from {models}"
    assert "claude-3-5-sonnet" in models, f"claude-3-5-sonnet missing from {models}"
    # Verificar campos requeridos
    for r in result:
        assert "context_length" in r, "Missing context_length"
        assert "arena_score" in r, "Missing arena_score"
        assert "provider" in r, "Missing provider"
        assert "model" in r, "Missing model"
    _cleanup_entries(e1, e2, e3)


# ============================================================================
# Test 2: validate_models vacío
# Pool vacío o todos failed. Verificar que retorna lista vacía.
# ============================================================================
def test_2_validate_models_vacio():
    _clear_pool()
    broker = ModelBroker()

    # 2a: Pool vacío
    result = broker.validate_models([
        {"model": "gpt-4o", "provider": "openai"},
    ])
    assert len(result) == 0, f"Empty pool should return empty, got {len(result)}"

    # 2b: Todos failed
    e1 = _add_entry("openai", "gpt-4o", arena_score=85.0, health_status="failed")
    e2 = _add_entry("anthropic", "claude-3", arena_score=90.0, health_status="failed")
    result = broker.validate_models([
        {"model": "gpt-4o", "provider": "openai"},
        {"model": "claude-3", "provider": "anthropic"},
    ])
    assert len(result) == 0, f"All failed should return empty, got {len(result)}"
    _cleanup_entries(e1, e2)


# ============================================================================
# Test 3: get_model_for_task por calidad
# Pool con 3 modelos de tier adecuado para "chat", priority="quality".
# Verificar que retorna el de mayor arena_score.
# ============================================================================
def test_3_get_model_for_task_quality():
    _clear_pool()
    e1 = _add_entry("p1", "model-a", arena_score=70.0, health_status="available")
    e2 = _add_entry("p2", "model-b", arena_score=95.0, health_status="available")
    e3 = _add_entry("p3", "model-c", arena_score=80.0, health_status="available")

    broker = ModelBroker()
    result = broker.get_model_for_task("chat", priority="quality")

    assert result is not None, "Should return a model"
    assert result["model"] == "model-b", f"Expected model-b (score 95), got {result['model']}"
    assert result["arena_score"] == 95.0
    _cleanup_entries(e1, e2, e3)


# ============================================================================
# Test 4: get_model_for_task por latencia
# Mismo pool con latencias distintas, priority="latency".
# Verificar que retorna el de menor latency_ms.
# ============================================================================
def test_4_get_model_for_task_latency():
    _clear_pool()
    e1 = _add_entry("p1", "model-a", arena_score=90.0, health_status="available", latency_ms=500)
    e2 = _add_entry("p2", "model-b", arena_score=80.0, health_status="available", latency_ms=100)
    e3 = _add_entry("p3", "model-c", arena_score=70.0, health_status="available", latency_ms=300)

    broker = ModelBroker()
    result = broker.get_model_for_task("chat", priority="latency")

    assert result is not None, "Should return a model"
    assert result["model"] == "model-b", f"Expected model-b (100ms), got {result['model']}"
    assert result["latency_ms"] == 100, f"Expected 100ms, got {result['latency_ms']}"
    _cleanup_entries(e1, e2, e3)


# ============================================================================
# Test 5: get_model_for_task con contexto grande (descalado)
# Pool con 2 modelos: A (arena alto, context 4000) y B (arena bajo, context 128000).
# estimated_tokens=8000. Verificar que retorna B (A no cabe).
# ============================================================================
def test_5_get_model_for_task_context_descalado():
    _clear_pool()
    e1 = _add_entry("p1", "model-a", arena_score=95.0, context_length=4000, health_status="available")
    e2 = _add_entry("p2", "model-b", arena_score=70.0, context_length=128000, health_status="available")

    broker = ModelBroker()
    result = broker.get_model_for_task("chat", estimated_tokens=8000, priority="quality")

    assert result is not None, "Should return a model"
    assert result["model"] == "model-b", f"Expected model-b (fits 8k), got {result['model']}"
    assert result["context_length"] == 128000
    _cleanup_entries(e1, e2)


# ============================================================================
# Test 6: get_model_for_task sin modelos
# Pool vacío para ese tier. Verificar que retorna None.
# ============================================================================
def test_6_get_model_for_task_sin_modelos():
    _clear_pool()
    broker = ModelBroker()
    result = broker.get_model_for_task("chat")
    assert result is None, f"Empty pool should return None, got {result}"


# ============================================================================
# Test 7: get_model_for_task con tier inexistente
# task_type sin modelos. Verificar que retorna None.
# ============================================================================
def test_7_get_model_for_task_tier_inexistente():
    _clear_pool()
    broker = ModelBroker()
    # Pool vacío + task_type inventado → None
    result = broker.get_model_for_task("nonexistent_tier_xyz")
    assert result is None, f"Unknown tier with empty pool should return None, got {result}"


# ============================================================================
# Test 8: Latency tracking
# Simular 3 llamadas con latencias distintas.
# Verificar que se actualiza. Verificar que priority="latency"
# retorna el modelo correcto.
# ============================================================================
def test_8_latency_tracking():
    _clear_pool()
    e1 = _add_entry("p1", "model-a", arena_score=90.0, health_status="available", latency_ms=0)
    e2 = _add_entry("p2", "model-b", arena_score=80.0, health_status="available", latency_ms=0)
    e3 = _add_entry("p3", "model-c", arena_score=70.0, health_status="available", latency_ms=0)

    # Simular lo que _call_entry hace tras cada llamada: persistir latencia
    e1.latency_ms = 500
    e2.latency_ms = 100
    e3.latency_ms = 300

    # Verificar persistencia
    assert e1.latency_ms == 500, f"e1 latency should be 500, got {e1.latency_ms}"
    assert e2.latency_ms == 100, f"e2 latency should be 100, got {e2.latency_ms}"
    assert e3.latency_ms == 300, f"e3 latency should be 300, got {e3.latency_ms}"

    broker = ModelBroker()

    # priority="quality" aún retorna el de mayor score
    result_quality = broker.get_model_for_task("chat", priority="quality")
    assert result_quality is not None
    assert result_quality["model"] == "model-a", (
        f"Quality should return model-a (score 90), got {result_quality['model']}")

    # priority="latency" retorna el más rápido
    result_latency = broker.get_model_for_task("chat", priority="latency")
    assert result_latency is not None
    assert result_latency["model"] == "model-b", (
        f"Latency should return model-b (100ms), got {result_latency['model']}"
    )
    assert result_latency["latency_ms"] == 100
    _cleanup_entries(e1, e2, e3)


# ============================================================================
# Test 9: Latency persiste en pool_cache.json (serialización)
# Verifica que latency_ms y verified_at se serializan y deserializan
# correctamente, garantizando persistencia entre sesiones.
# ============================================================================

def test_9_latency_persists_in_pool_cache():
    import json
    import tempfile
    from model_broker.pool import _entry_to_dict, _dict_to_entry, merge_pool_to_disk

    _clear_pool()
    e = _add_entry("p_disk", "m_disk", arena_score=85.0, health_status="available")
    e.latency_ms = 234
    e.verified_at = 1700000000.0

    # 1. _entry_to_dict incluye latency_ms y verified_at
    d = _entry_to_dict(e)
    assert "latency_ms" in d, "_entry_to_dict must include latency_ms"
    assert d["latency_ms"] == 234, f"Expected 234, got {d['latency_ms']}"
    assert "verified_at" in d, "_entry_to_dict must include verified_at"
    assert d["verified_at"] == 1700000000.0

    # 2. _dict_to_entry recupera latency_ms y verified_at
    reloaded = _dict_to_entry(d)
    assert reloaded is not None, "_dict_to_entry returned None"
    assert reloaded.latency_ms == 234, f"Expected 234, got {reloaded.latency_ms}"
    assert reloaded.verified_at == 1700000000.0

    # 3. Persistencia real: escribir JSON a disco temporal y leer de vuelta
    with tempfile.TemporaryDirectory() as td:
        cache_file = os.path.join(td, "pool_cache.json")
        data = {"version": 1, "timestamp": 1.0, "entries": [d]}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        with open(cache_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        from_disk = _dict_to_entry(loaded["entries"][0])
        assert from_disk is not None
        assert from_disk.latency_ms == 234, f"Disk: expected 234, got {from_disk.latency_ms}"
        assert from_disk.verified_at == 1700000000.0, "Disk: verified_at lost"

    _cleanup_entries(e)


# ============================================================================
# Test 10: merge_pool_to_disk persiste latency_ms end-to-end
# Garantiza que la función que _call_entry() ahora llama después de
# cada llamada realmente escribe latency_ms a disco y se puede recargar.
# ============================================================================

def test_10_merge_pool_to_disk_persists_latency():
    import json
    import tempfile
    from model_broker.pool import (
        Pool as _PoolCls, merge_pool_to_disk, load_pool_from_disk,
        _entry_to_dict, _dict_to_entry,
    )
    import model_broker.pool as _pool_mod

    # Pool limpio aislado
    test_pool = _PoolCls()
    entry = PoolEntry(
        provider="mp_test", model_id="mp_model",
        context_length=32000, arena_score=90.0,
        health_status="available", latency_ms=0,
    )
    test_pool.add_entry(entry)
    # Simular lo que _call_entry hace: actualizar latencia en memoria
    entry.latency_ms = 567

    # Patch _pool_cache_path para usar temp dir (no contaminar cache real)
    orig_path_fn = _pool_mod._pool_cache_path
    with tempfile.TemporaryDirectory() as td:
        cache_file = os.path.join(td, "pool_cache.json")
        _pool_mod._pool_cache_path = lambda: _pool_mod.Path(cache_file)
        try:
            # Ejecutar merge_pool_to_disk (la función que _call_entry llama)
            count = merge_pool_to_disk(test_pool)
            assert count >= 1, f"merge_pool_to_disk should return >= 1, got {count}"

            # Verificar que el archivo existe
            assert os.path.exists(cache_file), "pool_cache.json not created"

            # Verificar contenido del JSON
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data.get("entries", [])
            assert len(entries) == 1, f"Expected 1 entry, got {len(entries)}"
            assert entries[0].get("latency_ms") == 567, (
                f"Expected latency_ms=567, got {entries[0].get('latency_ms')}"
            )

            # Recargar en un pool nuevo y verificar
            pool2 = _PoolCls()
            loaded_count = load_pool_from_disk(pool2)
            assert loaded_count == 1, f"load_pool_from_disk should load 1, got {loaded_count}"
            reloaded = pool2.get_entry("mp_test", "mp_model")
            assert reloaded is not None, "Entry not found after reload"
            assert reloaded.latency_ms == 567, (
                f"After reload: expected latency_ms=567, got {reloaded.latency_ms}"
            )
        finally:
            _pool_mod._pool_cache_path = orig_path_fn

# ============================================================================
# Runner standalone
# ============================================================================

def run_all_tests():
    """Ejecuta todos los tests y reporta resultados."""
    tests = [
        ("Test 1: validate_models básico", test_1_validate_models_basico),
        ("Test 2: validate_models vacío", test_2_validate_models_vacio),
        ("Test 3: get_model_for_task calidad", test_3_get_model_for_task_quality),
        ("Test 4: get_model_for_task latencia", test_4_get_model_for_task_latency),
        ("Test 5: get_model_for_task contexto grande", test_5_get_model_for_task_context_descalado),
        ("Test 6: get_model_for_task sin modelos", test_6_get_model_for_task_sin_modelos),
        ("Test 7: get_model_for_task tier inexistente", test_7_get_model_for_task_tier_inexistente),
        ("Test 8: Latency tracking", test_8_latency_tracking),
        ("Test 9: Latency persiste en pool_cache.json", test_9_latency_persists_in_pool_cache),
        ("Test 10: merge_pool_to_disk persiste latency", test_10_merge_pool_to_disk_persists_latency),
    ]

    passed = 0
    failed = 0

    print("=" * 60)
    print("  test_broker_v71.py — Tests para broker.py v7.1")
    print("  10 tests (8 handoff + 2 persistencia)")
    print("=" * 60)

    for name, test_fn in tests:
        try:
            test_fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name} — {e}")
            failed += 1
        finally:
            _clear_pool()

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
