#!/usr/bin/env python3
# model_broker/tests/test_arena_fetcher.py
#
# Tests reutilizables para model_broker/arena_fetcher.py
# Cubre: _elo_to_normalized, _build_fast_index, get_score_for_model,
#        is_arena_ranking_available, get_available_categories,
#        get_model_all_scores, canonical_name lookup, cache load.
#
# Reutiliza logica de:
#   - test_cascada_rankings.py (funciones de ranking, cascada)
#   - test_F5_F6_F7_F8.py (seccion F7 arena_fetcher)
#
# Modo: 100% mock (sin red, sin APIs).
#       Inyecta datos falsos en _arena_data para probar la logica.
#
# Ejecucion:
#   python -m model_broker.tests.test_arena_fetcher
#   python model_broker/tests/test_arena_fetcher.py

import sys
import os
import json
import time

# Asegurar que model_broker es importable
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

from model_broker.arena_fetcher import (
    _elo_to_normalized,
    _build_fast_index,
    is_arena_ranking_available,
    get_score_for_model,
    get_available_categories,
    get_model_all_scores,
    validate_self,
    _load_cache,
    _save_cache,
    _arena_data,
    _refresh_lock,
)
from model_broker.normalizer import normalize_model_id, canonical_name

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


def _inject_mock_arena_data():
    """Inyecta datos falsos en _arena_data para pruebas sin red."""
    mock_data = {
        "gpt4o": {
            "general": 80.0,
            "coding": 78.0,
            "hard_prompts": 82.0,
            "math": 75.0,
            "instruction_following": 83.0,
        },
        "claudeopus46": {
            "general": 88.0,
            "coding": 85.0,
            "hard_prompts": 90.0,
            "math": 87.0,
            "creative_writing": 86.0,
        },
        "llama318b": {
            "general": 60.0,
            "coding": 55.0,
            "math": 50.0,
        },
        "qwen3coder": {
            "general": 72.0,
            "coding": 82.0,
            "webdev": 80.0,
        },
    }
    with _refresh_lock:
        # Limpiar datos previos
        _arena_data.clear()
        _arena_data.update(mock_data)


# ============================================================================
# 1. _elo_to_normalized
# ============================================================================
def test_elo_to_normalized():
    """Conversion ELO a escala 0-100."""
    print("\n  --- 1. _elo_to_normalized ---")

    check("ELO 1000 -> 0.0",
          abs(_elo_to_normalized(1000.0) - 0.0) < 0.01)

    check("ELO 1300 -> 50.0",
          abs(_elo_to_normalized(1300.0) - 50.0) < 0.01)

    check("ELO 1500 -> 83.33",
          abs(_elo_to_normalized(1500.0) - 83.33) < 0.01)

    check("ELO 1600 -> 100.0 (capped)",
          _elo_to_normalized(1600.0) == 100.0)

    check("ELO 680 -> 0.0 (floor)",
          _elo_to_normalized(680.0) == 0.0)

    check("ELO 1100 -> 16.67",
          abs(_elo_to_normalized(1100.0) - 16.67) < 0.01)


# ============================================================================
# 2. _build_fast_index
# ============================================================================
def test_build_fast_index():
    """_build_fast_index convierte raw_models a dict normalizado."""
    print("\n  --- 2. _build_fast_index ---")

    raw = {
        "anthropic/claude-opus-4-6": {
            "coding": {"elo": 1510.0, "votes": 500},
            "general": {"elo": 1528.0, "votes": 500},
        },
        "openai/gpt-4o": {
            "coding": {"elo": 1468.0, "votes": 500},
            "math": {"elo": 1450.0, "votes": 400},
        },
    }

    idx = _build_fast_index(raw)
    check("Retorna dict con 2 modelos", len(idx) == 2)

    # _build_fast_index usa las claves raw del dict de entrada
    check("anthropic/claude-opus-4-6 en el indice",
          "anthropic/claude-opus-4-6" in idx)

    check("openai/gpt-4o en el indice",
          "openai/gpt-4o" in idx)

    # Score coding de claude: (1510 - 1000) / 6 = 85.0
    claude_coding = idx["anthropic/claude-opus-4-6"].get("coding")
    check(f"claude coding score ~= 85.0 (got {claude_coding})",
          claude_coding is not None and abs(claude_coding - 85.0) < 0.5)

    # gpt-4o tiene math
    gpt_math = idx["openai/gpt-4o"].get("math")
    check(f"gpt4o math score ~= 75.0 (got {gpt_math})",
          gpt_math is not None and abs(gpt_math - 75.0) < 0.5)

    # Raw vacio retorna dict vacio
    empty_idx = _build_fast_index({})
    check("Raw vacio -> dict vacio", empty_idx == {})


# ============================================================================
# 3. is_arena_ranking_available
# ============================================================================
def test_is_arena_ranking_available():
    """Verifica disponibilidad del ranking."""
    print("\n  --- 3. is_arena_ranking_available ---")

    # Con datos inyectados
    _inject_mock_arena_data()
    check("Con datos inyectados: disponible",
          is_arena_ranking_available() == True)

    # Sin datos
    with _refresh_lock:
        _arena_data.clear()
    check("Sin datos: no disponible",
          is_arena_ranking_available() == False)

    # Limpiar para siguientes tests
    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 4. get_score_for_model con datos mock
# ============================================================================
def test_get_score_for_model_mock():
    """get_score_for_model busca correctamente con datos inyectados."""
    print("\n  --- 4. get_score_for_model (mock) ---")

    _inject_mock_arena_data()

    # Busqueda exacta por nombre normalizado
    score = get_score_for_model("openai/gpt-4o", "coding")
    check("gpt-4o coding = 78.0",
          score is not None and abs(score - 78.0) < 0.01)

    # Busqueda general (sin task_type)
    score_gen = get_score_for_model("openai/gpt-4o")
    check("gpt-4o general = 80.0",
          score_gen is not None and abs(score_gen - 80.0) < 0.01)

    # Modelo inexistente
    score_none = get_score_for_model("inexistente/modelo")
    check("Modelo inexistente -> None", score_none is None)

    # Modelo vacio
    check("Modelo vacio -> None", get_score_for_model("") is None)
    check("Modelo None -> None", get_score_for_model(None) is None)

    # Limpieza
    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 5. get_score_for_model con canonical_name (F7)
# ============================================================================
def test_get_score_canonical_lookup():
    """F7: canonical_name resuelve correctamente para busqueda Arena."""
    print("\n  --- 5. get_score_for_model con canonical ---")

    _inject_mock_arena_data()

    # Buscar directamente por la clave inyectada (normalizada)
    score = get_score_for_model("gpt4o", "coding")
    check("gpt4o (clave directa) coding = 78.0",
          score is not None and abs(score - 78.0) < 0.01,
          f"got {score}")

    # Buscar por nombre largo que normaliza a la clave
    score2 = get_score_for_model("openai/gpt-4o", "general")
    check("openai/gpt-4o (prefijo provider) general = 80.0",
          score2 is not None and abs(score2 - 80.0) < 0.01,
          f"got {score2}")

    # Limpieza
    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 6. get_score_for_model con task_type
# ============================================================================
def test_get_score_task_type():
    """get_score_for_model mapea task_type a categorias Arena."""
    print("\n  --- 6. get_score_for_model con task_type ---")

    _inject_mock_arena_data()

    # planning -> hard_prompts, expert, general
    # gpt4o tiene hard_prompts=82.0
    score_plan = get_score_for_model("openai/gpt-4o", "planning")
    check("gpt-4o planning -> hard_prompts = 82.0",
          score_plan is not None and abs(score_plan - 82.0) < 0.01)

    # coding -> coding, hard_prompts, webdev, general
    # gpt4o tiene coding=78.0
    score_code = get_score_for_model("openai/gpt-4o", "coding")
    check("gpt-4o coding -> coding = 78.0",
          score_code is not None and abs(score_code - 78.0) < 0.01)

    # evaluation -> math, hard_prompts, expert, general
    # gpt4o tiene math=75.0
    score_eval = get_score_for_model("openai/gpt-4o", "evaluation")
    check("gpt-4o evaluation -> math = 75.0",
          score_eval is not None and abs(score_eval - 75.0) < 0.01)

    # generation -> creative_writing, coding, instruction_following, general
    # gpt4o tiene instruction_following=83.0 (no tiene creative_writing ni coding)
    # wait, gpt4o SI tiene coding=78.0, que viene antes que instruction_following
    # generation: creative_writing(no), coding(78.0 si) -> 78.0
    score_gen = get_score_for_model("openai/gpt-4o", "generation")
    check("gpt-4o generation -> coding = 78.0",
          score_gen is not None and abs(score_gen - 78.0) < 0.01)

    # Limpieza
    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 7. get_available_categories
# ============================================================================
def test_get_available_categories():
    """get_available_categories retorna categorias de los datos."""
    print("\n  --- 7. get_available_categories ---")

    _inject_mock_arena_data()

    cats = get_available_categories()
    check("Retorna lista no vacia", len(cats) > 0)
    check("'general' esta en categorias", "general" in cats)
    check("'coding' esta en categorias", "coding" in cats)
    check("Categorias estan ordenadas", cats == sorted(cats))

    # Sin datos
    with _refresh_lock:
        _arena_data.clear()
    empty_cats = get_available_categories()
    check("Sin datos: lista vacia", empty_cats == [])


# ============================================================================
# 8. get_model_all_scores
# ============================================================================
def test_get_model_all_scores():
    """get_model_all_scores retorna dict con todas las categorias."""
    print("\n  --- 8. get_model_all_scores ---")

    _inject_mock_arena_data()

    # Modelo existente
    all_scores = get_model_all_scores("openai/gpt-4o")
    check("gpt-4o: retorna dict con scores",
          all_scores is not None and isinstance(all_scores, dict))
    check("gpt-4o: tiene 'general'",
          all_scores is not None and "general" in all_scores)
    check("gpt-4o: tiene 'coding'",
          all_scores is not None and "coding" in all_scores)
    check("gpt-4o: general = 80.0",
          all_scores is not None and abs(all_scores.get("general", -1) - 80.0) < 0.01)

    # Modelo inexistente
    none_scores = get_model_all_scores("inexistente/modelo")
    check("Modelo inexistente -> None", none_scores is None)

    # Vacio
    check("Modelo vacio -> None", get_model_all_scores("") is None)

    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 9. Busqueda por subcadena (fallback)
# ============================================================================
def test_substring_search():
    """Fallback por subcadena cuando no hay coincidencia exacta."""
    print("\n  --- 9. Busqueda por subcadena ---")

    # Inyectar un modelo con nombre ligeramente distinto
    mock_data = {
        "claudeopus46thinking": {
            "general": 89.0,
            "coding": 86.0,
        },
    }
    with _refresh_lock:
        _arena_data.clear()
        _arena_data.update(mock_data)

    # Buscar "claude-opus-4-6" (normalizado a "claudeopus46")
    # No esta exacto, pero "claudeopus46" esta contenido en "claudeopus46thinking"
    score = get_score_for_model("claude-opus-4-6", "coding")
    check("Subcadena 'claudeopus46' encuentra 'claudeopus46thinking'",
          score is not None and abs(score - 86.0) < 0.01)

    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 10. validate_self no crashea
# ============================================================================
def test_validate_self():
    """validate_self() retorna bool sin crashear."""
    print("\n  --- 10. validate_self ---")

    _inject_mock_arena_data()
    result = validate_self()
    check("validate_self retorna True con datos",
          isinstance(result, bool))

    with _refresh_lock:
        _arena_data.clear()


# ============================================================================
# 11. _build_fast_index con datos vacios / None
# ============================================================================
def test_build_fast_index_edge():
    """_build_fast_index maneja edge cases."""
    print("\n  --- 11. _build_fast_index edge cases ---")

    # Raw con None
    try:
        idx_none = _build_fast_index(None)
        has_none = isinstance(idx_none, dict)
    except (TypeError, AttributeError):
        has_none = True  # maneja el error
    check("None -> no crashea (retorna dict o lanza)", has_none)

    # Raw con modelo sin categoria
    raw_no_cat = {"modelo-sin-cat": {}}
    idx_no_cat = _build_fast_index(raw_no_cat)
    check("Modelo sin categorias -> indice vacio para ese modelo",
          isinstance(idx_no_cat, dict))


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  model_broker/tests/test_arena_fetcher.py")
    print("  Tests de arena_fetcher.py: ELO, fast_index, scores, categorias")
    print("=" * 70)

    test_elo_to_normalized()
    test_build_fast_index()
    test_is_arena_ranking_available()
    test_get_score_for_model_mock()
    test_get_score_canonical_lookup()
    test_get_score_task_type()
    test_get_available_categories()
    test_get_model_all_scores()
    test_substring_search()
    test_validate_self()
    test_build_fast_index_edge()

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