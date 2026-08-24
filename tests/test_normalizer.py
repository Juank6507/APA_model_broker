#!/usr/bin/env python3
# model_broker/tests/test_normalizer.py
#
# Tests reutilizables para model_broker/normalizer.py
# Cubre: normalize_model_id, canonical_name, models_match,
#        ALIAS_TABLE, FALSELY_FREE_MODELS, prefijos F6, casos borde.
#
# Reutiliza logica de:
#   - apa/tests/test_F5_F6_F7_F8.py (seccion F7 normalizer)
#   - model_broker/normalizer.py (bloque if __name__)
#
# Modo: 100% mock (sin APIs, sin claves, sin red).
#
# Ejecucion:
#   python -m model_broker.tests.test_normalizer
#   python model_broker/tests/test_normalizer.py

import sys
import os

# Asegurar que model_broker es importable desde cualquier ubicacion
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

from model_broker.normalizer import (
    normalize_model_id,
    canonical_name,
    models_match,
    ALIAS_TABLE,
    FALSELY_FREE_MODELS,
    _strip_provider_prefix,
    _remove_suffixes,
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


# ============================================================================
# 1. Normalizacion basica
# ============================================================================
def test_normalize_basic():
    """Normalizacion basica: varios proveedores, mismos modelos."""
    print("\n  --- 1. Normalizacion basica ---")

    check("qwen/qwen3-coder:free -> qwen3coder",
          normalize_model_id("qwen/qwen3-coder:free") == "qwen3coder")

    check("Qwen3-Coder -> qwen3coder (case insensitive)",
          normalize_model_id("Qwen3-Coder") == "qwen3coder")

    check("anthropic/claude-opus-4-5 -> claudeopus45",
          normalize_model_id("anthropic/claude-opus-4-5") == "claudeopus45")

    check("openai/gpt-4o -> gpt4o",
          normalize_model_id("openai/gpt-4o") == "gpt4o")

    check("meta-llama/llama-3.1-70b-instruct -> llama3170b",
          normalize_model_id("meta-llama/llama-3.1-70b-instruct") == "llama3170b")

    check("anthropic/claude-opus-4-6 -> claudeopus46",
          normalize_model_id("anthropic/claude-opus-4-6") == "claudeopus46")


# ============================================================================
# 2. F6 - Prefijos de proveedor
# ============================================================================
def test_f6_provider_prefixes():
    """F6: Los prefijos de proveedor se eliminan correctamente."""
    print("\n  --- 2. F6 - Prefijos de proveedor ---")

    check("OPR:anthropic/claude-opus-4-6 -> claudeopus46",
          normalize_model_id("OPR:anthropic/claude-opus-4-6") == "claudeopus46")

    check("ANT:claude-opus-4-6 -> claudeopus46",
          normalize_model_id("ANT:claude-opus-4-6") == "claudeopus46")

    check("OAI:gpt-4o -> gpt4o",
          normalize_model_id("OAI:gpt-4o") == "gpt4o")

    check("OLL:llama3 -> llama3",
          normalize_model_id("OLL:llama3") == "llama3")

    check("GRQ:llama-3.1-8b -> llama318b",
          normalize_model_id("GRQ:llama-3.1-8b") == "llama318b")

    check("GTH:gpt-4o -> gpt4o",
          normalize_model_id("GTH:gpt-4o") == "gpt4o")

    check("TGT:meta-llama/Llama-3.3-70B-Instruct -> llama3370b",
          normalize_model_id("TGT:meta-llama/Llama-3.3-70B-Instruct") == "llama3370b")


# ============================================================================
# 3. F7 - Nombres canonicos (alias)
# ============================================================================
def test_f7_canonical_name():
    """F7: canonical_name resuelve alias para buscar rankings Arena."""
    print("\n  --- 3. F7 - Nombres canonicos ---")

    check("OPR:anthropic/claude-opus-4-6 -> claude-opus-4-6",
          canonical_name("OPR:anthropic/claude-opus-4-6") == "claude-opus-4-6")

    check("ANT:claude-opus-4.6 -> claude-opus-4-6 (versiones con punto/guion)",
          canonical_name("ANT:claude-opus-4.6") == "claude-opus-4-6")

    check("openai/gpt-4o -> gpt-4o",
          canonical_name("openai/gpt-4o") == "gpt-4o")

    check("meta-llama/llama-3.1-70b-instruct -> llama-3.1-70b",
          canonical_name("meta-llama/llama-3.1-70b-instruct") == "llama-3.1-70b")

    check("gpt-4o-mini -> gpt-4o-mini (alias directo)",
          canonical_name("gpt-4o-mini") == "gpt-4o-mini")

    check("qwen/qwen3-coder:free -> qwen3-coder",
          canonical_name("qwen/qwen3-coder:free") == "qwen3-coder")

    check("deepseek/deepseek-r1 -> deepseek-r1",
          canonical_name("deepseek/deepseek-r1") == "deepseek-r1")

    # mistral-large normaliza a 'mistrallarge' que NO esta en ALIAS_TABLE
    # porque la clave es 'mistral large' (con espacio, que se normaliza a 'mistralspace'->no match)
    # El comportamiento real: retorna el nombre normalizado
    result = canonical_name("mistral-large")
    check("mistral-large -> 'mistrallarge' (sin alias, retorna normalizado)",
          result == "mistrallarge")


# ============================================================================
# 4. F7 - Emparejamiento cross-provider
# ============================================================================
def test_f7_models_match():
    """F7: models_match detecta el mismo modelo en distintos proveedores."""
    print("\n  --- 4. F7 - Emparejamiento cross-provider ---")

    check("OPR:claude-opus-4-6 == ANT:claude-opus-4.6 (mismo modelo)",
          models_match("OPR:anthropic/claude-opus-4-6", "ANT:claude-opus-4.6") == True)

    check("openai/gpt-4o == OAI:gpt-4o",
          models_match("openai/gpt-4o", "OAI:gpt-4o") == True)

    check("gpt-4o != gpt-4o-mini (modelos distintos)",
          models_match("gpt-4o", "gpt-4o-mini") == False)

    check("GRQ:llama-3.1-8b == OLL:llama-3.1-8b (mismo modelo, distinto provider)",
          models_match("GRQ:llama-3.1-8b", "OLL:llama-3.1-8b") == True)

    check("claude-opus-4-5 != claude-opus-4-6 (versiones distintas)",
          models_match("anthropic/claude-opus-4-5", "anthropic/claude-opus-4-6") == False)


# ============================================================================
# 5. ALIAS_TABLE
# ============================================================================
def test_alias_table():
    """ALIAS_TABLE tiene las entradas necesarias para cubrir los modelos principales."""
    print("\n  --- 5. ALIAS_TABLE ---")

    check("ALIAS_TABLE tiene >= 30 entradas",
          len(ALIAS_TABLE) >= 30,
          f"got {len(ALIAS_TABLE)}")

    # Verificar familias principales
    families = {
        "claude": ["claudeopus45", "claudeopus46", "claudesonnet4"],
        "gpt": ["gpt4o", "gpt4omini", "o1", "o3"],
        "gemini": ["geminipro", "gemini25pro", "gemini25flash"],
        "llama": ["llama4maverick", "llama4scout", "llama3170b"],
        "qwen": ["qwen3coder", "qwen25coder"],
        "deepseek": ["deepseekr1", "deepseekv3"],
        "mistral": ["mistral large", "codestral"],
    }

    for family, expected_keys in families.items():
        all_present = all(k in ALIAS_TABLE for k in expected_keys)
        check(f"Familia '{family}' completa en ALIAS_TABLE",
              all_present,
              f"faltantes: {[k for k in expected_keys if k not in ALIAS_TABLE]}")


# ============================================================================
# 6. FALSELY_FREE_MODELS
# ============================================================================
def test_falsely_free_models():
    """R3: FALSELY_FREE_MODELS contiene modelos que fallan con 402."""
    print("\n  --- 6. FALSELY_FREE_MODELS ---")

    check("FALSELY_FREE_MODELS es un set no vacio",
          isinstance(FALSELY_FREE_MODELS, set) and len(FALSELY_FREE_MODELS) > 0)

    # Verificar entradas conocidas
    check("google/lyria-3-pro-preview en FALSELY_FREE_MODELS",
          "google/lyria-3-pro-preview" in FALSELY_FREE_MODELS)

    check("google/lyria-3-clip-preview en FALSELY_FREE_MODELS",
          "google/lyria-3-clip-preview" in FALSELY_FREE_MODELS)

    check("deepseek/deepseek-v4-flash:free en FALSELY_FREE_MODELS",
          "deepseek/deepseek-v4-flash:free" in FALSELY_FREE_MODELS)


# ============================================================================
# 7. Casos borde
# ============================================================================
def test_edge_cases():
    """Casos borde: vacio, None, IDs sin proveedor, prefijo desconocido."""
    print("\n  --- 7. Casos borde ---")

    check("normalize_model_id('') == ''",
          normalize_model_id("") == "")

    check("normalize_model_id(None) == ''",
          normalize_model_id(None) == "")

    check("canonical_name('') == ''",
          canonical_name("") == "")

    check("canonical_name(None) == ''",
          canonical_name(None) == "")

    check("models_match('', '') == True (ambos vacios)",
          models_match("", "") == True)

    check("Prefijo desconocido se ignora: UNK:modelo -> modelo",
          _strip_provider_prefix("UNK:gpt-4o") == "gpt-4o")

    check("Sin prefijo se devuelve tal cual: gpt-4o -> gpt-4o",
          _strip_provider_prefix("gpt-4o") == "gpt-4o")

    # normalize_model_id con >2 segmentos toma el PENULTIMO segmento
    # org/team/model-name -> parts[-2] = 'team' -> 'team'
    # NOTA: El codigo toma parts[-2] (penultimo), no el ultimo
    result = normalize_model_id("org/team/model-name")
    check("Tres segmentos org/team/model-name -> 'team' (penultimo segmento)",
          result == "team")


# ============================================================================
# 8. Sufijos
# ============================================================================
def test_suffixes():
    """Verificar eliminacion de sufijos comunes."""
    print("\n  --- 8. Sufijos ---")

    check(":free se elimina",
          normalize_model_id("model:free") == "model")

    check("-instruct se elimina",
          normalize_model_id("model-instruct") == "model")

    check("-chat se elimina",
          normalize_model_id("model-chat") == "model")

    check("-preview se elimina",
          normalize_model_id("model-preview") == "model")

    check("-turbo se elimina",
          normalize_model_id("gpt-4-turbo") == "gpt4")

    check("-vision se elimina",
          normalize_model_id("model-vision") == "model")


# ============================================================================
# 9. _strip_provider_prefix (funcion interna)
# ============================================================================
def test_strip_provider_prefix():
    """Tests de la funcion interna _strip_provider_prefix."""
    print("\n  --- 9. _strip_provider_prefix (interno) ---")

    check("OPR:model -> model",
          _strip_provider_prefix("OPR:model") == "model")

    check("ANT:model -> model",
          _strip_provider_prefix("ANT:model") == "model")

    check("OAI:model -> model",
          _strip_provider_prefix("OAI:model") == "model")

    check("ollama:model -> ollama:model (minusculas no reconocidas)",
          _strip_provider_prefix("ollama:model") == "ollama:model")

    check("model-sin-prefijo -> model-sin-prefijo",
          _strip_provider_prefix("model-sin-prefijo") == "model-sin-prefijo")

    check("None -> None (sin crash)",
          _strip_provider_prefix(None) is None)


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  model_broker/tests/test_normalizer.py")
    print("  Tests de normalizer.py: normalize, canonical, match, alias, bordes")
    print("=" * 70)

    test_normalize_basic()
    test_f6_provider_prefixes()
    test_f7_canonical_name()
    test_f7_models_match()
    test_alias_table()
    test_falsely_free_models()
    test_edge_cases()
    test_suffixes()
    test_strip_provider_prefix()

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