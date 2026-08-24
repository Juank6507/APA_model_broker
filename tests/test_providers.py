#!/usr/bin/env python3
# model_broker/tests/test_providers.py
#
# Tests reutilizables para model_broker/providers.py
# Cubre: ProviderManager, PROVIDER_PREFIXES, make_prefixed_id,
#        parse_prefixed_id, PREFIX_TO_PROVIDER, _is_chat_model,
#        _infer_capabilities, _get_fake_free_ids, _NON_CHAT_PATTERNS,
#        ModelProvider ABC, confidence_score por tipo,
#        _safe_extract_content, _extract_http_error.
#
# Reutiliza logica de:
#   - apa/tests/test_F5_F6_F7_F8.py (secciones F6+F8 providers)
#   - model_broker/providers.py (bloque if __name__)
#
# Modo: 100% mock (sin APIs, sin claves, sin red).
#       No instancia providers reales (requeririan API keys).
#       Prueba la logica estatica y metodos de ProviderManager.
#
# Ejecucion:
#   python -m model_broker.tests.test_providers
#   python model_broker/tests/test_providers.py

import sys
import os

# Asegurar que model_broker es importable
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

from model_broker.providers import (
    ProviderManager,
    ModelProvider,
    OpenRouterProvider,
    AnthropicProvider,
    OpenAIProvider,
    GroqProvider,
    OllamaProvider,
    _is_chat_model,
    _infer_capabilities,
    _get_fake_free_ids,
    _NON_CHAT_PATTERNS,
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
# 1. PROVIDER_PREFIXES completo (18 providers)
# ============================================================================
def test_provider_prefixes():
    """F6: PROVIDER_PREFIXES tiene los 18 proveedores con prefijos correctos."""
    print("\n  --- 1. PROVIDER_PREFIXES ---")

    pp = ProviderManager.PROVIDER_PREFIXES
    check("PROVIDER_PREFIXES tiene 18 entradas",
          len(pp) == 18,
          f"got {len(pp)}")

    check("openrouter -> OPR", pp.get("openrouter") == "OPR")
    check("anthropic -> ANT", pp.get("anthropic") == "ANT")
    check("openai -> OAI", pp.get("openai") == "OAI")
    check("groq -> GRQ", pp.get("groq") == "GRQ")
    check("github -> GTH", pp.get("github") == "GTH")
    check("together -> TGT", pp.get("together") == "TGT")
    check("fireworks -> FWR", pp.get("fireworks") == "FWR")
    check("ollama -> OLL", pp.get("ollama") == "OLL")
    check("cerebras -> CBS", pp.get("cerebras") == "CBS")
    check("gemini -> GMI", pp.get("gemini") == "GMI")
    check("siliconflow -> SFL", pp.get("siliconflow") == "SFL")
    check("deepseek -> DSK", pp.get("deepseek") == "DSK")
    check("mistral -> MIS", pp.get("mistral") == "MIS")
    check("sambanova -> SBN", pp.get("sambanova") == "SBN")
    check("huggingface -> HFG", pp.get("huggingface") == "HFG")
    check("novita -> NVT", pp.get("novita") == "NVT")
    check("cloudflare -> CFL", pp.get("cloudflare") == "CFL")
    check("cohere -> COH", pp.get("cohere") == "COH")


# ============================================================================
# 2. PREFIX_TO_PROVIDER reverse map
# ============================================================================
def test_prefix_to_provider():
    """F6: PREFIX_TO_PROVIDER es el reverse map correcto."""
    print("\n  --- 2. PREFIX_TO_PROVIDER ---")

    rmap = ProviderManager.PREFIX_TO_PROVIDER
    check("PREFIX_TO_PROVIDER tiene 18 entradas",
          len(rmap) == 18,
          f"got {len(rmap)}")

    check("OPR -> openrouter", rmap.get("OPR") == "openrouter")
    check("ANT -> anthropic", rmap.get("ANT") == "anthropic")
    check("OAI -> openai", rmap.get("OAI") == "openai")
    check("OLL -> ollama", rmap.get("OLL") == "ollama")
    check("GRQ -> groq", rmap.get("GRQ") == "groq")
    check("GTH -> github", rmap.get("GTH") == "github")


# ============================================================================
# 3. make_prefixed_id
# ============================================================================
def test_make_prefixed_id():
    """F6: make_prefixed_id genera IDs con prefijo correcto."""
    print("\n  --- 3. make_prefixed_id ---")

    pm = ProviderManager.__new__(ProviderManager)

    pid1 = pm.make_prefixed_id("openrouter", "anthropic/claude-opus-4-6")
    check("openrouter + claude-opus-4-6 -> OPR:anthropic/claude-opus-4-6",
          pid1 == "OPR:anthropic/claude-opus-4-6")

    pid2 = pm.make_prefixed_id("anthropic", "claude-opus-4-6")
    check("anthropic + claude-opus-4-6 -> ANT:claude-opus-4-6",
          pid2 == "ANT:claude-opus-4-6")

    pid3 = pm.make_prefixed_id("groq", "llama-3.1-8b")
    check("groq + llama-3.1-8b -> GRQ:llama-3.1-8b",
          pid3 == "GRQ:llama-3.1-8b")

    pid4 = pm.make_prefixed_id("inexistente", "modelo")
    check("Provider desconocido -> UNK:modelo",
          pid4 == "UNK:modelo")


# ============================================================================
# 4. parse_prefixed_id
# ============================================================================
def test_parse_prefixed_id():
    """F6: parse_prefixed_id extrae provider y base_id."""
    print("\n  --- 4. parse_prefixed_id ---")

    pm = ProviderManager.__new__(ProviderManager)

    prov, base = pm.parse_prefixed_id("OPR:anthropic/claude-opus-4-6")
    check("OPR:anthropic/claude-opus-4-6 -> (openrouter, anthropic/claude-opus-4-6)",
          prov == "openrouter" and base == "anthropic/claude-opus-4-6")

    prov2, base2 = pm.parse_prefixed_id("ANT:claude-opus-4-6")
    check("ANT:claude-opus-4-6 -> (anthropic, claude-opus-4-6)",
          prov2 == "anthropic" and base2 == "claude-opus-4-6")

    prov3, base3 = pm.parse_prefixed_id("gpt-4o")
    check("Sin prefijo -> (None, 'gpt-4o')",
          prov3 is None and base3 == "gpt-4o")

    prov4, base4 = pm.parse_prefixed_id("UNK:modelo")
    check("Prefijo UNK -> (None, 'UNK:modelo')",
          prov4 is None and base4 == "modelo")

    prov5, base5 = pm.parse_prefixed_id("")
    check("String vacio -> (None, '')",
          prov5 is None and base5 == "")


# ============================================================================
# 5. _is_chat_model (filtro no-chat)
# ============================================================================
def test_is_chat_model():
    """v2.5: _is_chat_model filtra modelos que no soportan chat/completions."""
    print("\n  --- 5. _is_chat_model ---")

    # Modelos de chat -> True
    check("gpt-4o es chat", _is_chat_model("gpt-4o") == True)
    check("claude-opus-4-6 es chat", _is_chat_model("claude-opus-4-6") == True)
    check("llama-3.1-8b-instruct es chat", _is_chat_model("llama-3.1-8b-instruct") == True)

    # Modelos NO-chat -> False
    check("whisper-large-v3 NO es chat", _is_chat_model("whisper-large-v3") == False)
    check("text-embedding-3-small NO es chat", _is_chat_model("text-embedding-3-small") == False)
    check("tts-1 NO es chat", _is_chat_model("tts-1") == False)
    check("dall-e-3 NO es chat", _is_chat_model("dall-e-3") == False)
    check("tts-hd-001 NO es chat", _is_chat_model("tts-hd-001") == False)
    check("openrouter/free NO es chat (placeholder)", _is_chat_model("openrouter/free") == False)

    # Edge cases
    check("String vacio -> False", _is_chat_model("") == False)
    check("None -> False", _is_chat_model(None) == False)
    check("prompt-guard-llama NO es chat", _is_chat_model("prompt-guard-llama") == False)


# ============================================================================
# 6. _NON_CHAT_PATTERNS
# ============================================================================
def test_non_chat_patterns():
    """_NON_CHAT_PATTERNS cubre los patrones principales."""
    print("\n  --- 6. _NON_CHAT_PATTERNS ---")

    check("Patrones definidos (>= 15)",
          len(_NON_CHAT_PATTERNS) >= 15,
          f"got {len(_NON_CHAT_PATTERNS)}")

    # Verificar patrones criticos
    patterns_str = " ".join(_NON_CHAT_PATTERNS)
    check("Incluye 'whisper-'", "whisper-" in patterns_str)
    check("Incluye 'text-embedding-'", "text-embedding-" in patterns_str)
    check("Incluye 'dall-e'", "dall-e" in patterns_str)
    check("Incluye 'tts-'", "tts-" in patterns_str)


# ============================================================================
# 7. _infer_capabilities
# ============================================================================
def test_infer_capabilities():
    """_infer_capabilities deduce capacidades del model_id."""
    print("\n  --- 7. _infer_capabilities ---")

    caps_coder = _infer_capabilities("qwen3-coder", 32000)
    check("qwen3-coder tiene 'coding'",
          "coding" in caps_coder)

    caps_instruct = _infer_capabilities("llama-3.1-8b-instruct", 8192)
    check("llama-3.1-8b-instruct tiene 'instruction'",
          "instruction" in caps_instruct)

    caps_long = _infer_capabilities("gpt-4o", 128000)
    check("gpt-4o con 128k tiene 'long_context'",
          "long_context" in caps_long)

    caps_reasoning = _infer_capabilities("deepseek-r1", 8192)
    check("deepseek-r1 tiene 'reasoning'",
          "reasoning" in caps_reasoning)

    caps_generic = _infer_capabilities("modelo-generico", 8192)
    check("Modelo sin patrones tiene 'general'",
          "general" in caps_generic)

    # Edge: context_length None
    caps_none = _infer_capabilities("modelo", None)
    check("context_length None no crashea",
          isinstance(caps_none, list) and len(caps_none) > 0)


# ============================================================================
# 8. _get_fake_free_ids
# ============================================================================
def test_get_fake_free_ids():
    """R3: _get_fake_free_ids retorna modelos falsamente gratuitos."""
    print("\n  --- 8. _get_fake_free_ids ---")

    fake_free = _get_fake_free_ids()
    check("Retorna un set no vacio",
          isinstance(fake_free, set) and len(fake_free) > 0)

    check("google/lyria-3-pro-preview esta en la lista",
          "google/lyria-3-pro-preview" in fake_free)

    check("deepseek/deepseek-v4-flash:free esta en la lista",
          "deepseek/deepseek-v4-flash:free" in fake_free)


# ============================================================================
# 9. Confidence score por tipo de provider (P-2)
# ============================================================================
def test_confidence_scores():
    """P-2: Cada tipo de provider tiene el confidence_score correcto."""
    print("\n  --- 9. Confidence scores por tipo ---")

    # Native providers: 90
    check("AnthropicProvider confidence = 90 (native)",
          AnthropicProvider._DEFAULT_CONFIDENCE_SCORE == 90.0)

    check("OpenAIProvider confidence = 90 (native)",
          OpenAIProvider._DEFAULT_CONFIDENCE_SCORE == 90.0)

    # Aggregator providers: 70
    check("OpenRouterProvider confidence = 70 (aggregator)",
          OpenRouterProvider._DEFAULT_CONFIDENCE_SCORE == 70.0)

    check("GroqProvider confidence = 70 (aggregator)",
          GroqProvider._DEFAULT_CONFIDENCE_SCORE == 70.0)

    # Local provider: 60
    check("OllamaProvider confidence = 60 (local)",
          OllamaProvider._DEFAULT_CONFIDENCE_SCORE == 60.0)


# ============================================================================
# 10. ModelProvider ABC
# ============================================================================
def test_model_provider_abc():
    """ModelProvider es una clase abstracta con metodos requeridos."""
    print("\n  --- 10. ModelProvider ABC ---")

    check("ModelProvider tiene metodo abstracto 'name'",
          hasattr(ModelProvider, 'name'))

    check("ModelProvider tiene metodo abstracto 'is_available'",
          hasattr(ModelProvider, 'is_available'))

    check("ModelProvider tiene metodo abstracto 'get_models'",
          hasattr(ModelProvider, 'get_models'))

    check("ModelProvider tiene metodo abstracto 'call'",
          hasattr(ModelProvider, 'call'))

    check("ModelProvider tiene 'confidence_score' property",
          hasattr(ModelProvider, 'confidence_score'))

    check("ModelProvider tiene '_safe_extract_content' estatico",
          hasattr(ModelProvider, '_safe_extract_content'))

    check("ModelProvider tiene '_extract_http_error' estatico",
          hasattr(ModelProvider, '_extract_http_error'))


# ============================================================================
# 11. _safe_extract_content
# ============================================================================
def test_safe_extract_content():
    """_safe_extract_content extrae content de forma segura."""
    print("\n  --- 11. _safe_extract_content ---")

    # Respuesta normal
    resp_ok = {"choices": [{"message": {"content": "Hola"}}]}
    check("Respuesta normal -> 'Hola'",
          ModelProvider._safe_extract_content(resp_ok) == "Hola")

    # choices vacio
    resp_empty = {"choices": []}
    check("choices vacio -> ''",
          ModelProvider._safe_extract_content(resp_empty) == "")

    # choices None
    resp_none = {"choices": None}
    check("choices None -> ''",
          ModelProvider._safe_extract_content(resp_none) == "")

    # message None
    resp_msg_none = {"choices": [{"message": None}]}
    check("message None -> ''",
          ModelProvider._safe_extract_content(resp_msg_none) == "")

    # content None
    resp_content_none = {"choices": [{"message": {"content": None}}]}
    check("content None -> ''",
          ModelProvider._safe_extract_content(resp_content_none) == "")

    # Sin clave 'choices'
    resp_no_choices = {"data": "algo"}
    check("Sin 'choices' -> ''",
          ModelProvider._safe_extract_content(resp_no_choices) == "")

    # Custom default
    resp_custom = {"choices": []}
    check("Custom default -> 'fallback'",
          ModelProvider._safe_extract_content(resp_custom, "fallback") == "fallback")


# ============================================================================
# 12. _extract_http_error
# ============================================================================
def test_extract_http_error():
    """_extract_http_error parsea errores HTTP con detalle."""
    print("\n  --- 12. _extract_http_error ---")

    # Simular respuesta HTTP con error
    class FakeResp:
        def __init__(self, status_code, json_data, text=""):
            self.status_code = status_code
            self._json = json_data
            self.text = text

        def json(self):
            return self._json

    # Error con formato OpenRouter {"error": {"code": 429, "message": "..."}}
    resp_429 = FakeResp(429, {"error": {"code": 429, "message": "Rate limit exceeded"}})
    result = ModelProvider._extract_http_error(resp_429, "model-1", "openrouter")
    check("Error 429: success=False", result["success"] == False)
    check("Error 429: http_status=429", result["http_status"] == 429)
    check("Error 429: contiene 'Rate limit'",
          "Rate limit" in result["error"])
    check("Error 429: model_used='model-1'",
          result["model_used"] == "model-1")
    check("Error 429: provider='openrouter'",
          result["provider"] == "openrouter")

    # Error con formato FastAPI {"detail": "..."}
    resp_404 = FakeResp(404, {"detail": "Model not found"})
    result_404 = ModelProvider._extract_http_error(resp_404, "m2", "anthropic")
    check("Error 404 con 'detail': contiene 'Model not found'",
          "Model not found" in result_404["error"])

    # Error con cuerpo no-JSON (json() lanza excepcion)
    class FakeResp500:
        status_code = 500
        text = "Internal Server Error"
        def json(self):
            raise Exception("not json")
    resp_txt = FakeResp500()
    result_500 = ModelProvider._extract_http_error(resp_txt, "m3", "groq")
    check("Error 500 texto plano: contiene 'Internal Server Error'",
          "Internal Server Error" in result_500["error"])


# ============================================================================
# 13. ProviderManager singleton
# ============================================================================
def test_provider_manager_singleton():
    """ProviderManager instancia correctamente (puede no tener providers sin .env)."""
    print("\n  --- 13. ProviderManager ---")

    # Instanciar sin .env: puede tener 0 providers (sin API keys)
    # pero la instancia no debe crashear
    try:
        pm = ProviderManager()
        check("ProviderManager() instancia sin crashear", True)
        check("providers es un dict",
              isinstance(pm.providers, dict))
    except Exception as e:
        check(f"ProviderManager() instancia sin crashear",
              False, f"Exception: {e}")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  model_broker/tests/test_providers.py")
    print("  Tests de providers.py: prefijos, filtros, confidence, HTTP, ABC")
    print("=" * 70)

    test_provider_prefixes()
    test_prefix_to_provider()
    test_make_prefixed_id()
    test_parse_prefixed_id()
    test_is_chat_model()
    test_non_chat_patterns()
    test_infer_capabilities()
    test_get_fake_free_ids()
    test_confidence_scores()
    test_model_provider_abc()
    test_safe_extract_content()
    test_extract_http_error()
    test_provider_manager_singleton()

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