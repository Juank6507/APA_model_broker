#!/usr/bin/env python3
# model_broker/tests/test_broker.py
#
# Tests reutilizables para model_broker/broker.py
# Cubre: call() [task_type, prefijo, sin prefijo, fallback, contexto, enriquecido],
#        get_models() [filtros, contrato APA], get_status() [campos completos],
#        _build_messages, _is_context_error, _filter_text_models.
#
# Modo: 100% mock (sin APIs, sin claves, sin red).
#
# Ejecucion:
#   python -m model_broker.tests.test_broker
#   python model_broker/tests/test_broker.py

import sys
import os

# Asegurar que model_broker es importable desde cualquier ubicacion
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_this_dir)  # model_broker/
_root_dir = os.path.dirname(_pkg_dir)   # APA/
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from model_broker.broker import ModelBroker
from model_broker.pool import PoolEntry, pool

# ============================================================================
# Infraestructura de test
# ============================================================================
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
# Setup: limpiar pool y mockear providers
# ============================================================================

pool.clear()
broker = ModelBroker()
from model_broker.providers import provider_manager

_real_providers = dict(provider_manager.providers)


class _MockProvider:
    """Provider mock que simula call() con resultado configurable."""

    def __init__(self, name, confidence=70.0, call_result=None):
        self.name = name
        self._confidence = confidence
        self._call_result = call_result
        self._call_count = 0
        self._last_call_args = None

    @property
    def confidence_score(self):
        return self._confidence

    def call(self, model_id, messages, max_tokens=2000, temperature=0.1):
        self._call_count += 1
        self._last_call_args = {
            "model_id": model_id, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
        }
        if self._call_result is not None:
            return dict(self._call_result, model_used=model_id,
                        provider=self.name)
        return {
            "content": f"Respuesta de {self.name} para {model_id}",
            "model_used": model_id,
            "provider": self.name,
            "success": True,
            "error": None,
            "http_status": 200,
        }

    def is_available(self):
        return True


_mock_openrouter = _MockProvider("openrouter", confidence=70.0)
_mock_anthropic = _MockProvider("anthropic", confidence=90.0)
_mock_groq = _MockProvider("groq", confidence=70.0)

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}

# ============================================================================
# TESTS
# ============================================================================

print("=" * 70)
print("  model_broker/tests/test_broker.py")
print("  Tests de broker.py: call (v2), get_models, get_status")
print("=" * 70)

# --- 1. Setup del pool ---
print("\n  --- 1. Setup del pool ---")

pool.add_entry(PoolEntry(
    provider="openrouter",
    model_id="OPR:anthropic/claude-opus-4-6",
    context_length=200000, is_free=True, provider_confidence=70.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="anthropic",
    model_id="ANT:claude-opus-4-6",
    context_length=200000, is_free=False, provider_confidence=90.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="groq",
    model_id="GRQ:llama-3.1-8b",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=60.0, apa_score=60.0, health_status="unknown",
    capabilities=["general"], pricing={},
))
pool.add_entry(PoolEntry(
    provider="openrouter",
    model_id="OPR:meta-llama/llama-3.1-70b-instruct",
    context_length=128000, is_free=False, provider_confidence=70.0,
    arena_score=72.0, apa_score=72.0, health_status="failed",
    capabilities=["instruction"],
))
# Modelo de audio para filtrado de texto
pool.add_entry(PoolEntry(
    provider="openrouter",
    model_id="OPR:whisper-large-v3",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=50.0, apa_score=50.0, health_status="available",
    capabilities=["audio"],
))
# Modelo con contexto grande para retry
pool.add_entry(PoolEntry(
    provider="openrouter",
    model_id="OPR:google/gemini-2.5-pro",
    context_length=1000000, is_free=False, provider_confidence=75.0,
    arena_score=88.0, apa_score=88.0, health_status="available",
    capabilities=["coding", "reasoning", "generation"],
    pricing={"prompt": 1.25, "completion": 10.0},
))

check("Pool tiene 6 entries", pool.size() == 6, f"got {pool.size()}")
check("claude-opus-4-6 en 2 providers",
      len(pool.get_entries_for_model("ANT:claude-opus-4-6")) == 1
      and len(pool.get_entries_for_model("OPR:anthropic/claude-opus-4-6")) == 1,
      "pool entries no encontradas por exact model_id")


# --- 2. call() CASO A: con prefijo -> provider directo ---
print("\n  --- 2. call() con prefijo (provider directo) ---")

messages = [{"role": "user", "content": "Hola"}]

result = broker.call(model_id="ANT:claude-opus-4-6", messages=messages)
check("call ANT: devuelve success=True", result.get("success") == True,
      f"got {result.get('success')}")
check("call ANT: provider = 'anthropic'", result.get("provider") == "anthropic",
      f"got {result.get('provider')}")
check("call ANT: model_used tiene claude-opus-4-6",
      "claude-opus-4-6" in (result.get("model_used") or ""),
      f"got {result.get('model_used')}")
check("call ANT: content no vacio",
      bool(result.get("content", "")),
      f"got '{result.get('content', '')}'")
check("call ANT: http_status = 200", result.get("http_status") == 200,
      f"got {result.get('http_status')}")

result_opr = broker.call(model_id="OPR:anthropic/claude-opus-4-6",
                          messages=messages)
check("call OPR: devuelve success=True", result_opr.get("success") == True,
      f"got {result_opr.get('success')}")
check("call OPR: provider = 'openrouter'",
      result_opr.get("provider") == "openrouter",
      f"got {result_opr.get('provider')}")


# --- 3. call() CASO A: prefijo no reconocido ---
print("\n  --- 3. call() prefijo no reconocido ---")

result_bad = broker.call(model_id="XXX:modelo-falso", messages=messages)
check("prefijo no reconocido: success=False",
      result_bad.get("success") == False)
check("prefijo no reconocido: tiene error",
      bool(result_bad.get("error", "")))


# --- 4. call() CASO A: provider no registrado ---
print("\n  --- 4. call() provider no registrado ---")

provider_manager.providers = {"openrouter": _mock_openrouter}
result_nr = broker.call(model_id="ANT:claude-opus-4-6", messages=messages)
check("provider no registrado: success=False",
      result_nr.get("success") == False)
check("provider no registrado: tiene error",
      bool(result_nr.get("error", "")))

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 5. call() CASO B: sin prefijo -> elige mejor provider ---
print("\n  --- 5. call() sin prefijo (seleccion automatica) ---")

result_no_pref = broker.call(model_id="claude-opus-4-6", messages=messages)
check("sin prefijo: success=True", result_no_pref.get("success") == True,
      f"got {result_no_pref.get('success')}")
check("sin prefijo: provider es openrouter o anthropic",
      result_no_pref.get("provider") in ("openrouter", "anthropic"),
      f"got {result_no_pref.get('provider')}")
check("sin prefijo: content no vacio",
      bool(result_no_pref.get("content", "")))


# --- 6. call() CASO B: modelo no encontrado ---
print("\n  --- 6. call() modelo no encontrado en pool ---")

result_nf = broker.call(model_id="modelo-inexistente-xyz", messages=messages)
check("modelo no encontrado: success=False",
      result_nf.get("success") == False)
_err = result_nf.get("error") or ""
check("modelo no encontrado: error contiene 'no encontrado'",
      "no encontrado" in _err,
      f"error='{_err}'")


# --- 7. call() fallback: primer provider falla, segundo funciona ---
print("\n  --- 7. call() fallback automatico ---")

_mock_anthropic_failing = _MockProvider(
    "anthropic", confidence=90.0,
    call_result={"content": "", "success": False,
                 "error": "402 Payment Required", "http_status": 402}
)
provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic_failing,
}

result_fb = broker.call(model_id="claude-opus-4-6", messages=messages)
check("fallback: success=True (openrouter rescata)",
      result_fb.get("success") == True,
      f"got {result_fb.get('success')}")
check("fallback: provider final = 'openrouter'",
      result_fb.get("provider") == "openrouter",
      f"got {result_fb.get('provider')}")

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 8. call() fallback: todos fallan ---
print("\n  --- 8. call() todos los providers fallan ---")

_mock_all_fail = _MockProvider(
    "anthropic", confidence=90.0,
    call_result={"content": "", "success": False,
                 "error": "500 Server Error", "http_status": 500}
)
_mock_openrouter_fail = _MockProvider(
    "openrouter", confidence=70.0,
    call_result={"content": "", "success": False,
                 "error": "429 Rate Limited", "http_status": 429}
)
provider_manager.providers = {
    "openrouter": _mock_openrouter_fail,
    "anthropic": _mock_all_fail,
}

result_all_fail = broker.call(model_id="claude-opus-4-6", messages=messages,
                               max_fallbacks=3)
check("todos fallan: success=False",
      result_all_fail.get("success") == False)
check("todos fallan: tiene error",
      bool(result_all_fail.get("error", "")))

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 9. call() CASO C: task_type con pool poblado ---
print("\n  --- 9. call() modo task_type (seleccion automatica) ---")

result_task = broker.call(task_type="coding",
                          user_prompt="escribe un hola mundo")
check("call(task_type): retorna dict", isinstance(result_task, dict))
check("call(task_type): success=True",
      result_task.get("success") == True,
      f"got {result_task.get('success')}")
check("call(task_type): content no vacio",
      bool(result_task.get("content", "")),
      f"content='{result_task.get('content', '')}'")
check("call(task_type): model_used no vacio",
      bool(result_task.get("model_used", "")),
      f"model_used='{result_task.get('model_used', '')}'")
check("call(task_type): provider no vacio",
      result_task.get("provider") is not None,
      f"provider='{result_task.get('provider')}'")


# --- 10. call() task_type con system_prompt + user_prompt ---
print("\n  --- 10. call() task_type con system/user prompts ---")

result_sp = broker.call(task_type="planning",
                        system_prompt="Eres un planificador experto",
                        user_prompt="Planifica un proyecto")
check("call(task_type, system, user): success=True",
      result_sp.get("success") == True)

_called_provider = None
for pname, pobj in provider_manager.providers.items():
    if pobj._call_count > 0:
        _called_provider = pobj
        break
if _called_provider and _called_provider._last_call_args:
    _msgs = _called_provider._last_call_args.get("messages", [])
    check("system+user: 2 mensajes enviados al provider",
          len(_msgs) == 2,
          f"got {len(_msgs)} mensajes")
    if len(_msgs) >= 2:
        check("primer mensaje es system", _msgs[0]["role"] == "system")
        check("segundo mensaje es user", _msgs[1]["role"] == "user")
    else:
        check("primer mensaje es system", False, "no hay 2 mensajes")
        check("segundo mensaje es user", False, "no hay 2 mensajes")
else:
    check("system+user: 2 mensajes enviados al provider", False,
          "no se encontro provider llamado")
    check("primer mensaje es system", False, "no se encontro provider")
    check("segundo mensaje es user", False, "no se encontro provider")


# --- 11. call() task_type sin modelos de texto ---
print("\n  --- 11. call() task_type sin modelos disponibles ---")

pool.clear()
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:whisper-large-v3",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=50.0, apa_score=50.0, health_status="available",
    capabilities=["audio"],
))

result_empty = broker.call(task_type="coding", user_prompt="test")
check("sin modelos de texto: success=False",
      result_empty.get("success") == False)
check("sin modelos de texto: error menciona task_type",
      "task_type" in (result_empty.get("error") or ""),
      f"error='{result_empty.get('error', '')}'")

# Restaurar pool completo
pool.clear()
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:anthropic/claude-opus-4-6",
    context_length=200000, is_free=True, provider_confidence=70.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="anthropic", model_id="ANT:claude-opus-4-6",
    context_length=200000, is_free=False, provider_confidence=90.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="groq", model_id="GRQ:llama-3.1-8b",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=60.0, apa_score=60.0, health_status="unknown",
    capabilities=["general"], pricing={},
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:meta-llama/llama-3.1-70b-instruct",
    context_length=128000, is_free=False, provider_confidence=70.0,
    arena_score=72.0, apa_score=72.0, health_status="failed",
    capabilities=["instruction"],
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:whisper-large-v3",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=50.0, apa_score=50.0, health_status="available",
    capabilities=["audio"],
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:google/gemini-2.5-pro",
    context_length=1000000, is_free=False, provider_confidence=75.0,
    arena_score=88.0, apa_score=88.0, health_status="available",
    capabilities=["coding", "reasoning", "generation"],
    pricing={"prompt": 1.25, "completion": 10.0},
))
# --- 12. call() contexto excedido -> auto-retry ---
print("\n  --- 12. call() contexto excedido -> auto-retry ---")

import types

_mock_openrouter_ctx = _MockProvider("openrouter", confidence=70.0)

def _ctx_aware_call(self, model_id, messages, max_tokens=2000, temperature=0.1):
    self._call_count += 1
    self._last_call_args = {
        "model_id": model_id, "messages": messages,
        "max_tokens": max_tokens, "temperature": temperature,
    }
    if "claude" in model_id:
        return {
            "content": "", "model_used": model_id,
            "provider": self.name, "success": False,
            "error": "context length exceeded: input too large",
            "http_status": 400,
        }
    return {
        "content": f"Respuesta de {self.name} para {model_id}",
        "model_used": model_id, "provider": self.name,
        "success": True, "error": None, "http_status": 200,
    }

_mock_openrouter_ctx.call = types.MethodType(_ctx_aware_call, _mock_openrouter_ctx)

provider_manager.providers = {
    "openrouter": _mock_openrouter_ctx,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}

# Bajar score de gemini para que elija claude primero
for e in pool.get_all_entries():
    if "gemini" in e.model_id:
        e.arena_score = None
        e.apa_score = None
        break

result_ctx = broker.call(task_type="coding", user_prompt="texto largo",
                         max_tokens=1000)
check("contexto retry: success=True (gemini rescata)",
      result_ctx.get("success") == True,
      f"got success={result_ctx.get('success')}, "
      f"error='{result_ctx.get('error', '')}'")
check("contexto retry: provider es openrouter (gemini via OPR)",
      result_ctx.get("provider") == "openrouter",
      f"got provider={result_ctx.get('provider')}")
_total_calls = provider_manager.providers["openrouter"]._call_count
check("contexto retry: se hicieron 2+ llamadas (intento + retry)",
      _total_calls >= 2,
      f"got {_total_calls} OPR calls")

# Restaurar gemini score
for e in pool.get_all_entries():
    if "gemini" in e.model_id:
        e.arena_score = 88.0
        e.apa_score = 88.0
        break

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 13. call() contexto excedido sin alternativa ---
print("\n  --- 13. call() contexto excedido sin alternativa ---")

pool_small = [e for e in pool.get_all_entries() if "gemini" not in e.model_id]
pool.clear()
for e in pool_small:
    pool.add_entry(e)

_mock_openrouter_ctx2 = _MockProvider("openrouter", confidence=70.0)

def _always_ctx_fail(self, model_id, messages, max_tokens=2000, temperature=0.1):
    self._call_count += 1
    self._last_call_args = {
        "model_id": model_id, "messages": messages,
        "max_tokens": max_tokens, "temperature": temperature,
    }
    return {
        "content": "", "model_used": model_id,
        "provider": self.name, "success": False,
        "error": "maximum context length exceeded",
        "http_status": 400,
    }
_mock_openrouter_ctx2.call = types.MethodType(_always_ctx_fail, _mock_openrouter_ctx2)

provider_manager.providers = {
    "openrouter": _mock_openrouter_ctx2,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}

result_no_retry = broker.call(task_type="coding", user_prompt="test")
check("sin alternativa: success=False",
      result_no_retry.get("success") == False,
      f"got success={result_no_retry.get('success')}")
_err_ctx = (result_no_retry.get("error") or "").lower()
check("sin alternativa: tiene error de contexto",
      "context" in _err_ctx or "exceeded" in _err_ctx,
      f"error='{result_no_retry.get('error', '')}'")

# Restaurar pool completo
pool.clear()
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:anthropic/claude-opus-4-6",
    context_length=200000, is_free=True, provider_confidence=70.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="anthropic", model_id="ANT:claude-opus-4-6",
    context_length=200000, is_free=False, provider_confidence=90.0,
    arena_score=85.0, apa_score=85.0, health_status="available",
    capabilities=["coding", "reasoning"],
    pricing={"prompt": 15.0, "completion": 75.0},
))
pool.add_entry(PoolEntry(
    provider="groq", model_id="GRQ:llama-3.1-8b",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=60.0, apa_score=60.0, health_status="unknown",
    capabilities=["general"], pricing={},
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:meta-llama/llama-3.1-70b-instruct",
    context_length=128000, is_free=False, provider_confidence=70.0,
    arena_score=72.0, apa_score=72.0, health_status="failed",
    capabilities=["instruction"],
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:whisper-large-v3",
    context_length=8192, is_free=True, provider_confidence=70.0,
    arena_score=50.0, apa_score=50.0, health_status="available",
    capabilities=["audio"],
))
pool.add_entry(PoolEntry(
    provider="openrouter", model_id="OPR:google/gemini-2.5-pro",
    context_length=1000000, is_free=False, provider_confidence=75.0,
    arena_score=88.0, apa_score=88.0, health_status="available",
    capabilities=["coding", "reasoning", "generation"],
    pricing={"prompt": 1.25, "completion": 10.0},
))

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 14. call() resultado enriquecido (campos del contrato APA) ---
print("\n  --- 14. call() resultado enriquecido ---")

result_enriched = broker.call(model_id="ANT:claude-opus-4-6", messages=messages)
_contract_keys = [
    "success", "content", "model_used", "provider",
    "tokens_input", "tokens_output", "cost_usd",
    "latency_ms", "arena_score", "error",
]
for key in _contract_keys:
    check(f"resultado tiene '{key}'",
          key in result_enriched,
          f"missing key: {key}")

check("arena_score es float o None",
      result_enriched.get("arena_score") is None or
      isinstance(result_enriched.get("arena_score"), (int, float)),
      f"got {type(result_enriched.get('arena_score'))}")
check("latency_ms es int >= 0",
      isinstance(result_enriched.get("latency_ms"), int) and
      result_enriched.get("latency_ms") >= 0,
      f"got {result_enriched.get('latency_ms')}")
check("cost_usd es float >= 0",
      isinstance(result_enriched.get("cost_usd"), (int, float)) and
      result_enriched.get("cost_usd") >= 0,
      f"got {result_enriched.get('cost_usd')}")
check("tokens_input es int >= 0",
      isinstance(result_enriched.get("tokens_input"), int) and
      result_enriched.get("tokens_input") >= 0,
      f"got {result_enriched.get('tokens_input')}")
check("tokens_output es int >= 0",
      isinstance(result_enriched.get("tokens_output"), int) and
      result_enriched.get("tokens_output") >= 0,
      f"got {result_enriched.get('tokens_output')}")


# --- 15. call() cost_usd calculado desde pricing ---
print("\n  --- 15. call() cost_usd calculado desde pricing ---")

_mock_anthropic_tokens = _MockProvider(
    "anthropic", confidence=90.0,
    call_result={
        "content": "Hola mundo", "success": True,
        "error": None, "http_status": 200,
        "tokens_input": 1000, "tokens_output": 500,
        "cost_usd": 0.0,
    }
)
provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic_tokens,
    "groq": _mock_groq,
}

result_cost = broker.call(model_id="ANT:claude-opus-4-6", messages=messages)
check("cost_usd > 0 con pricing y tokens",
      result_cost.get("cost_usd", 0) > 0,
      f"got cost_usd={result_cost.get('cost_usd')}")
expected_cost = round((1000 * 15.0 + 500 * 75.0) / 1_000_000, 6)
check(f"cost_usd = {expected_cost}",
      result_cost.get("cost_usd") == expected_cost,
      f"expected {expected_cost}, got {result_cost.get('cost_usd')}")
check("tokens_input = 1000",
      result_cost.get("tokens_input") == 1000,
      f"got {result_cost.get('tokens_input')}")
check("tokens_output = 500",
      result_cost.get("tokens_output") == 500,
      f"got {result_cost.get('tokens_output')}")

provider_manager.providers = {
    "openrouter": _mock_openrouter,
    "anthropic": _mock_anthropic,
    "groq": _mock_groq,
}


# --- 16. _build_messages ---
print("\n  --- 16. _build_messages ---")

msgs1 = broker._build_messages(None, "sys", "user")
check("system+user: 2 mensajes", len(msgs1) == 2)
check("primer mensaje es system", msgs1[0]["role"] == "system")
msgs2 = broker._build_messages([{"role": "user", "content": "x"}], "", "")
check("messages prevalece sobre prompts", len(msgs2) == 1)
msgs3 = broker._build_messages(None, "", "solo user")
check("solo user: 1 mensaje", len(msgs3) == 1)
msgs4 = broker._build_messages(None, "", "")
check("sin prompts: genera 1 mensaje vacio", len(msgs4) == 1)
check("sin prompts: role = user", msgs4[0]["role"] == "user")


# --- 17. _is_context_error ---
print("\n  --- 17. _is_context_error ---")

check("detecta 'context'", broker._is_context_error("context length exceeded"))
check("detecta 'token limit'", broker._is_context_error("token limit reached"))
check("detecta 'too many tokens'", broker._is_context_error("too many tokens"))
check("detecta 'maximum context'",
      broker._is_context_error("maximum context length exceeded"))
check("detecta 'input too large'",
      broker._is_context_error("input too large for this model"))
check("NO detecta 'rate limit'",
      not broker._is_context_error("rate limit exceeded"))
check("NO detecta 'payment'",
      not broker._is_context_error("payment required"))
check("NO detecta vacio", not broker._is_context_error(""))
check("NO detecta None", not broker._is_context_error(None))


# --- 18. _filter_text_models ---
print("\n  --- 18. _filter_text_models ---")

text_e = PoolEntry(provider="p", model_id="gpt-4o", context_length=128000)
audio_e = PoolEntry(provider="p", model_id="whisper-large-v3", context_length=8192)
img_e = PoolEntry(provider="p", model_id="dall-e-3", context_length=8192)
tts_e = PoolEntry(provider="p", model_id="tts-1-hd", context_length=8192)
embed_e = PoolEntry(provider="p", model_id="text-embedding-3-small",
                    context_length=8192)
claude_e = PoolEntry(provider="p", model_id="claude-opus-4-6",
                     context_length=200000)

filtered = broker._filter_text_models(
    [text_e, audio_e, img_e, tts_e, embed_e, claude_e])
check("filtra a solo modelos de texto",
      len(filtered) == 2,
      f"got {len(filtered)}: {[e.model_id for e in filtered]}")
filtered_ids = [e.model_id for e in filtered]
check("gpt-4o sobrevive", "gpt-4o" in filtered_ids)
check("claude-opus-4-6 sobrevive", "claude-opus-4-6" in filtered_ids)


# --- 19. get_models() sin filtros (contrato APA) ---
print("\n  --- 19. get_models() sin filtros ---")

models = broker.get_models()
check("get_models() retorna lista", isinstance(models, list))
check("get_models() retorna 6 modelos", len(models) == 6,
      f"got {len(models)}")
if models:
    m = models[0]
    check("modelo tiene 'id' (contrato APA)", "id" in m)
    check("modelo tiene 'score' (contrato APA)", "score" in m)
    check("modelo tiene 'model_id'", "model_id" in m)
    check("modelo tiene 'provider'", "provider" in m)
    check("modelo tiene 'arena_score'", "arena_score" in m)
    check("modelo tiene 'health_status'", "health_status" in m)
    check("modelo tiene 'context_length'", "context_length" in m)
    check("modelo tiene 'is_free'", "is_free" in m)
    check("modelo tiene 'effective_score'", "effective_score" in m)
    check("modelo tiene 'capabilities'", "capabilities" in m)


# --- 20. get_models() ordenado por score descendente ---
print("\n  --- 20. get_models() orden por score ---")

scores = [m["effective_score"] for m in models]
check("modelos ordenados por score descendente",
      scores == sorted(scores, reverse=True),
      f"got {scores}")


# --- 21. get_models() con only_available ---
print("\n  --- 21. get_models() con only_available ---")

avail = broker.get_models(only_available=True)
check("only_available: solo disponibles",
      all(m["health_status"] == "available" for m in avail),
      f"statuses: {[m['health_status'] for m in avail]}")
check("only_available: 4 modelos",
      len(avail) == 4, f"got {len(avail)}")


# --- 22. get_models() con free_first ---
print("\n  --- 22. get_models() con free_first ---")

free_models = broker.get_models(free_first=True)
free_entries = [m for m in free_models if m["is_free"]]
paid_entries = [m for m in free_models if not m["is_free"]]
check("free_first: todos free antes que paid",
      len(free_entries) > 0 and len(paid_entries) > 0 and
      free_models.index(free_entries[-1]) < free_models.index(paid_entries[0]),
      f"free={len(free_entries)}, paid={len(paid_entries)}")


# --- 23. get_models() con min_context ---
print("\n  --- 23. get_models() con min_context ---")

big_ctx = broker.get_models(min_context=100000)
check("min_context=100k: todos >= 100k",
      all(m["context_length"] >= 100000 for m in big_ctx),
      f"contexts: {[m['context_length'] for m in big_ctx]}")
check("min_context=100k: 4 modelos",
      len(big_ctx) == 4, f"got {len(big_ctx)}")


# --- 24. get_models() con exclude_statuses ---
print("\n  --- 24. get_models() con exclude_statuses ---")

no_failed = broker.get_models(exclude_statuses=["failed"])
check("exclude failed: ninguno health='failed'",
      all(m["health_status"] != "failed" for m in no_failed))
check("exclude failed: 5 modelos",
      len(no_failed) == 5, f"got {len(no_failed)}")


# --- 25. get_status() campos ---
print("\n  --- 25. get_status() campos ---")

status = broker.get_status()
check("get_status() retorna dict", isinstance(status, dict))
check("tiene 'initialized'", "initialized" in status)
check("tiene 'pool_size'", "pool_size" in status)
check("tiene 'health_summary'", "health_summary" in status)
check("tiene 'arena_available'", "arena_available" in status)
check("tiene 'arena_model_count'", "arena_model_count" in status)
check("tiene 'providers_count'", "providers_count" in status)
check("tiene 'providers_available'", "providers_available" in status)
check("tiene 'top_models'", "top_models" in status)


# --- 26. get_status() valores ---
print("\n  --- 26. get_status() valores ---")

check("pool_size == 6", status["pool_size"] == 6,
      f"got {status['pool_size']}")
check("providers_count == 3",
      status["providers_count"] == 3,
      f"got {status['providers_count']}")
check("top_models es lista", isinstance(status["top_models"], list))
check("top_models tiene <= 5 entries",
      len(status["top_models"]) <= 5,
      f"got {len(status['top_models'])}")
if status["top_models"]:
    top0 = status["top_models"][0]
    check("top_model[0] tiene 'model_id'", "model_id" in top0)
    check("top_model[0] tiene 'provider'", "provider" in top0)
    check("top_model[0] tiene 'score'", "score" in top0)
    check("top_model[0] tiene 'health'", "health" in top0)


# --- 27. get_status() top_models ordenado ---
print("\n  --- 27. get_status() top_models ordenado ---")

if len(status["top_models"]) >= 2:
    top_scores = [t["score"] for t in status["top_models"]]
    check("top_models ordenado por score descendente",
          top_scores == sorted(top_scores, reverse=True),
          f"got {top_scores}")
else:
    check("top_models ordenado (saltado: <2)", True)


# --- 28. get_status() health_summary ---
print("\n  --- 28. get_status() health_summary ---")

hs = status["health_summary"]
check("health_summary es dict", isinstance(hs, dict))
check("health_summary tiene 'available'",
      "available" in hs, f"keys: {list(hs.keys())}")
check("health_summary['available'] == 4",
      hs.get("available") == 4, f"got {hs.get('available')}")


# --- 29. Limpieza ---
print("\n  --- 29. Limpieza final ---")

pool.clear()
provider_manager.providers = _real_providers
check("Pool limpio tras tests", pool.size() == 0)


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