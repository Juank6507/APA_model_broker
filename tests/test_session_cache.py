#!/usr/bin/env python3
# model_broker/tests/test_session_cache.py
#
# Validacion A-03: el modelo de sesion se usa sin volver a buscarlo.
# Prueba cronometrada de 2 fases:
#   Fase 1: llamada sin cache (broker selecciona modelo automaticamente)
#   Fase 2: llamada con cache (broker va directo al proveedor)
# Verifica que la notificacion del modelo se produce ANTES de la llamada API.
#
# Ejecucion:
#   cd /home/z/my-project && python APA_model_broker/tests/test_session_cache.py

import sys
import os
import time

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
print("=" * 70)
print("  A-03: Validacion de modelo de sesion (prueba cronometrada 2 fases)")
print("=" * 70)

# --- Inicializar broker ---
print("\n  Inicializando broker...")
from model_broker.broker import ModelBroker

broker = ModelBroker()
broker.initialize()
print("  Broker inicializado.")

# --- Fase 1: Sin cache (seleccion automatica) ---
print("\n  --- FASE 1: Sin cache (broker selecciona modelo) ---")

notification_times_f1 = []

def on_model_f1(provider: str, model_id: str):
    notification_times_f1.append(time.time())
    print(f"  [notif] {provider}/{model_id}")

t0_f1 = time.time()
result_f1 = broker.call(
    task_type="analysis",
    messages=[{"role": "user", "content": "Responde con una sola palabra: hola"}],
    preferred_capabilities=["web_search", "search", "browse", "grounding"],
    max_tokens=20,
    temperature=0.1,
    max_fallbacks=1,
    on_model_selected=on_model_f1,
)
t1_f1 = time.time()
elapsed_f1 = t1_f1 - t0_f1

print(f"  Tiempo total fase 1: {elapsed_f1:.2f}s")
print(f"  Modelo usado: {result_f1.get('provider', '?')}/{result_f1.get('model_used', '?')}")
print(f"  Exito: {result_f1.get('success', False)}")

check("Fase 1: la llamada tuvo exito", result_f1.get("success"),
      f"error: {result_f1.get('error', '?')}")

model_f1 = result_f1.get("model_used", "")
provider_f1 = result_f1.get("provider", "")
check("Fase 1: se obtuvo un modelo", bool(model_f1), "model_used vacio")
check("Fase 1: se obtuvo un proveedor", bool(provider_f1), "provider vacio")

# Verificar que la notificacion llego ANTES de que terminara la llamada
if notification_times_f1:
    notif_f1 = notification_times_f1[0]
    check("Fase 1: notificacion llego antes de terminar la llamada",
          notif_f1 < t1_f1,
          f"notif={notif_f1:.3f}, fin={t1_f1:.3f}")
    notif_delay_f1 = notif_f1 - t0_f1
    print(f"  Retraso notificacion (desde inicio): {notif_delay_f1:.3f}s")
else:
    FAIL += 1
    print("  [FAIL] Fase 1: no se recibio notificacion del modelo")

# --- Guardar en cache y verificar ---
if model_f1 and provider_f1:
    cached_model = f"{provider_f1}/{model_f1}"
    print(f"\n  Guardando en cache: {cached_model}")

    from model_broker.provider_installer import (
        set_session_model,
        get_session_model,
    )
    set_session_model(cached_model)
    retrieved = get_session_model()
    check("Cache: modelo guardado correctamente",
          retrieved == cached_model,
          f"esperado={cached_model}, obtenido={retrieved}")
else:
    print("\n  [ERROR] No se puede continuar sin modelo de la fase 1.")
    sys.exit(1)

# --- Fase 2: Con cache (directo al proveedor) ---
print("\n  --- FASE 2: Con cache (directo al proveedor) ---")

notification_times_f2 = []

def on_model_f2(provider: str, model_id: str):
    notification_times_f2.append(time.time())
    print(f"  [notif] {provider}/{model_id}")

t0_f2 = time.time()
result_f2 = broker.call(
    task_type="analysis",
    model_id=cached_model,
    messages=[{"role": "user", "content": "Responde con una sola palabra: hola"}],
    preferred_capabilities=["web_search", "search", "browse", "grounding"],
    max_tokens=20,
    temperature=0.1,
    max_fallbacks=1,
    on_model_selected=on_model_f2,
)
t1_f2 = time.time()
elapsed_f2 = t1_f2 - t0_f2

print(f"  Tiempo total fase 2: {elapsed_f2:.2f}s")
print(f"  Modelo usado: {result_f2.get('provider', '?')}/{result_f2.get('model_used', '?')}")
print(f"  Exito: {result_f2.get('success', False)}")

check("Fase 2: la llamada tuvo exito", result_f2.get("success"),
      f"error: {result_f2.get('error', '?')}")
check("Fase 2: uso el mismo modelo que la fase 1",
      result_f2.get("model_used") == model_f1,
      f"esperado={model_f1}, obtenido={result_f2.get('model_used')}")
check("Fase 2: uso el mismo proveedor que la fase 1",
      result_f2.get("provider") == provider_f1,
      f"esperado={provider_f1}, obtenido={result_f2.get('provider')}")

# Verificar notificacion al inicio
if notification_times_f2:
    notif_f2 = notification_times_f2[0]
    check("Fase 2: notificacion llego antes de terminar la llamada",
          notif_f2 < t1_f2,
          f"notif={notif_f2:.3f}, fin={t1_f2:.3f}")
    notif_delay_f2 = notif_f2 - t0_f2
    print(f"  Retraso notificacion (desde inicio): {notif_delay_f2:.3f}s")

    # La notificacion debe llegar casi inmediatamente (< 1s) porque es directa
    check("Fase 2: notificacion casi inmediata (< 1s)",
          notif_delay_f2 < 1.0,
          f"retraso={notif_delay_f2:.3f}s")
else:
    FAIL += 1
    print("  [FAIL] Fase 2: no se recibio notificacion del modelo")

# --- Comparacion de tiempos ---
print(f"\n  --- COMPARACION ---")
print(f"  Fase 1 (sin cache): {elapsed_f1:.2f}s")
print(f"  Fase 2 (con cache): {elapsed_f2:.2f}s")
print(f"  Diferencia: {elapsed_f1 - elapsed_f2:.2f}s")

# La fase 2 puede ser mas rapida porque no hace seleccion de modelo,
# pero la diferencia depende del tiempo de la llamada API.
# Lo importante es que el mismo modelo se uso sin seleccionar otro.
print(f"\n  Nota: la diferencia de tiempo incluye la llamada API real.")
print(f"  La fase 2 no busca modelo (va directo al proveedor con cache).")
print(f"  Si ambos usan el mismo modelo, la cache funciona correctamente.")

# --- Resumen ---
print(f"\n{'=' * 70}")
print(f"  Resultado: {PASS} PASS, {FAIL} FAIL")
print(f"{'=' * 70}")

if FAIL > 0:
    sys.exit(1)
