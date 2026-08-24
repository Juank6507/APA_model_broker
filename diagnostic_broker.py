#!/usr/bin/env python3
"""
diagnostic_broker.py — Diagnóstico completo de Model Broker
Ejecutar desde la raíz del proyecto:  python diagnostic_broker.py
Muestra paso a paso dónde falla la cadena: .env → providers → pool → probe.
"""

import sys
import os
import time
import json
import traceback
from pathlib import Path

# Asegurar que el paquete model_broker es importable
# El script está en model_broker/, el paquete está en su directorio padre
mb_dir = Path(__file__).resolve().parent
parent_dir = mb_dir.parent
# Insertar AL INICIO de sys.path para tener prioridad
sys.path.insert(0, str(parent_dir))

# Limpiar __pycache__ para forzar recompilacion (evita codigo viejo cacheado)
import shutil
_pycache_dirs = list(mb_dir.rglob("__pycache__"))
_cleaned = 0
for _pc in _pycache_dirs:
    if _pc.is_dir():
        try:
            shutil.rmtree(str(_pc))
            _cleaned += 1
        except Exception as e:
            print(f"  [DEBUG] No se pudo eliminar {_pc}: {e}")
if _cleaned:
    print(f"  [DEBUG] {_cleaned} directorio(s) __pycache__ eliminados para forzar recompilacion fresca")
else:
    print(f"  [DEBUG] No se encontraron __pycache__ (importacion limpia)")

# También asegurarnos de que no hay un model_broker.py suelto
clear_names = [k for k in sys.modules if k.startswith('model_broker')]
for cn in clear_names:
    del sys.modules[cn]

SEPARATOR = "=" * 70
PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"
INFO = "\033[94mℹ\033[0m"

results = []  # (ok, msg)

def report(ok, step, msg=""):
    icon = PASS if ok else FAIL
    status = "OK" if ok else "FAIL"
    print(f"  {icon} [{status}] {step}")
    if msg and not ok:
        print(f"         {msg}")
    results.append((ok, step, msg))


def section(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


# ===================================================================
#  1. ARCHIVO .ENV
# ===================================================================
section("1. ARCHIVO .ENV")

env_candidates = [
    mb_dir / ".env",
    Path.cwd() / ".env",
    mb_dir.parent / ".env",
    mb_dir.parent.parent / ".env",
]

env_found = None
for c in env_candidates:
    r = c.resolve()
    if r.is_file():
        env_found = r
        report(True, f".env encontrado", f"Ruta: {r}")
        break

if not env_found:
    report(False, ".env NO encontrado", f"Buscado en: {[str(c) for c in env_candidates]}")
    print("\n  No se puede continuar sin .env. Abortando.")
    sys.exit(1)

# Leer claves directamente del archivo
env_keys = {}
with open(env_found, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        env_keys[k.strip()] = v.strip()

provider_keys = [
    "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
    "GROQ_API_KEY", "GITHUB_TOKEN", "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY", "HF_TOKEN", "DEEPSEEK_API_KEY",
    "GOOGLE_API_KEY", "MISTRAL_API_KEY", "CEREBRAS_API_KEY",
    "SILICONFLOW_API_KEY", "SAMBANOVA_API_KEY", "NOVITA_API_KEY",
    "COHERE_API_KEY", "CLOUDFLARE_API_TOKEN", "CF_ACCOUNT_ID",
]

filled = 0
for k in provider_keys:
    val = env_keys.get(k, "")
    if val:
        filled += 1

report(filled >= 10, f"API keys en .env: {filled}/{len(provider_keys)}",
       "Menos de 10 claves puede limitar proveedores" if filled < 10 else "")


# ===================================================================
#  2. CARGA DE SETTINGS_BRIDGE
# ===================================================================
section("2. SETTINGS_BRIDGE (carga de configuración)")

try:
    # --- 2a: Limpiar modulos y reimportar (simula arranque real) ---
    for cn in [k for k in sys.modules if k.startswith('model_broker')]:
        del sys.modules[cn]

    print("\n  --- Importando model_broker.settings_bridge (salida de debug) ---")
    import model_broker.settings_bridge as sb
    print("  --- Fin de la importacion ---\n")

    from model_broker.settings_bridge import settings as settings_real

    # --- 2a-1: Verificar QUE archivo se importo realmente ---
    print(f"  sb.__file__ = {sb.__file__}")
    expected_path = (mb_dir / "settings_bridge.py").resolve()
    actual_path = Path(sb.__file__).resolve()
    if actual_path == expected_path:
        report(True, f"settings_bridge importado desde ruta correcta")
    else:
        report(False, f"settings_bridge importado desde RUTA INCORRECTA",
               f"Esperada: {expected_path}\n         Real:    {actual_path}")

    report(settings_real.env_file_found, f"settings_bridge (arranque real): env_file_found={settings_real.env_file_found}")

    # Contar claves reales
    real_keys = 0
    for attr in ["openrouter_api_key", "anthropic_api_key", "openai_api_key",
                  "groq_api_key", "together_api_key", "fireworks_api_key",
                  "deepseek_api_key", "google_api_key", "mistral_api_key",
                  "cerebras_api_key", "siliconflow_api_key", "sambanova_api_key",
                  "novita_api_key", "cohere_api_key", "cloudflare_api_token"]:
        if getattr(settings_real, attr, "") and getattr(settings_real, attr, "").strip():
            real_keys += 1
    report(real_keys >= 10, f"Claves cargadas (arranque real): {real_keys}/15")

    # --- 2b: Verificar qué paths revisa _find_env_file ---
    from pathlib import Path as _P
    _this_dir = _P(sb.__file__).resolve().parent
    print(f"\n  Paths que revisa settings_bridge._find_env_file():")
    _candidates = [
        ("this_dir/.env (MB raíz)", _this_dir / ".env"),
        ("CWD/.env", _P.cwd() / ".env"),
        ("parent/.env", _this_dir.parent / ".env"),
        ("parent.parent/.env", _this_dir.parent.parent / ".env"),
    ]
    for label, path in _candidates:
        exists = path.is_file()
        icon = PASS if exists else FAIL
        print(f"    {icon} {label:30s} → {path}  {'EXISTS' if exists else 'NO EXISTE'}")

    # --- 2c: Verificar qué hay en os.environ AHORA ---
    env_keys_now = {}
    for k in ["OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
              "MISTRAL_API_KEY", "DEEPSEEK_API_KEY", "GROQ_API_KEY"]:
        v = os.environ.get(k, "")
        env_keys_now[k] = "✓ cargada" if v else "✗ vacía"
    print(f"\n  os.environ (después de import):")
    for k, v in env_keys_now.items():
        icon = PASS if "✓" in v else FAIL
        print(f"    {icon} {k:25s} {v}")

except Exception as e:
    report(False, "settings_bridge", traceback.format_exc())


# ===================================================================
#  3. INSTANCIACIÓN DE PROVIDERS
# ===================================================================
section("3. PROVIDER MANAGER (instanciación)")

try:
    from model_broker.providers import provider_manager

    report(len(provider_manager.providers) >= 5,
           f"Proveedores instanciados: {len(provider_manager.providers)}")

    for name in sorted(provider_manager.providers.keys()):
        prov = provider_manager.providers[name]
        try:
            avail = prov.is_available()
            models = prov.get_models() if avail else []
            status = f"available={avail}, modelos={len(models)}"
            report(avail, f"  {name:15s}", status)
        except Exception as e:
            report(False, f"  {name:15s}", str(e)[:120])

except Exception as e:
    report(False, "ProviderManager", traceback.format_exc())
    provider_manager = None


# ===================================================================
# 4. ARENA CACHE
# ===================================================================
section("4. ARENA RANKING (cache)")

try:
    from model_broker import arena_fetcher

    has_arena = arena_fetcher.is_arena_ranking_available()
    report(has_arena, "Arena data disponible desde cache")

    if has_arena:
        # Verificar que funciona get_score_for_model
        test_score = arena_fetcher.get_score_for_model("claude-opus-4-6")
        report(test_score is not None, f"get_score_for_model funciona (claude-opus-4-6 = {test_score})")
    else:
        report(False, "Arena data NO disponible",
               "Se poblará sin arena scores. Ejecuta refresh_arena_data() si hay red.")
except Exception as e:
    report(False, "Arena", traceback.format_exc())


# ===================================================================
# 5. HEALTH CACHE
# ===================================================================
section("5. HEALTH CACHE")

try:
    from model_broker import model_health
    model_health.ensure_loaded()

    health_data = model_health.get_all_health()
    report(True, f"Health cache cargado: {len(health_data)} modelos")

    if health_data:
        from collections import Counter
        statuses = Counter(v.get("status", "unknown") for v in health_data.values())
        report(True, f"Distribución: {dict(statuses)}")

        prev_avail = [k for k, v in health_data.items()
                      if isinstance(v, dict) and v.get("status") == "available"]
        report(len(prev_avail) > 0, f"Modelos 'available' de sesión anterior: {len(prev_avail)}")
    else:
        report(False, "Health cache vacío", "No hay datos de sesiones anteriores")
except Exception as e:
    report(False, "Health cache", traceback.format_exc())


# ===================================================================
# 6. POOL POPULATION
# ===================================================================
section("6. POOL (poblado)")

try:
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    broker.initialize(force=True)

    pool_entries = broker.get_all_pool_entries()
    report(len(pool_entries) > 0, f"Pool poblado: {len(pool_entries)} entries")

    if pool_entries:
        from collections import Counter
        prov_counts = Counter(e.provider for e in pool_entries)
        print(f"\n  Distribución por proveedor:")
        for prov_name, count in prov_counts.most_common():
            print(f"    {prov_name:15s} {count:4d} modelos")

        status_counts = Counter(e.health_status for e in pool_entries)
        print(f"\n  Distribución por estado:")
        for status, count in status_counts.most_common():
            print(f"    {status:25s} {count:4d}")

        with_arena = sum(1 for e in pool_entries
                         if e.arena_score is not None and e.arena_score > 0)
        report(with_arena > 0, f"Entries con Arena score: {with_arena}")

except Exception as e:
    report(False, "Pool population", traceback.format_exc())


# ===================================================================
#  7. PROBE REAL — probar 3 modelos de cada proveedor disponible
# ===================================================================
section("7. PROBE REAL (llamadas API a muestra de modelos)")

PROBE_MSG = [{"role": "user", "content": "Hi"}]

if provider_manager is None:
    print("  No se puede probar: ProviderManager no se instanció.")
    probe_results = {}
else:
    probe_results = {}
    for prov_name, prov in sorted(provider_manager.providers.items()):
        try:
            if not prov.is_available():
                probe_results[prov_name] = []
                continue

            models = prov.get_models()
            if not models:
                probe_results[prov_name] = []
                continue

            # Tomar hasta 3 modelos para probar
            sample = models[:3]
            probe_results[prov_name] = []

            for m in sample:
                mid = m.get("id", "")

                t0 = time.time()
                try:
                    result = prov.call(mid, PROBE_MSG, max_tokens=5, temperature=0.3)
                    elapsed_ms = int((time.time() - t0) * 1000)

                    if result and result.get("success") and result.get("content"):
                        probe_results[prov_name].append(
                            (mid, "available", elapsed_ms, None))
                    elif result:
                        # Defensivo: error puede ser None (clave existe con valor None)
                        error = result.get("error") or "sin contenido"
                        status = "available" if result.get("success") else "failed"
                        if "402" in error or "payment" in error.lower() or "balance" in error.lower():
                            status = "payment_required"
                        elif "429" in error or "rate" in error.lower():
                            status = "rate_limited"
                        elif "401" in error or "403" in error or "auth" in error.lower():
                            status = "auth_error"
                        probe_results[prov_name].append(
                            (mid, status, elapsed_ms, error[:120]))
                    else:
                        probe_results[prov_name].append(
                            (mid, "failed", 0, "respuesta vacía"))
                except Exception as call_err:
                    elapsed_ms = int((time.time() - t0) * 1000)
                    probe_results[prov_name].append(
                        (mid, "failed", elapsed_ms, str(call_err)[:120]))

        except Exception as e:
            probe_results[prov_name] = [("error_instancia", "failed", 0, str(e)[:100])]


# Mostrar resultados
available_total = 0
failed_total = 0
for prov_name, results_list in sorted(probe_results.items()):
    if not results_list:
        print(f"  {WARN} {prov_name:15s} — no disponible o sin modelos")
        continue

    for mid, status, lat, err in results_list:
        if status == "available":
            available_total += 1
            print(f"  {PASS} {prov_name:15s} {mid[:45]:45s} {lat:>5d}ms  OK")
        else:
            failed_total += 1
            err_short = (err or "")[:60]
            print(f"  {FAIL} {prov_name:15s} {mid[:45]:45s} {status:20s}  {err_short}")

report(available_total > 0, f"Probe: {available_total} disponibles, {failed_total} fallidos",
       "Ningún modelo responde — revisar API keys y saldo de cuentas" if available_total == 0 else "")


# ===================================================================
#  8. DIAGNÓSTICO DE PROVEEDORES FALLIDOS
# ===================================================================
if available_total == 0:
    section("8. DIAGNÓSTICO DE FALLAS")

    print("\n  Los proveedores fallaron. Causas comunes:\n")
    print("  401/403 → API key inválida o revocada")
    print("  402     → Saldo insuficiente (añadir créditos)")
    print("  404     → Modelo no existe en ese proveedor")
    print("  Timeout → Sin conexión a internet o firewall")
    print("  ConnErr → El servidor del proveedor no responde\n")

    # Clasificar errores
    error_types = {}
    for prov_name, rlist in probe_results.items():
        for mid, status, lat, err in rlist:
            if err:
                code = ""
                if "401" in err: code = "401_AUTH"
                elif "403" in err: code = "403_FORBIDDEN"
                elif "402" in err or "balance" in err.lower() or "payment" in err.lower(): code = "402_SALDO"
                elif "429" in err or "rate" in err.lower(): code = "429_RATE"
                elif "404" in err: code = "404_NOTFOUND"
                elif "timeout" in err.lower() or "timed out" in err.lower(): code = "TIMEOUT"
                elif "connect" in err.lower() or "connection" in err.lower(): code = "CONN_ERROR"
                else: code = "OTHER"
                error_types.setdefault(code, []).append(f"{prov_name}/{mid[:30]}")

    if error_types:
        print("  Clasificación de errores:")
        for code, items in sorted(error_types.items()):
            print(f"    {code:15s} ({len(items)} modelos)")
            for item in items[:3]:
                print(f"      - {item}")
            if len(items) > 3:
                print(f"      ... y {len(items)-3} más")


# ===================================================================
#  RESUMEN FINAL
# ===================================================================
section("RESUMEN FINAL")

total_ok = sum(1 for ok, _, _ in results if ok)
total_fail = sum(1 for ok, _, _ in results if not ok)
print(f"\n  {PASS} Pasados: {total_ok}")
print(f"  {FAIL} Fallidos: {total_fail}")
print(f"  Total checks: {len(results)}")

if available_total == 0 and total_ok > 5:
    print(f"\n  {WARN} La infraestructura funciona (settings, providers, pool) PERO")
    print(f"  ningún modelo responde a llamadas reales. Causas probables:")
    print(f"    - Saldo agotado en las cuentas de los proveedores")
    print(f"    - Sin conexión a internet / firewall bloqueando")
    print(f"    - API keys expiradas")
elif available_total > 0:
    print(f"\n  {PASS} {available_total} modelo(s) responden correctamente.")
    print(f"  El sistema debería funcionar con esos modelos en el chat.")

print()