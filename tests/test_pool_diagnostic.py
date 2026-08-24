# model_broker/tests/test_pool_diagnostic.py
# Diagnóstico de persistencia y nomenclatura de caché del pool.
# Ejecutar desde cualquier directorio:
#   python model_broker/tests/test_pool_diagnostic.py
#   python -m model_broker.tests.test_pool_diagnostic

import json
import sys
import os
from pathlib import Path
from datetime import datetime
from collections import Counter


# ---------------------------------------------------------------------------
# Bootstrap: asegurar que model_broker es importable desde cualquier lugar
# ---------------------------------------------------------------------------
_this_file = Path(__file__).resolve()
# tests/ → model_broker/ → project_root/
_project_root = _this_file.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _data_dir():
    """Retorna model_broker/data/."""
    return _this_file.parent.parent / "data"


def _read_json(path, label):
    """Lee un JSON y retorna (dict, error_msg)."""
    if not path.exists():
        return None, f"{label}: NO EXISTE"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except Exception as e:
        return None, f"{label}: error leyendo: {e}"


def _classify_key(key):
    """Clasifica una clave: 'prefixed' (OPR:...), 'base' (anthropic/...), 'other'."""
    if ":" in key and "/" in key:
        return "prefixed"
    elif "/" in key:
        return "base"
    return "other"


def _extract_prefix(key):
    """Extrae el prefijo del proveedor de una clave prefixed.
   Retorna (prefix, base_id) o (None, key) si no es prefixed."""
    if ":" in key and "/" in key:
        prefix, rest = key.split(":", 1)
        return prefix, rest
    return None, key


def _status_counts(items, key_or_attr="status"):
    """Cuenta por status. items puede ser lista de dicts o lista de objetos."""
    counts = Counter()
    for item in items:
        if isinstance(item, dict):
            s = item.get(key_or_attr, "SIN ESTADO")
        else:
            s = getattr(item, key_or_attr, "SIN ESTADO")
            if hasattr(s, "value"):
                s = s.value
        counts[s] += 1
    return counts


def _fmt_counts(counts):
    """Formatea un Counter de statuses para impresión."""
    lines = []
    for s, c in counts.most_common():
        lines.append(f"    {s}: {c}")
    return "\n".join(lines)


# ===========================================================================
# TEST 1 — Ficheros en disco + nomenclatura + normalización
# ===========================================================================
def diagnostic_cache_files():
    """TEST 1: Lee los ficheros de caché y analiza nomenclatura."""
    data_dir = _data_dir()
    pool_path = data_dir / "pool_cache.json"
    health_path = data_dir / "health_cache.json"

    print("\n" + "=" * 70)
    print("  1. FICHEROS DE CACHÉ EN DISCO")
    print("=" * 70)
    print(f"  Directorio data/: {data_dir}")
    print(f"  Existe: {data_dir.exists()}")
    print()

    # --- Pool cache ---
    pool_data, pool_err = _read_json(pool_path, "pool_cache.json")
    if pool_err:
        print(f"  pool_cache.json: {pool_err}")
        return None, None

    pool_entries = pool_data.get("entries", [])
    ts = pool_data.get("timestamp", 0)
    ts_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "?"
    print(f"  pool_cache.json: {len(pool_entries)} entries, guardado: {ts_str}")
    pool_status = _status_counts(pool_entries, "health_status")
    print(f"  Estados en pool_cache.json:")
    print(_fmt_counts(pool_status))
    print()

    # --- Health cache ---
    health_data, health_err = _read_json(health_path, "health_cache.json")
    if health_err:
        print(f"  health_cache.json: {health_err}")
        return pool_entries, None

    health_models = health_data.get("models", {})
    if not health_models:
        health_models = {k: v for k, v in health_data.items()
                        if isinstance(v, dict) and "status" in v}
    ts = health_data.get("timestamp", 0)
    ts_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "?"
    print(f"  health_cache.json: {len(health_models)} modelos, guardado: {ts_str}")
    health_status = _status_counts(health_models.values(), "status")
    print(f"  Estados en health_cache.json:")
    print(_fmt_counts(health_status))
    print()

    # ==================================================================
    # 1a. Diferencia entre pool y health en parámetros comunes
    # ==================================================================
    print("  ---" * 17)
    print("  1a. DIFERENCIAS POOL vs HEALTH_CACHE")
    print("  ---" * 17)
    print(f"  {'Parametro':<25} {'Pool':>10} {'Health':>10} {'Diff':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")

    pool_avail = pool_status.get("available", 0)
    health_avail = health_status.get("available", 0)
    pool_failed = pool_status.get("failed", 0)
    health_failed = health_status.get("failed", 0)

    rows = [
        ("Total entries", len(pool_entries), len(health_models)),
        ("Available", pool_avail, health_avail),
        ("Failed", pool_failed, health_failed),
        ("Payment required", pool_status.get("payment_required", 0),
         health_status.get("payment_required", 0)),
        ("Rate limited", pool_status.get("rate_limited", 0),
         health_status.get("rate_limited", 0)),
        ("Unknown", pool_status.get("unknown", 0),
         health_status.get("unknown", 0)),
    ]
    for label, pv, hv in rows:
        diff = hv - pv
        marker = " <<<" if abs(diff) > 10 else ""
        print(f"  {label:<25} {pv:>10} {hv:>10} {diff:>+10}{marker}")
    print()

    # ==================================================================
    # 1b. Nomenclatura de claves: ¿prefixed o base?
    # ==================================================================
    print("  ---" * 17)
    print("  1b. NOMENCLATURA DE CLAVES")
    print("  ---" * 17)

    # Pool entries
    pool_prefixed = 0
    pool_base = 0
    pool_other = 0
    pool_prefixes = Counter()
    pool_base_examples = []
    for e in pool_entries:
        mid = e.get("model_id", "")
        cls = _classify_key(mid)
        if cls == "prefixed":
            pool_prefixed += 1
            prefix, _ = _extract_prefix(mid)
            pool_prefixes[prefix] += 1
        elif cls == "base":
            pool_base += 1
            if len(pool_base_examples) < 5:
                pool_base_examples.append(f"    {e.get('provider')}: {mid}")
        else:
            pool_other += 1

    print(f"  Pool ({len(pool_entries)} entries):")
    print(f"    Prefixed (correcto, ej OPR:...): {pool_prefixed}")
    if pool_prefixes:
        print(f"    Prefijos encontrados:")
        for p, c in pool_prefixes.most_common(10):
            print(f"      {p}: {c} entries")
    print(f"    Base (incorrecto, ej anthropic/...): {pool_base}")
    if pool_base_examples:
        print(f"    Ejemplos de BASE en pool (deberian ser prefixed):")
        for ex in pool_base_examples:
            print(ex)
    print(f"    Otro formato: {pool_other}")
    print()

    # Health cache keys
    health_prefixed = 0
    health_base = 0
    health_other = 0
    health_prefixes = Counter()
    health_base_examples = []
    for mid in health_models:
        cls = _classify_key(mid)
        if cls == "prefixed":
            health_prefixed += 1
            prefix, _ = _extract_prefix(mid)
            health_prefixes[prefix] += 1
        elif cls == "base":
            health_base += 1
            if len(health_base_examples) < 5:
                info = health_models[mid]
                status = info.get("status", "?") if isinstance(info, dict) else "?"
                health_base_examples.append(f"    {mid} [{status}]")
        else:
            health_other += 1

    print(f"  Health cache ({len(health_models)} modelos):")
    print(f"    Prefixed (correcto, ej OPR:...): {health_prefixed}")
    if health_prefixes:
        print(f"    Prefijos encontrados:")
        for p, c in health_prefixes.most_common(10):
            print(f"      {p}: {c} entries")
    print(f"    Base (incorrecto, ej anthropic/...): {health_base}")
    if health_base_examples:
        print(f"    Ejemplos de BASE en health_cache (deberian ser prefixed):")
        for ex in health_base_examples:
            print(ex)
    print(f"    Otro formato: {health_other}")
    print()

    if pool_base > 0:
        print(f"  ⚠ PROBLEMA: {pool_base} entries del pool NO tienen prefijo de proveedor")
    if health_base > 0:
        print(f"  ⚠ PROBLEMA: {health_base} entries del health_cache NO tienen prefijo de proveedor")
    if pool_base == 0 and health_base > 0:
        print(f"  ⚠ El pool esta correcto pero el health_cache tiene {health_base} claves sin prefijo")
        print(f"    Esto causa desajuste cuando el sync busca por clave base en health_cache")
    print()

    # ==================================================================
    # 1c. Normalización: ¿mismo modelo con nombres distintos?
    # ==================================================================
    print("  ---" * 17)
    print("  1c. NORMALIZACIÓN — Mismo modelo con nombres distintos")
    print("  ---" * 17)

    # En pool: agrupar por base_id (quitar prefijo)
    base_to_pool_keys = {}
    for e in pool_entries:
        mid = e.get("model_id", "")
        prefix, base = _extract_prefix(mid)
        key = (e.get("provider", ""), base)
        if key not in base_to_pool_keys:
            base_to_pool_keys[key] = []
        base_to_pool_keys[key].append(mid)

    dup_pool = {k: v for k, v in base_to_pool_keys.items() if len(v) > 1}
    if dup_pool:
        print(f"  Pool: {len(dup_pool)} modelo(s) con más de un nombre para el mismo proveedor:")
        for (prov, base), names in list(dup_pool.items())[:5]:
            print(f"    {prov} + {base}:")
            for n in names:
                print(f"      - {n}")
    else:
        print(f"  Pool: todos los modelos tienen un único nombre por proveedor ✓")
    print()

    # En health_cache: agrupar por base_id
    base_to_health_keys = {}
    for mid in health_models:
        prefix, base = _extract_prefix(mid)
        if base not in base_to_health_keys:
            base_to_health_keys[base] = []
        base_to_health_keys[base].append(mid)

    dup_health = {k: v for k, v in base_to_health_keys.items() if len(v) > 1}
    if dup_health:
        print(f"  Health cache: {len(dup_health)} modelo(s) con más de una clave:")
        for base, keys in list(dup_health.items())[:10]:
            statuses = []
            for k in keys:
                info = health_models[k]
                s = info.get("status", "?") if isinstance(info, dict) else "?"
                cls = _classify_key(k)
                statuses.append(f"{k} [{s}] ({cls})")
            print(f"    {base}:")
            for s in statuses:
                print(f"      - {s}")
        print(f"  ... y {len(dup_health) - 10} más" if len(dup_health) > 10 else "")
    else:
        print(f"  Health cache: cada modelo tiene una única clave ✓")
    print()

    # ==================================================================
    # 1d. Cruzar pool con health_cache: ¿coinciden las claves?
    # ==================================================================
    print("  ---" * 17)
    print("  1d. CRUCE POOL ↔ HEALTH_CACHE — ¿Las claves coinciden?")
    print("  ---" * 17)

    pool_keys = set(e.get("model_id", "") for e in pool_entries)
    health_keys = set(health_models.keys())

    # Claves que están en ambos
    common = pool_keys & health_keys
    # Claves solo en pool
    only_pool = pool_keys - health_keys
    # Claves solo en health
    only_health = health_keys - pool_keys

    print(f"  Claves en pool: {len(pool_keys)}")
    print(f"  Claves en health_cache: {len(health_keys)}")
    print(f"  En ambos: {len(common)}")
    print(f"  Solo en pool: {len(only_pool)}")
    print(f"  Solo en health_cache: {len(only_health)}")
    print()

    # De las que coinciden, ¿cuántas tienen el mismo status?
    status_match = 0
    status_mismatch = 0
    mismatch_examples = []
    for key in common:
        pool_entry = next((e for e in pool_entries if e.get("model_id") == key), None)
        health_info = health_models[key]
        p_status = pool_entry.get("health_status", "?") if pool_entry else "?"
        h_status = health_info.get("status", "?") if isinstance(health_info, dict) else "?"
        if p_status == h_status:
            status_match += 1
        else:
            status_mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append(
                    f"    {key}: pool={p_status}, health={h_status}")

    print(f"  De las {len(common)} claves comunes:")
    print(f"    Mismo status: {status_match}")
    print(f"    Status distinto: {status_mismatch}")
    if mismatch_examples:
        print(f"    Ejemplos de desajuste:")
        for ex in mismatch_examples:
            print(ex)
    print()

    # De las solo en pool, ¿están en health con otra clave (base vs prefixed)?
    if only_pool:
        print(f"  De las {len(only_pool)} claves solo en pool:")
        found_by_base = 0
        not_found = 0
        base_examples = []
        for pk in list(only_pool)[:10]:
            _, base = _extract_prefix(pk)
            if base in health_keys:
                found_by_base += 1
                h_info = health_models[base]
                h_status = h_info.get("status", "?") if isinstance(h_info, dict) else "?"
                pool_entry = next((e for e in pool_entries if e.get("model_id") == pk), None)
                p_status = pool_entry.get("health_status", "?") if pool_entry else "?"
                base_examples.append(
                    f"    Pool: {pk} [{p_status}] ↔ Health: {base} [{h_status}]")
            else:
                not_found += 1
        print(f"    Encontradas en health con clave base: {found_by_base}")
        print(f"    No encontradas en health: {not_found}")
        if base_examples:
            print(f"    Ejemplos (pool usa prefixed, health usa base):")
            for ex in base_examples[:5]:
                print(ex)
        print()

    print()
    return pool_entries, health_models


# ===========================================================================
# TEST 2 — Round-trip _entry_to_dict → _dict_to_entry
# ===========================================================================
def diagnostic_roundtrip():
    """TEST 2: Verifica que _entry_to_dict → _dict_to_entry funciona."""
    print("=" * 70)
    print("  2. ROUND-TRIP _entry_to_dict → _dict_to_entry")
    print("=" * 70)

    try:
        from model_broker.pool import PoolEntry, _entry_to_dict, _dict_to_entry
    except ImportError as e:
        print(f"  FALLO: {e}")
        return False

    entry = PoolEntry(
        provider="test_provider",
        model_id="OPR:anthropic/claude-3-opus",
        context_length=4096,
        is_free=True,
        arena_score=75.5,
        provider_confidence=80.0,
        apa_score=77.0,
        health_status="available",
        verified_at=1234567890.0,
        latency_ms=150,
        capabilities=["chat"],
        pricing={"input": 0.01},
        arena_scores={"coding": 80.0},
    )

    d = _entry_to_dict(entry)
    print(f"  _entry_to_dict OK, claves: {sorted(d.keys())}")

    if "prefixed_id" in d:
        print(f"  ⚠ ERROR: _entry_to_dict incluye 'prefixed_id'")
        return False
    print(f"  ✓ No contiene 'prefixed_id'")

    hs = d.get("health_status")
    if not isinstance(hs, str):
        print(f"  ⚠ ERROR: health_status no es string: {repr(hs)}")
        return False
    print(f"  ✓ health_status es string: '{hs}'")

    # Verificar model_id se conserva con prefijo
    if d.get("model_id") != entry.model_id:
        print(f"  ⚠ ERROR: model_id cambiado: {entry.model_id} → {d.get('model_id')}")
        return False
    print(f"  ✓ model_id conservado: '{d.get('model_id')}'")

    # Round-trip
    entry2 = _dict_to_entry(d)
    if entry2 is None:
        print(f"  ⚠ ERROR: _dict_to_entry retornó None")
        return False
    print(f"  _dict_to_entry OK")

    checks = [
        ("provider", entry.provider, entry2.provider),
        ("model_id", entry.model_id, entry2.model_id),
        ("health_status", entry.health_status,
         entry2.health_status.value if hasattr(entry2.health_status, 'value') else entry2.health_status),
        ("arena_score", entry.arena_score, entry2.arena_score),
        ("is_free", entry.is_free, entry2.is_free),
    ]
    all_ok = True
    for name, v1, v2 in checks:
        ok = v1 == v2
        status = "✓" if ok else "⚠"
        print(f"  {status} {name}: {repr(v1)} == {repr(v2)}")
        if not ok:
            all_ok = False

    print()
    return all_ok


# ===========================================================================
# TEST 3 — Carga desde disco
# ===========================================================================
def diagnostic_load_from_disk():
    """TEST 3: Verifica que load_pool_from_disk carga entries reales."""
    print("=" * 70)
    print("  3. CARGA DESDE DISCO (load_pool_from_disk)")
    print("=" * 70)

    try:
        from model_broker.pool import Pool, load_pool_from_disk, _pool_cache_path
    except ImportError as e:
        print(f"  FALLO: {e}")
        return False

    cache_path = _pool_cache_path()
    print(f"  Ruta del cache: {cache_path}")
    print(f"  Existe: {cache_path.exists()}")
    print()

    test_pool = Pool()
    count = load_pool_from_disk(test_pool)
    print(f"  Entries cargadas: {count}")
    print(f"  Pool size después de cargar: {test_pool.size()}")

    if count == 0:
        print(f"  ⚠ NO se cargó ninguna entry")
        print()
        return False

    all_entries = test_pool.get_all_entries()
    status_counts = _status_counts(all_entries, "health_status")
    print(f"  Estados en pool cargado:")
    print(_fmt_counts(status_counts))

    # Verificar tipos de health_status
    enum_count = 0
    str_count = 0
    for e in all_entries:
        if isinstance(e.health_status, str):
            str_count += 1
        else:
            enum_count += 1
    print(f"  Tipos de health_status: string={str_count}, enum={enum_count}")
    if enum_count > 0:
        print(f"  ⚠ {enum_count} entries tienen health_status como Enum")

    # Verificar nomenclatura de model_id
    base_count = 0
    for e in all_entries:
        cls = _classify_key(e.model_id)
        if cls == "base":
            base_count += 1
    if base_count > 0:
        print(f"  ⚠ {base_count} entries tienen model_id sin prefijo (base)")
    else:
        print(f"  ✓ Todos los model_id tienen prefijo de proveedor")

    print()
    return count > 0


# ===========================================================================
# TEST 4 — Guardar y recargar
# ===========================================================================
def diagnostic_save_and_reload():
    """TEST 4: Guarda pool a disco y recarga.
    Hace backup del cache real y lo restaura al terminar.
    """
    print("=" * 70)
    print("  4. GUARDAR Y RECARGAR (save → load cycle)")
    print("=" * 70)

    try:
        from model_broker.pool import (Pool, PoolEntry, save_pool_to_disk,
                                        load_pool_from_disk, _pool_cache_path)
    except ImportError as e:
        print(f"  FALLO: {e}")
        return False

    cache_path = _pool_cache_path()
    backup_path = cache_path.with_suffix(".json.bak_diagnostic")

    backup_done = False
    if cache_path.exists():
        import shutil
        shutil.copy2(cache_path, backup_path)
        backup_done = True
        print(f"  Backup del cache real: {backup_path}")

    try:
        test_pool = Pool()
        providers_models = [
            ("openrouter", "OPR:anthropic/claude-3-opus", "available"),
            ("openrouter", "OPR:meta-llama/llama-3-70b", "failed"),
            ("groq", "GRQ:llama-3.1-70b", "available"),
            ("groq", "GRQ:mixtral-8x7b", "unknown"),
            ("deepseek", "DSK:deepseek-chat", "rate_limited"),
        ]
        for prov, model, status in providers_models:
            e = PoolEntry(
                provider=prov,
                model_id=model,
                health_status=status,
                context_length=8192,
                is_free=False,
            )
            test_pool.add_entry(e)

        saved = save_pool_to_disk(test_pool)
        print(f"  Guardadas {saved} entries")

        test_pool2 = Pool()
        loaded = load_pool_from_disk(test_pool2)
        print(f"  Cargadas {loaded} entries")

        all_ok = True
        available_count = 0
        for e in test_pool2.get_all_entries():
            hs = e.health_status
            if hasattr(hs, 'value'):
                hs = hs.value
            if hs == "available":
                available_count += 1
        print(f"  Available después de recargar: {available_count}")

        expected_available = sum(1 for _, _, s in providers_models if s == "available")
        if available_count == expected_available:
            print(f"  ✓ Coincide con lo esperado ({expected_available})")
        else:
            print(f"  ⚠ NO coincide: esperado {expected_available}, obtenido {available_count}")
            all_ok = False

        # Verificar que model_id con prefijo se conserva
        for e in test_pool2.get_all_entries():
            cls = _classify_key(e.model_id)
            if cls != "prefixed":
                print(f"  ⚠ model_id sin prefijo después de recargar: {e.model_id}")
                all_ok = False

        print()
        return all_ok

    finally:
        if backup_done and backup_path.exists():
            import shutil
            shutil.copy2(backup_path, cache_path)
            backup_path.unlink()
            print(f"  Cache real restaurado desde backup.")
        elif not backup_done and cache_path.exists():
            cache_path.unlink()
            print(f"  Cache de test eliminado.")


# ===========================================================================
# TEST 5 — Flujo de initialize (simulado)
# ===========================================================================
def diagnostic_broker_flow():
    """TEST 5: Simula el flujo de initialize paso a paso."""
    print("=" * 70)
    print("  5. FLUJO DE INITIALIZE (simulado, sin arrancar servidor)")
    print("=" * 70)

    try:
        from model_broker.pool import (Pool, PoolEntry, pool, save_pool_to_disk,
                                        load_pool_from_disk, _pool_cache_path)
    except ImportError as e:
        print(f"  FALLO: {e}")
        return False

    cache_path = _pool_cache_path()
    print(f"  Cache existe antes: {cache_path.exists()}")
    if cache_path.exists():
        with open(cache_path) as f:
            data = json.load(f)
        before_count = len(data.get("entries", []))
        before_avail = sum(1 for e in data.get("entries", [])
                          if e.get("health_status") == "available")
        print(f"  Entries en disco antes: {before_count} ({before_avail} available)")
    else:
        before_count = 0
        before_avail = 0

    # Limpiar singleton
    pool.clear()
    print(f"  Pool limpiado, size: {pool.size()}")

    # Paso 3.5: Cargar desde disco
    cached = load_pool_from_disk(pool)
    print(f"  Paso 3.5 (load_from_disk): {cached} entries, pool size: {pool.size()}")

    avail_after_load = sum(
        1 for e in pool.get_all_entries()
        if (e.health_status.value if hasattr(e.health_status, 'value') else e.health_status) == "available"
    )
    print(f"    Available en memoria tras carga: {avail_after_load}")

    # Paso 4: ¿se ejecutaría populate_pool?
    would_skip = pool.size() > 0
    print(f"  Paso 4 (populate_pool): {'NO se ejecuta' if would_skip else 'SÍ se ejecuta'} (size={pool.size()})")

    # Paso 4.5: Guardar
    saved = save_pool_to_disk(pool)
    print(f"  Paso 4.5 (save_to_disk): {saved} entries guardadas")

    # Verificar disco
    if cache_path.exists():
        with open(cache_path) as f:
            data = json.load(f)
        after_count = len(data.get("entries", []))
        after_avail = sum(1 for e in data.get("entries", [])
                         if e.get("health_status") == "available")
        print(f"  Entries en disco después de Paso 4.5: {after_count} ({after_avail} available)")
    else:
        after_avail = 0

    # Paso 5: sync_health_to_pool (simulado — lee health_cache y actualiza pool)
    print(f"  Paso 5 (sync_health_to_pool):")
    try:
        from model_broker import model_health
        from model_broker.providers import provider_manager

        synced = 0
        sync_inflated = 0
        for entry in pool.get_all_entries():
            _, base_id = provider_manager.parse_prefixed_id(entry.model_id)
            if base_id is None or base_id == entry.model_id:
                base_id = entry.model_id
            mh_status = model_health.get_status(base_id)
            if mh_status != entry.health_status:
                old_hs = entry.health_status.value if hasattr(entry.health_status, 'value') else entry.health_status
                if mh_status == "available" and old_hs != "available":
                    sync_inflated += 1
                synced += 1
                # No aplicamos el cambio real, solo contamos

        avail_after_sync = sum(
            1 for e in pool.get_all_entries()
            if (e.health_status.value if hasattr(e.health_status, 'value') else e.health_status) == "available"
        )
        print(f"    Entries que cambiarían: {synced}")
        print(f"    De las cuales pasarían a 'available' (inflación): {sync_inflated}")
        print(f"    Available en pool (sin aplicar sync): {avail_after_sync}")
        print(f"    Available si se aplicara sync: {avail_after_sync + sync_inflated}")

        if sync_inflated > 0:
            print(f"  ⚠ PROBLEMA: sync_health_to_pool inflaría 'available' de {avail_after_sync} a {avail_after_sync + sync_inflated}")
            print(f"    Esto sobrescribe los resultados del probe anterior con datos del health_cache")

    except Exception as e:
        print(f"    Error simulando sync: {e}")
        sync_inflated = -1

    # Restaurar el pool a su estado original (antes de este test)
    pool.clear()
    if cache_path.exists():
        import shutil
        # No restauramos — ya se restauró en Test 4 si se ejecutó
        # Aquí recargamos lo que había antes del test
        load_pool_from_disk(pool)

    print()
    if sync_inflated > 0:
        return False
    return True


# ===========================================================================
# MAIN
# ===========================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  DIAGNÓSTICO DE PERSISTENCIA Y NOMENCLATURA DEL POOL")
    print("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 70)

    results = {}

    # TEST 1: Ficheros en disco + nomenclatura
    pool_entries, health_models = diagnostic_cache_files()
    results["1. Cache + nomenclatura"] = pool_entries is not None

    # TEST 2: Round-trip
    results["2. Round-trip"] = diagnostic_roundtrip()

    # TEST 3: Carga desde disco
    results["3. Carga desde disco"] = diagnostic_load_from_disk()

    # TEST 4: Guardar y recargar
    results["4. Guardar y recargar"] = diagnostic_save_and_reload()

    # TEST 5: Flujo initialize
    results["5. Flujo initialize"] = diagnostic_broker_flow()

    # Resumen
    print("=" * 70)
    print("  RESUMEN")
    print("=" * 70)
    for name, ok in results.items():
        status = "✅" if ok else "❌"
        print(f"  {status} {name}")
    print()
