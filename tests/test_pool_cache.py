# model_broker/test_pool_cache.py
# Test de persistencia de caché del pool.
# Simula el ciclo completo: arranque → refresco/probe → cierre → rearranque.
# Traza paso a paso qué ocurre con los datos en memoria y en disco.
#
# Uso:
#   cd /ruta/al/proyecto
#   python model_broker/test_pool_cache.py

import sys
import os
import json
import tempfile
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
import threading
import time


def _sep(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def _step(msg):
    print(f"\n  ▸ {msg}")


def _result(label, value):
    print(f"    {label}: {value}")


# ============================================================================
# Minimal replica of PoolEntry, Pool, and the 3 persistence functions
# (copied from pool.py to make this test self-contained)
# ============================================================================

@dataclass
class PoolEntry:
    provider: str
    model_id: str
    context_length: int = 8192
    is_free: bool = False
    arena_score: Optional[float] = None
    provider_confidence: float = 50.0
    apa_score: Optional[float] = None
    health_status: str = "unknown"
    verified_at: Optional[float] = None
    capabilities: List[str] = field(default_factory=list)
    pricing: Dict = field(default_factory=dict)
    arena_scores: Dict = field(default_factory=dict)
    latency_ms: int = 0

    @property
    def composite_key(self):
        return (self.provider, self.model_id)


class Pool:
    def __init__(self):
        self._entries: Dict[Tuple[str, str], PoolEntry] = {}
        self._lock = threading.Lock()

    def add_entry(self, entry):
        if not entry.provider or not entry.model_id:
            return
        with self._lock:
            self._entries[entry.composite_key] = entry

    def get_all_entries(self):
        with self._lock:
            return list(self._entries.values())

    def clear(self):
        with self._lock:
            self._entries.clear()

    def size(self):
        with self._lock:
            return len(self._entries)


def _entry_to_dict(entry: PoolEntry) -> dict:
    return {
        "provider": entry.provider,
        "model_id": entry.model_id,
        "context_length": entry.context_length,
        "is_free": entry.is_free,
        "arena_score": entry.arena_score,
        "provider_confidence": entry.provider_confidence,
        "health_status": entry.health_status,
    }


def _dict_to_entry(d: dict) -> Optional[PoolEntry]:
    try:
        return PoolEntry(
            provider=d["provider"],
            model_id=d["model_id"],
            context_length=d.get("context_length", 8192),
            is_free=d.get("is_free", False),
            arena_score=d.get("arena_score"),
            provider_confidence=d.get("provider_confidence", 50.0),
            health_status=d.get("health_status", "unknown"),
        )
    except Exception:
        return None


class CacheSimulator:
    """Simula las 3 funciones de persistencia de pool.py con un path controlado."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path

    def save_pool_to_disk(self, pool_obj: Pool) -> int:
        """Reemplazo total (pool.py línea 1067)."""
        entries = pool_obj.get_all_entries()
        data = {"version": 1, "timestamp": time.time(),
                "entries": [_entry_to_dict(e) for e in entries]}
        tmp = self.cache_path.with_suffix(".tmp")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        tmp.replace(self.cache_path)
        return len(entries)

    def load_pool_from_disk(self, pool_obj: Pool) -> int:
        """Carga total (pool.py línea 1089)."""
        if not self.cache_path.exists():
            return 0
        with open(self.cache_path, "r") as f:
            data = json.load(f)
        count = 0
        for ed in data.get("entries", []):
            entry = _dict_to_entry(ed)
            if entry:
                pool_obj.add_entry(entry)
                count += 1
        return count

    def merge_pool_to_disk(self, pool_obj: Pool) -> int:
        """Merge aditivo (pool.py línea 1115).
        - Actualiza entries existentes en disco con datos de memoria.
        - Añade entries nuevas de memoria.
        - CONSERVA entries de disco que no están en memoria.
        """
        disk_data = {"version": 1, "timestamp": time.time(), "entries": []}
        if self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                disk_data = json.load(f)
        disk_entries = {f"{e['provider']}|{e['model_id']}": e
                        for e in disk_data.get("entries", [])}
        for mem_entry in pool_obj.get_all_entries():
            key = f"{mem_entry.provider}|{mem_entry.model_id}"
            disk_entries[key] = _entry_to_dict(mem_entry)
        disk_data["entries"] = list(disk_entries.values())
        disk_data["timestamp"] = time.time()
        tmp = self.cache_path.with_suffix(".tmp")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(disk_data, f, ensure_ascii=False, indent=1)
        tmp.replace(self.cache_path)
        return len(disk_entries)

    def disk_count(self) -> int:
        if not self.cache_path.exists():
            return 0
        with open(self.cache_path, "r") as f:
            data = json.load(f)
        return len(data.get("entries", []))

    def disk_available_count(self) -> int:
        if not self.cache_path.exists():
            return 0
        with open(self.cache_path, "r") as f:
            data = json.load(f)
        return sum(1 for e in data.get("entries", []) if e.get("health_status") == "available")


def make_entries(n, prefix="v1", providers=None):
    """Crea n entries fake. Si providers es una lista, distribuye entre ellos."""
    if providers is None:
        providers = [f"prov_{prefix}"]
    entries = []
    for i in range(n):
        prov = providers[i % len(providers)]
        e = PoolEntry(provider=prov, model_id=f"{prov}/model_{i}")
        entries.append(e)
    return entries


def simulate_initialize(cache: CacheSimulator, pool: Pool, force=False):
    """Simula ModelBroker.initialize() paso a paso."""
    print(f"  [initialize force={force}]")

    # Paso 3.5: Cargar pool desde disco
    loaded = cache.load_pool_from_disk(pool)
    _result("Paso 3.5 load_pool_from_disk", f"{loaded} entries → pool.size()={pool.size()}")

    # Paso 4: Poblar pool (simplificado)
    if force or pool.size() == 0:
        _result("Paso 4 populate_pool", "pobla (force=True o pool vacío)")
    else:
        _result("Paso 4 populate_pool", f"SALTA (pool.size()={pool.size()} > 0)")

    # Paso 4.5: Guardar a disco
    saved = cache.save_pool_to_disk(pool)
    _result("Paso 4.5 save_pool_to_disk", f"{saved} entries → disco={cache.disk_count()}")


# ============================================================================
# TEST 1: Ciclo SIN fix — el problema original
# ============================================================================
def test_1_no_fix(tmpdir):
    _sep("TEST 1: Ciclo SIN fix (comportamiento original del agente anterior)")
    cache = CacheSimulator(Path(tmpdir) / "pool_cache.json")

    # --- SESIÓN 1: Arranque fresco (sin caché) ---
    _step("SESIÓN 1: Arranque fresco")
    pool = Pool()
    simulate_initialize(cache, pool, force=False)
    # Como no hay caché, pool.size()==0, así que populate_pool puebla:
    # Simulamos que providers devuelven 344 modelos
    for e in make_entries(344, "v1", ["prov_A", "prov_B", "prov_C"]):
        pool.add_entry(e)
    # Paso 4.5 guarda
    saved = cache.save_pool_to_disk(pool)
    _result("Tras poblar: save_pool_to_disk", f"{saved} entries en disco")
    _result("Resumen sesión 1", f"memoria={pool.size()}, disco={cache.disk_count()}")

    # --- SESIÓN 1: Usuario desinstala 2 providers → solo prov_A queda (93 modelos) ---
    _step("SESIÓN 1: Usuario desinstala providers B y C")
    pool.clear()
    for e in make_entries(93, "v1", ["prov_A"]):
        pool.add_entry(e)
    # El endpoint uninstall llama populate_pool(force=True)
    # SIN FIX: NO se llama save_pool_to_disk aquí
    _result("populate_pool(force=True)", f"pool.size()={pool.size()}")
    _result("SIN FIX: save_pool_to_disk NO se llama", f"disco sigue con {cache.disk_count()} entries VIEJAS")

    # --- SESIÓN 1: Cierra navegador (beforeunload) ---
    _step("SESIÓN 1: Cierra navegador → beforeunload → merge_pool_to_disk")
    merged = cache.merge_pool_to_disk(pool)
    _result("merge_pool_to_disk", f"{merged} entries en disco")
    _result("Disco tras merge", f"{cache.disk_count()} entries")
    _result("PROBLEMA", "El merge es ADITIVO: conservó las 344 viejas + 93 nuevas")

    # --- SESIÓN 2: Rearranque ---
    _step("SESIÓN 2: Rearranque servidor")
    pool2 = Pool()
    simulate_initialize(cache, pool2, force=False)
    _result("Pool en memoria tras arranque", f"{pool2.size()} entries")
    if pool2.size() == 344:
        print("    ❌ FALLO: Se cargaron 344 (las viejas), no 93 (las actualizadas)")
    elif pool2.size() == 93:
        print("    ✅ OK")
    else:
        print(f"    ⚠️ INESPERADO")
    return pool2.size() == 93


# ============================================================================
# TEST 2: Ciclo CON fix — save_pool_to_disk en populate_pool(force=True)
# ============================================================================
def test_2_with_fix(tmpdir):
    _sep("TEST 2: Ciclo CON fix (save_pool_to_disk tras populate_pool force=True)")
    cache = CacheSimulator(Path(tmpdir) / "pool_cache.json")

    # --- SESIÓN 1: Arranque fresco ---
    _step("SESIÓN 1: Arranque fresco")
    pool = Pool()
    simulate_initialize(cache, pool, force=False)
    for e in make_entries(344, "v1", ["prov_A", "prov_B", "prov_C"]):
        pool.add_entry(e)
    saved = cache.save_pool_to_disk(pool)
    _result("Tras poblar", f"memoria={pool.size()}, disco={cache.disk_count()}")

    # --- SESIÓN 1: Desinstala providers → 93 modelos ---
    _step("SESIÓN 1: Desinstala providers B y C → 93 modelos")
    pool.clear()
    for e in make_entries(93, "v1", ["prov_A"]):
        pool.add_entry(e)
    # CON FIX: save_pool_to_disk después de populate_pool(force=True)
    saved = cache.save_pool_to_disk(pool)
    _result("CON FIX: save_pool_to_disk", f"{saved} entries → disco={cache.disk_count()}")

    # --- SESIÓN 1: Cierra navegador ---
    _step("SESIÓN 1: Cierra navegador → merge")
    merged = cache.merge_pool_to_disk(pool)
    _result("merge_pool_to_disk", f"{merged} entries → disco={cache.disk_count()}")

    # --- SESIÓN 2: Rearranque ---
    _step("SESIÓN 2: Rearranque")
    pool2 = Pool()
    simulate_initialize(cache, pool2, force=False)
    _result("Pool en memoria", f"{pool2.size()} entries")
    if pool2.size() == 93:
        print("    ✅ OK")
    else:
        print(f"    ❌ FALLO: se esperaban 93, se obtuvieron {pool2.size()}")
    return pool2.size() == 93


# ============================================================================
# TEST 3: El botón "Refrescar Pool" = probe (NO cambia composición)
# ============================================================================
def test_3_probe_does_not_change_composition(tmpdir):
    _sep("TEST 3: probe (botón 'Refrescar Pool') NO cambia composición del pool")
    cache = CacheSimulator(Path(tmpdir) / "pool_cache.json")

    # Arranque con 344 modelos
    pool = Pool()
    for e in make_entries(344, "v1", ["prov_A", "prov_B", "prov_C"]):
        e.health_status = "unknown"
        pool.add_entry(e)
    cache.save_pool_to_disk(pool)
    _result("Inicio", f"pool={pool.size()}, disco={cache.disk_count()}")

    # Probe: resetea health a 'unknown', marca 93 como 'available'
    _step("Usuario pulsa 'Refrescar Pool' → /api/pool/probe")
    for entry in pool.get_all_entries():
        entry.health_status = "unknown"
    # Simular que 93 de 344 pasan el probe
    for i, entry in enumerate(pool.get_all_entries()):
        if i < 93:
            entry.health_status = "available"
        else:
            entry.health_status = "failed"
    available = sum(1 for e in pool.get_all_entries() if e.health_status == "available")
    _result("Tras probe", f"pool={pool.size()} (344), disponibles={available} (93)")
    _result("IMPORTANTE", "La composición del pool NO cambió: sigue habiendo 344 entries")
    _result("Solo cambió health_status", "93 → available, 251 → failed")
    _result("Disco ANTES de beforeunload", f"{cache.disk_count()} entries (sin cambios)")

    # beforeunload: merge
    _step("Cierra navegador → merge_pool_to_disk")
    cache.merge_pool_to_disk(pool)
    _result("Disco tras merge", f"{cache.disk_count()} entries, disponibles={cache.disk_available_count()}")

    # Rearranque
    _step("Rearranque")
    pool2 = Pool()
    cache.load_pool_from_disk(pool2)
    available2 = sum(1 for e in pool2.get_all_entries() if e.health_status == "available")
    _result("Cargado del disco", f"pool={pool2.size()}, disponibles={available2}")

    if pool2.size() == 344 and available2 == 93:
        print("    ✅ OK: El merge preservó los 344 entries con los health_status correctos")
        return True
    elif pool2.size() == 344 and available2 != 93:
        print(f"    ❌ FALLO: 344 entries OK, pero disponibles={available2} (se esperaban 93)")
        return False
    else:
        print(f"    ❌ FALLO: pool={pool2.size()} (se esperaban 344)")
        return False


# ============================================================================
# TEST 4: ¿Qué pasa si sendBeacon falla? (probe sin beforeunload)
# ============================================================================
def test_4_sendBeacon_fails(tmpdir):
    _sep("TEST 4: Probe completado pero sendBeacon falla (no hay beforeunload)")
    cache = CacheSimulator(Path(tmpdir) / "pool_cache.json")

    # Arranque con 344 modelos, todos unknown
    pool = Pool()
    for e in make_entries(344, "v1", ["prov_A", "prov_B", "prov_C"]):
        pool.add_entry(e)
    cache.save_pool_to_disk(pool)
    _result("Inicio", f"pool={pool.size()}, disco={cache.disk_count()}")

    # Probe: 93 disponibles
    for entry in pool.get_all_entries():
        entry.health_status = "unknown"
    for i, entry in enumerate(pool.get_all_entries()):
        if i < 93:
            entry.health_status = "available"
        else:
            entry.health_status = "failed"
    _result("Tras probe", f"disponibles={sum(1 for e in pool.get_all_entries() if e.health_status == 'available')}")

    # SIN beforeunload (sendBeacon falló o servidor se cerró antes)
    _step("sendBeacon FALLÓ — no hay merge ni save al disco")
    _result("Disco SIN actualizar", f"{cache.disk_count()} entries, disponibles={cache.disk_available_count()}")

    # Rearranque
    _step("Rearranque servidor")
    pool2 = Pool()
    simulate_initialize(cache, pool2, force=False)
    available2 = sum(1 for e in pool2.get_all_entries() if e.health_status == "available")
    _result("Cargado del disco", f"pool={pool2.size()}, disponibles={available2}")
    _result("PROBLEMA", "Los health_status del probe se perdieron porque nunca se guardaron al disco")
    print(f"    ❌ El pool_cache.json tiene los health_status de ANTES del probe")
    print(f"    ⚠️  NOTA: sync_health_to_pool (Paso 5) podría restaurarlos desde health_cache")
    return False


# ============================================================================
# TEST 5: save_pool_to_disk tras probe (¿resolvería el fallo de sendBeacon?)
# ============================================================================
def test_5_save_after_probe(tmpdir):
    _sep("TEST 5: save_pool_to_disk tras probe (solución para sendBeacon fallido)")
    cache = CacheSimulator(Path(tmpdir) / "pool_cache.json")

    # Arranque
    pool = Pool()
    for e in make_entries(344, "v1", ["prov_A", "prov_B", "prov_C"]):
        pool.add_entry(e)
    cache.save_pool_to_disk(pool)

    # Probe: 93 disponibles
    for entry in pool.get_all_entries():
        entry.health_status = "unknown"
    for i, entry in enumerate(pool.get_all_entries()):
        if i < 93:
            entry.health_status = "available"
        else:
            entry.health_status = "failed"
    _result("Tras probe", f"disponibles={sum(1 for e in pool.get_all_entries() if e.health_status == 'available')}")

    # CON FIX: save_pool_to_disk después del probe
    _step("FIX: save_pool_to_disk después del probe")
    cache.save_pool_to_disk(pool)
    _result("Disco actualizado", f"{cache.disk_count()} entries, disponibles={cache.disk_available_count()}")

    # Rearranque SIN beforeunload
    _step("Rearranque (sendBeacon falló, pero ya se guardó)")
    pool2 = Pool()
    cache.load_pool_from_disk(pool2)
    available2 = sum(1 for e in pool2.get_all_entries() if e.health_status == "available")
    _result("Cargado del disco", f"pool={pool2.size()}, disponibles={available2}")

    if pool2.size() == 344 and available2 == 93:
        print("    ✅ OK: El save_pool_to_disk tras probe preservó los health_status")
        return True
    else:
        print(f"    ❌ FALLO")
        return False


# ============================================================================
# RESUMEN Y DIAGNÓSTICO
# ============================================================================

if __name__ == "__main__":
    tmpdir = tempfile.mkdtemp(prefix="pool_cache_test_")
    print(f"Directorio temporal: {tmpdir}")

    results = {}

    try:
        results["TEST 1 (sin fix, composición)"] = test_1_no_fix(tmpdir + "/t1")
    except Exception as e:
        print(f"  ERROR: {e}")
        results["TEST 1"] = False

    try:
        results["TEST 2 (con fix, composición)"] = test_2_with_fix(tmpdir + "/t2")
    except Exception as e:
        print(f"  ERROR: {e}")
        results["TEST 2"] = False

    try:
        results["TEST 3 (probe, no cambia composición)"] = test_3_probe_does_not_change_composition(tmpdir + "/t3")
    except Exception as e:
        print(f"  ERROR: {e}")
        results["TEST 3"] = False

    try:
        results["TEST 4 (sendBeacon falla)"] = test_4_sendBeacon_fails(tmpdir + "/t4")
    except Exception as e:
        print(f"  ERROR: {e}")
        results["TEST 4"] = False

    try:
        results["TEST 5 (save tras probe)"] = test_5_save_after_probe(tmpdir + "/t5")
    except Exception as e:
        print(f"  ERROR: {e}")
        results["TEST 5"] = False

    # Resumen
    _sep("RESUMEN DE RESULTADOS")
    for name, ok in results.items():
        icon = "✅" if ok else "❌"
        print(f"  {icon} {name}")

    _sep("DIAGNÓSTICO")
    print("""
  HALLAZGOS:

  1. El botón 'Refrescar Pool' llama a /api/pool/probe, que NO cambia
     la composición del pool (solo health_status). Mi fix anterior en
     populate_pool(force=True) NO se activa con ese botón.

  2. El merge (beforeunload) SÍ preserva los health_status del probe
     correctamente... SI sendBeacon llega al servidor.

  3. Si sendBeacon falla (cierre brusco, crash), los health_status del
     probe se pierden porque NUNCA se llama save_pool_to_disk tras el probe.

  4. El fix anterior (save_pool_to_disk en populate_pool force=True) solo
     resuelve cambios de COMPOSICIÓN (instalar/desinstalar providers).

  5. Para que los health_status del probe persistan incluso si sendBeacon
     falla, se necesita save_pool_to_disk también al final del probe.
""")

    # Cleanup
    shutil.rmtree(tmpdir)
    print(f"\n  Directorio temporal eliminado: {tmpdir}")

    # Exit code
    all_pass = all(results.values())
    sys.exit(0 if all_pass else 1)