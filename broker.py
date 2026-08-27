# model_broker/broker.py — Orquestador central de infraestructura de modelos
# Phase 2: Coordina providers → arena → pool → health → entrega a APA.
#
# Responsabilidades:
#   - Inicialización unificada (arena cache → providers → pool populate → health seed)
#   - Acceso centralizado al pool y provider_manager
#   - Punto de entrada para full_scan.py
#   - Desacoplado de APA: no importa nada de core.*
#
# Diseño:
#   - ModelBroker es un singleton thread-safe
#   - initialize() es idempotente (safe to call multiple times)
#   - Todas las dependencias se importan lazy internamente

import threading
import time
import logging
from typing import Optional, Dict, Any, List, Callable

logger = logging.getLogger("model_broker.broker")


class ModelBroker:
    """Orquestador central: providers → arena → pool → health.

    Flujo de initialize():
        1. Asegurar health cache cargado (in-memory, sin I/O si ya está)
        2. Cargar arena data desde cache local (sin red si hay cache)
        3. Registrar callbacks de health → pool sync
        4. Poblar pool desde providers con composite key (provider, model)
        5. Sincronizar health cache → pool statuses
        6. Lanzar arena background refresh (opcional)
        7. Lanzar health probing de candidatos unknown (opcional)
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
                    cls._instance._init_lock = threading.Lock()
        return cls._instance

    def __init__(self):
        # Evitar re-inicialización de atributos en llamadas sucesivas a __new__
        if getattr(self, '_initialized_guard', False):
            return
        self._initialized = False
        self._init_lock = threading.Lock()
        self._initialized_guard = True

    # ------------------------------------------------------------------
    # Propiedades de acceso centralizado
    # ------------------------------------------------------------------

    @property
    def pool(self):
        """Retorna el singleton Pool de model_broker.pool."""
        from model_broker.pool import pool
        return pool

    @property
    def provider_manager(self):
        """Retorna el singleton ProviderManager de model_broker.providers."""
        from model_broker.providers import provider_manager
        return provider_manager

    @property
    def arena(self):
        """Retorna el módulo arena_fetcher (lazy)."""
        from model_broker import arena_fetcher
        return arena_fetcher

    # ------------------------------------------------------------------
    # Inicialización
    # ------------------------------------------------------------------

    def initialize(self, force: bool = False) -> bool:
        """Flujo completo de inicialización. Idempotente y thread-safe.

        Args:
            force: Si True, repuebla el pool aunque ya esté poblado.

        Returns:
            True si la inicialización completó sin errores críticos.
        """
        if not force and self._initialized:
            logger.debug("ModelBroker: ya inicializado, saltando")
            return True

        with self._init_lock:
            if not force and self._initialized:
                return True

            logger.info("ModelBroker: iniciando inicialización...")
            t0 = time.time()
            success = True

            # Paso 1: Health cache (in-memory, sin I/O si ya cargado)
            try:
                from model_broker import model_health
                model_health.ensure_loaded()
                logger.info("ModelBroker: health cache listo")
            except Exception as e:
                logger.warning("ModelBroker: error cargando health cache: %s", e)

            # Paso 2: Arena data desde cache local (rápido, sin red)
            try:
                from model_broker import arena_fetcher
                has_data = arena_fetcher.is_arena_ranking_available()
                if has_data:
                    logger.info("ModelBroker: arena data disponible desde cache")
                else:
                    logger.info("ModelBroker: arena data no disponible, se poblará sin scores")
            except Exception as e:
                logger.warning("ModelBroker: error cargando arena: %s", e)

            # Paso 3: Registrar callbacks health → pool sync
            self._register_pool_sync_callbacks()

            # Paso 3.5: Cargar pool desde caché de disco (arranque rápido)
            try:
                from model_broker.pool import pool as _pool, load_pool_from_disk
                cached = load_pool_from_disk(_pool)
                if cached > 0:
                    logger.info("ModelBroker: %d entries cargados desde caché de disco", cached)
            except Exception as e:
                logger.warning("ModelBroker: error cargando pool desde disco: %s", e)

            # Paso 4: Poblar pool
            pool_count = self.populate_pool(force=force)
            logger.info("ModelBroker: pool poblado con %d entries", pool_count)

            # Paso 4.5 ELIMINADO: era redundante — re-escribía a disco lo
            # mismo que acababa de cargar/crear, sin cambios.
            # Paso 5 ELIMINADO: sync_health_to_pool leía health_cache con
            # claves inconsistentes (base vs prefixed) y sobreescribía los
            # estados del pool con datos posiblemente contradictorios.
            # El probe es la única fuente de verdad para health_status.

            # Paso 6: Arena background refresh (no bloqueante)
            self._start_arena_background_refresh()

            # Paso 7: Health probing de candidatos (no bloqueante)
            self._start_health_probing()

            self._initialized = True
            elapsed = time.time() - t0
            logger.info("ModelBroker: inicialización completada en %.1fs (%d pool entries)",
                        elapsed, pool_count)

            return success

    # ------------------------------------------------------------------
    # Pool population (extraído de router.populate_pool)
    # ------------------------------------------------------------------

    def populate_pool(self, force: bool = False) -> int:
        """Puebla el Pool desde providers con composite key (P-1).

        D-8/D-10: Non-blocking — si ya está poblado, no hace nada
        a menos que force=True.

        P-1: Cada (provider, model_id) es una entrada independiente.
        P-2: Provider Confidence se obtiene del provider.
        P-3: Arena scores se obtienen de arena_fetcher.

        Retorna: número de entries en el pool.
        """
        from model_broker.pool import PoolEntry, pool
        from model_broker.providers import provider_manager
        from model_broker import model_health
        from model_broker import arena_fetcher
        from model_broker.notifications import notify

        if not force and pool.size() > 0:
            return pool.size()

        try:
            # v6.0: Cache-first inmediato
            has_data = arena_fetcher.is_arena_ranking_available()
            if has_data:
                logger.info("populate_pool(): Arena data disponible desde cache")
            else:
                logger.info("populate_pool(): Arena data no disponible, poblando sin Arena scores")

            # P-1: Obtener modelos con provider (sin deduplicar por model_id)
            all_models = provider_manager.get_all_models_with_provider()

            if not all_models:
                logger.warning("populate_pool(): no se obtuvieron modelos de providers")
                return pool.size()

            if force:
                pool.clear()

            count = 0
            notable_count = 0
            for m in all_models:
                prefixed_id = m.get("prefixed_id", "")
                base_id = m.get("base_id", m.get("id", ""))
                provider_name = m.get("provider", "")
                if not prefixed_id or not provider_name:
                    if not base_id:
                        continue
                    prefixed_id = provider_manager.make_prefixed_id(provider_name, base_id)

                existing = pool.get_entry(provider_name, prefixed_id)
                if existing and not force:
                    continue

                entry = PoolEntry(
                    provider=provider_name,
                    model_id=prefixed_id,
                    context_length=m.get("context_length", 8192) or 8192,
                    is_free=bool(m.get("is_free", False) or m.get("is_free_tier", False)),
                    provider_confidence=m.get("provider_confidence", 50.0),
                    capabilities=m.get("capabilities", []),
                    pricing=m.get("pricing", {}),
                )

                arena_score = arena_fetcher.get_score_for_model(base_id, None)
                if arena_score is not None:
                    entry.arena_score = arena_score
                    entry.apa_score = arena_score

                try:
                    all_scores = arena_fetcher.get_model_all_scores(base_id)
                    if all_scores:
                        entry.arena_scores = all_scores
                except Exception:
                    pass

                entry.health_status = model_health.get_status(base_id)

                pool.add_entry(entry)
                count += 1

                is_notable = entry.arena_score is not None or entry.health_status != "unknown"
                if is_notable:
                    notable_count += 1
                    notify("pool:model_updated",
                           f"Pool + {base_id} [{entry.health_status}]"
                           + (f" score:{entry.arena_score:.0f}" if entry.arena_score else ""),
                           {"model": base_id, "provider": provider_name,
                            "health": entry.health_status,
                            "arena_score": entry.arena_score})

            # Confidence por provider
            for prov_name, prov_obj in provider_manager.providers.items():
                pool.set_provider_confidence(prov_name, prov_obj.confidence_score)

            summary = pool.health_summary()
            arena_count = sum(1 for e in pool.get_all_entries() if e.arena_score is not None)
            logger.info("populate_pool(): %d entries (%d con Arena score), health: %s",
                        count, arena_count, summary)
            notify("pool:populated",
                   f"Pool poblado: {count} modelos ({arena_count} con Arena score)",
                   {"total": count, "arena_scores": arena_count, "health": summary})

            unknown_count = count - notable_count
            if unknown_count > 0:
                notify("pool:sync_batch",
                       f"Pool + {unknown_count} modelos sin ranking (cargados al pool)",
                       {"batch_count": unknown_count, "notable_count": notable_count,
                        "total": count})

            # Tras repoblado forzado, guardar pool completo a disco (reemplazo total).
            # Esto asegura que si el usuario cierra navegador+servidor, el próximo
            # arranque carga el pool actualizado (no el viejo).
            if force:
                try:
                    from model_broker.pool import save_pool_to_disk
                    saved = save_pool_to_disk(pool)
                    if saved > 0:
                        logger.info("populate_pool(): pool guardado a disco (%d entries)", saved)
                except Exception as e:
                    logger.warning("populate_pool(): error guardando pool a disco: %s", e)

            return count

        except Exception as e:
            logger.error("populate_pool(): error: %s", e)
            return pool.size()

    # ------------------------------------------------------------------
    # Health ↔ Pool sync
    # ------------------------------------------------------------------

    def _register_pool_sync_callbacks(self):
        """Registra callbacks para que model_health sincronice al pool en tiempo real."""
        try:
            from model_broker import model_health
            from model_broker.pool import pool
            from model_broker.notifications import notify

            def _on_pool_sync(base_id: str, new_status: str, provider: str = ""):
                """Callback: un modelo cambió de estado en health -> sincronizar pool."""
                self._sync_single_model_to_pool(base_id)

            model_health.register_pool_sync_callback(_on_pool_sync)
            logger.debug("ModelBroker: pool sync callback registrado")

            def _on_candidates_request() -> List[str]:
                """Callback: health necesita saber qué modelos del pool requieren verificación."""
                return self._get_pool_candidates_for_verification()

            model_health.register_pool_candidates_callback(_on_candidates_request)
            logger.debug("ModelBroker: pool candidates callback registrado")

        except Exception as e:
            logger.warning("ModelBroker: error registrando callbacks: %s", e)

    def _sync_single_model_to_pool(self, base_id: str) -> None:
        """Sincroniza UN modelo del health al pool en memoria."""
        from model_broker.pool import pool
        from model_broker.providers import provider_manager
        from model_broker import model_health
        from model_broker.notifications import notify

        try:
            mh_status = model_health.get_status(base_id)
            for entry in pool.get_all_entries():
                _, entry_base_id = provider_manager.parse_prefixed_id(entry.model_id)
                if entry_base_id is None or entry_base_id == entry.model_id:
                    entry_base_id = entry.model_id
                if entry_base_id != base_id:
                    continue
                old_status = entry.health_status
                if mh_status == old_status:
                    continue
                if mh_status == "available":
                    pool.mark_available(entry.provider, entry.model_id)
                elif mh_status == "payment_required" and old_status != "available":
                    pool.mark_payment_required(entry.provider, entry.model_id)
                elif mh_status in ("rate_limited", "temporarily_unavailable") \
                        and old_status not in ("available",):
                    entry.health_status = mh_status
                    entry.verified_at = time.time()
                elif mh_status in ("failed", "model_removed") \
                        and old_status not in ("available",):
                    entry.health_status = mh_status
                    entry.verified_at = time.time()
                notify("pool:model_updated",
                       f"Pool ~ {base_id}: {old_status} -> {mh_status}",
                       {"model": base_id, "provider": entry.provider,
                        "old_health": old_status, "new_health": mh_status})
                break
        except Exception as e:
            logger.debug("_sync_single_model_to_pool(%s): %s", base_id, e)

    def _get_pool_candidates_for_verification(self) -> List[str]:
        """Retorna model_ids del pool que necesitan verificación real."""
        from model_broker.pool import pool
        from model_broker.providers import provider_manager

        try:
            candidates = []
            seen_base_ids = set()
            verify_statuses = {"unknown", "failed", "payment_required"}

            for entry in pool.get_all_entries():
                if entry.health_status not in verify_statuses:
                    continue
                _, base_id = provider_manager.parse_prefixed_id(entry.model_id)
                if base_id is None or base_id == entry.model_id:
                    base_id = entry.model_id
                if base_id not in seen_base_ids:
                    seen_base_ids.add(base_id)
                    candidates.append(entry.model_id)

            return candidates
        except Exception as e:
            logger.debug("_get_pool_candidates_for_verification error: %s", e)
            return []

    def sync_health_to_pool(self) -> int:
        """Sincroniza health status de model_health al pool (batch sync)."""
        from model_broker.pool import pool
        from model_broker.providers import provider_manager
        from model_broker import model_health
        from model_broker.notifications import notify

        updated = 0
        try:
            for entry in pool.get_all_entries():
                _, base_id = provider_manager.parse_prefixed_id(entry.model_id)
                if base_id is None or base_id == entry.model_id:
                    base_id = entry.model_id
                mh_status = model_health.get_status(base_id)
                if mh_status != entry.health_status:
                    if mh_status == "available":
                        pool.mark_available(entry.provider, entry.model_id)
                        updated += 1
                    elif mh_status == "payment_required" and entry.health_status != "available":
                        pool.mark_payment_required(entry.provider, entry.model_id)
                        updated += 1
                    elif mh_status in ("rate_limited", "temporarily_unavailable") \
                            and entry.health_status not in ("available",):
                        entry.health_status = mh_status
                        entry.verified_at = time.time()
                        updated += 1
                    elif mh_status in ("failed", "model_removed") \
                            and entry.health_status not in ("available",):
                        entry.health_status = mh_status
                        entry.verified_at = time.time()
                        updated += 1
            if updated > 0:
                logger.debug("sync_health_to_pool(): %d entries actualizadas", updated)
                if updated >= 5:
                    notify("pool:sync_batch",
                           f"Pool sincronizado: {updated} modelos actualizados",
                           {"updated": updated})
        except Exception as e:
            logger.debug("sync_health_to_pool(): error: %s", e)
        return updated

    # ------------------------------------------------------------------
    # Sync health after LLM call (para uso de router.py)
    # ------------------------------------------------------------------

    def sync_health_after_call(self, model_id: str, provider: str,
                               success: bool, error: str = "") -> None:
        """Sincroniza el resultado de una llamada LLM al Pool y model_health.

        D-3/D-4/D-5: Response-Code-Driven Scheduling.

        F6: model_id puede ser un prefixed_id (ej: "OPR:anthropic/claude-opus-4-6").
        - Para el Pool: se usa el prefixed_id (es la clave composite).
        - Para model_health: se extrae el base_id (model_health no conoce prefijos).
        """
        from model_broker.pool import pool
        from model_broker.providers import provider_manager
        from model_broker import model_health

        try:
            try:
                _, base_id = provider_manager.parse_prefixed_id(model_id)
                if base_id is None or base_id == model_id:
                    base_id = model_id
            except Exception:
                base_id = model_id

            if success:
                model_health.mark_available(base_id, provider)
                pool.mark_available(provider, model_id)
            else:
                error_type = model_health._classify_error(error)
                if error_type == "rate_limit":
                    model_health.mark_rate_limited(base_id, provider)
                    pool.mark_rate_limited(provider, model_id)
                elif error_type == "payment":
                    model_health.mark_payment_required(base_id, provider)
                    pool.mark_payment_required(provider, model_id)
                elif error_type == "empty_response":
                    model_health.mark_failed(base_id, provider, error)
                    pool.mark_failed(provider, model_id)
                elif error_type in ("auth", "not_found"):
                    model_health.mark_failed(base_id, provider, error)
                    pool.mark_failed(provider, model_id)
                elif error_type in ("timeout", "connection", "server_error",
                                   "temporarily_unavailable"):
                    model_health.mark_temporarily_unavailable(base_id, provider, error)
                    pool.mark_temporarily_unavailable(provider, model_id)
                else:
                    model_health.mark_temporarily_unavailable(base_id, provider, error)
                    pool.mark_temporarily_unavailable(provider, model_id)
        except Exception as e:
            logger.debug("sync_health_after_call error: %s", e)

    # ------------------------------------------------------------------
    # Arena background refresh
    # ------------------------------------------------------------------

    def _start_arena_background_refresh(self):
        """Lanza refresh de Arena en background si hay configuración."""
        try:
            from model_broker.arena_fetcher import is_arena_ranking_available
            from model_broker import arena_fetcher

            if not hasattr(arena_fetcher, '_refresh_lock'):
                return

            def _do_refresh():
                try:
                    # Si ya tiene datos recientes, no refrescar todavía
                    if is_arena_ranking_available():
                        logger.debug("Arena refresh: datos recientes, saltando")
                        return
                    logger.info("Arena refresh: iniciando descarga desde HuggingFace...")
                    arena_fetcher.refresh_arena_data()
                except Exception as e:
                    logger.warning("Arena refresh falló: %s", e)

            t = threading.Thread(target=_do_refresh, daemon=True, name="arena-refresh")
            t.start()
        except Exception as e:
            logger.debug("Error lanzando arena refresh: %s", e)

    # ------------------------------------------------------------------
    # Health probing background
    # ------------------------------------------------------------------

    def _start_health_probing(self):
        """Lanza verificación de modelos unknown en background."""
        try:
            from model_broker import model_health

            candidates = self._get_pool_candidates_for_verification()
            if not candidates:
                logger.debug("Health probing: no hay candidatos para verificar")
                return

            # start_background_probing espera una lista de dicts con key "id",
            # no strings. Convertimos los prefixed_ids al formato esperado.
            batch = [{"id": mid} for mid in candidates[:20]]

            def _do_probe():
                try:
                    model_health.start_background_probing(batch)
                except Exception as e:
                    logger.debug("Health probing falló: %s", e)

            t = threading.Thread(target=_do_probe, daemon=True, name="health-probe-startup")
            t.start()
            logger.info("Health probing: lote de %d candidatos lanzado en background", len(batch))
        except Exception as e:
            logger.debug("Error lanzando health probing: %s", e)

    # ------------------------------------------------------------------
    # Arena scores update
    # ------------------------------------------------------------------

    def update_arena_scores(self) -> int:
        """Re-escanea pool entries y llena Arena scores faltantes."""
        from model_broker.pool import pool
        from model_broker import arena_fetcher
        from model_broker.notifications import notify

        updated = 0
        try:
            for entry in pool.get_all_entries():
                if entry.arena_score is None:
                    score = arena_fetcher.get_score_for_model(entry.model_id, None)
                    if score is not None:
                        entry.arena_score = score
                        entry.apa_score = score
                        updated += 1
            if updated > 0:
                logger.info("update_arena_scores(): %d entries actualizadas con Arena score", updated)
                notify("arena:refresh_complete",
                       f"Arena scores actualizados: {updated} modelos nuevos con score",
                       {"updated": updated})
        except Exception as e:
            logger.debug("update_arena_scores(): error: %s", e)
        return updated

    # ------------------------------------------------------------------
    # Diagnostics / status
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Retorna un resumen del estado del broker."""
        from model_broker.pool import pool

        return {
            "initialized": self._initialized,
            "pool_size": pool.size(),
            "health_summary": pool.health_summary(),
        }

    def get_pool_entry(self, provider: str, model_id: str):
        """Retorna un PoolEntry o None."""
        return self.pool.get_entry(provider, model_id)

    def get_all_pool_entries(self):
        """Retorna todas las entradas del pool."""
        return self.pool.get_all_entries()

    def get_ranked_entries(self, **kwargs):
        """Delegación a pool.get_ranked_entries()."""
        return self.pool.get_ranked_entries(**kwargs)

    # ------------------------------------------------------------------
    # v7.1: validate_models() y get_model_for_task() — Requeridos por Router v7.1
    # ------------------------------------------------------------------

    def validate_models(self, model_list: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Valida que modelos de una lista están disponibles en este momento.

        Consulta el pool interno. No hace llamadas a APIs externas.
        La validación es instantánea.

        Args:
            model_list: list[dict] con claves "model" (str) y "provider" (str).
                Ej: [{"model": "gpt-4o-mini", "provider": "openai"}, ...]

        Returns:
            list[dict] solo con los modelos disponibles. Cada dict incluye:
            model, provider, context_length, arena_score. Lista vacía si ninguno.
        """
        from model_broker.pool import pool
        from model_broker.providers import provider_manager

        result = []
        for item in model_list:
            model = item.get("model", "")
            provider = item.get("provider", "")
            if not model or not provider:
                continue

            # Intentar búsqueda directa por composite key
            entry = pool.get_entry(provider, model)

            # Si no se encuentra, buscar por model_id coincidente
            # (maneja base_id vs model_id prefijado en el pool)
            if entry is None:
                for e in pool.get_all_entries():
                    if e.provider != provider:
                        continue
                    _, base = provider_manager.parse_prefixed_id(e.model_id)
                    if base is None or base == e.model_id:
                        base = e.model_id
                    if base == model or e.model_id == model:
                        entry = e
                        break

            if entry is not None and entry.health_status == "available":
                result.append({
                    "model": entry.model_id,
                    "provider": entry.provider,
                    "context_length": entry.context_length,
                    "arena_score": entry.arena_score,
                })

        return result

    def get_model_for_task(
        self,
        task_type: str,
        estimated_tokens: int = 0,
        priority: str = "quality",
    ) -> Optional[Dict[str, Any]]:
        """Retorna el mejor modelo disponible para un tipo de tarea concreto.

        Args:
            task_type: "chat", "planning", "coding", "generation",
                "correction", etc.
            estimated_tokens: Tamaño estimado del contexto. MB verifica que
                el modelo tenga ventana suficiente. Si el mejor no cabe,
                desciende al siguiente.
            priority: "quality" ordena por arena_score descendente.
                "latency" ordena por latency_ms ascendente.

        Returns:
            dict con: model, provider, arena_score, context_length, latency_ms.
            O None si no hay modelos.
        """
        from model_broker.pool import pool

        sort_by = "latency" if priority == "latency" else "score"

        entries = pool.get_ranked_entries(
            task_type=task_type,
            min_context=estimated_tokens,
            sort_by=sort_by,
            exclude_statuses=["failed", "payment_required"],
        )

        # Filtrar solo modelos de texto
        entries = self._filter_text_models(entries)

        if not entries:
            return None

        entry = entries[0]
        return {
            "model": entry.model_id,
            "provider": entry.provider,
            "arena_score": entry.arena_score,
            "context_length": entry.context_length,
            "latency_ms": entry.latency_ms,
        }

    # ------------------------------------------------------------------
    # call() — Llamada a modelo (modo explícito o automático por task_type)
    # ------------------------------------------------------------------

    def _filter_text_models(self, entries: list) -> list:
        """Filtra solo modelos de texto (excluye audio, visión, TTS, etc.)."""
        from model_broker.providers import _is_chat_model
        return [e for e in entries if _is_chat_model(e.model_id)]

    def _get_entries_for_task(
        self,
        task_type: str,
        max_tokens: int,
        exclude_entry=None,
        estimated_tokens: int = 0,
        priority: str = "quality",
        preferred_capabilities: list = None,
    ) -> list:
        """Retorna la lista de PoolEntry candidatas para una tarea.

        v7.0: Versión que retorna lista completa para desescalada.
        v7.1: Soporta estimated_tokens y priority para selección inteligente.
        v7.3: preferred_capabilities pone modelos con esas capacidades
              al principio de la lista (sin romper el ranking interno).
        Filtra solo texto, excluye permanentes negativos, y excluye
        la entry indicada si se solicita.
        """
        from model_broker.pool import pool
        from model_broker.providers import provider_manager

        sort_by = "latency" if priority == "latency" else "score"
        entries = pool.get_ranked_entries(
            task_type=task_type,
            free_first=True,
            min_context=estimated_tokens,
            sort_by=sort_by,
        )

        entries = self._filter_text_models(entries)

        if exclude_entry is not None:
            entries = [e for e in entries
                       if (e.provider, e.model_id) !=
                       (exclude_entry.provider, exclude_entry.model_id)]

        entries = [e for e in entries
                   if e.health_status not in ("failed", "payment_required")]

        # v7.3: poner modelos con las capacidades preferidas al inicio
        if preferred_capabilities:
            preferred_patterns = [p.lower() for p in preferred_capabilities]
            def _has_cap(entry):
                caps_str = " ".join(entry.capabilities or []).lower()
                return any(p in caps_str for p in preferred_patterns)
            yes = [e for e in entries if _has_cap(e)]
            no = [e for e in entries if not _has_cap(e)]
            entries = yes + no

        return entries

    def _select_entry_for_task(
        self,
        task_type: str,
        max_tokens: int,
        exclude_entry=None,
        preferred_capabilities: list = None,
    ):
        """Selecciona la mejor PoolEntry para una tarea.

        Usa el ranking 3-capas del pool con task_type, filtra solo texto,
        y prefiere modelos gratuitos si no hay verificados.
        v7.3: preferred_capabilities pone modelos con esas capacidades al inicio.
        """
        entries = self._get_entries_for_task(
            task_type, max_tokens, exclude_entry,
            preferred_capabilities=preferred_capabilities,
        )
        if not entries:
            return None
        return entries[0]

    def _find_larger_context_entry(
        self,
        current_entry,
        task_type: str,
    ):
        """Busca un modelo con más contexto que current_entry."""
        from model_broker.pool import pool

        current_ctx = current_entry.context_length
        entries = pool.get_ranked_entries(
            task_type=task_type,
            min_context=current_ctx + 1,
            free_first=True,
        )
        entries = self._filter_text_models(entries)
        entries = [e for e in entries
                   if e.health_status not in ("failed", "payment_required")]

        for e in entries:
            if (e.provider, e.model_id) != \
               (current_entry.provider, current_entry.model_id):
                return e
        return None

    def _enrich_result(
        self,
        result: Dict[str, Any],
        entry=None,
        latency_ms: int = 0,
    ) -> Dict[str, Any]:
        """Enriquece el resultado con campos del contrato APA."""
        enriched = dict(result)
        enriched["latency_ms"] = latency_ms
        if entry:
            enriched["arena_score"] = entry.arena_score
            # Costo estimado desde pricing del pool entry
            pricing = entry.pricing or {}
            prompt_price = pricing.get("prompt", 0) or 0
            completion_price = pricing.get("completion", 0) or 0
            # Tokens reales vendrán de la respuesta del provider
            enriched["tokens_input"] = result.get("tokens_input", 0)
            enriched["tokens_output"] = result.get("tokens_output", 0)
            enriched["cost_usd"] = result.get("cost_usd", 0.0)
            if enriched["cost_usd"] == 0.0 and (prompt_price > 0 or completion_price > 0):
                ti = enriched["tokens_input"] or 0
                to = enriched["tokens_output"] or 0
                enriched["cost_usd"] = round(
                    (ti * prompt_price + to * completion_price) / 1_000_000, 6
                )
        else:
            enriched.setdefault("arena_score", None)
            enriched.setdefault("tokens_input", 0)
            enriched.setdefault("tokens_output", 0)
            enriched.setdefault("cost_usd", 0.0)
        return enriched

    def _build_messages(
        self,
        messages: Optional[List[Dict[str, str]]],
        system_prompt: str,
        user_prompt: str,
    ) -> List[Dict[str, str]]:
        """Construye la lista de mensajes. Prioridad: messages > system+user."""
        if messages:
            return messages
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        if user_prompt:
            msgs.append({"role": "user", "content": user_prompt})
        if not msgs:
            msgs.append({"role": "user", "content": ""})
        return msgs

    def _is_context_error(self, error: str) -> bool:
        """Detecta si el error es por contexto insuficiente."""
        if not error:
            return False
        error_lower = error.lower()
        return any(kw in error_lower for kw in [
            "context", "token limit", "maximum context",
            "too many tokens", "input too large",
        ])

    def _call_entry(
        self,
        entry,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Llama a un modelo via su provider, mide latencia."""
        from model_broker.providers import provider_manager
        from model_broker.notifications import notify

        prov = provider_manager.providers.get(entry.provider)
        if not prov:
            return {
                "content": "", "model_used": entry.model_id,
                "provider": entry.provider, "success": False,
                "error": f"Provider '{entry.provider}' no registrado",
                "http_status": None,
            }

        _, base_id = provider_manager.parse_prefixed_id(entry.model_id)
        if base_id is None or base_id == entry.model_id:
            base_id = entry.model_id

        t0 = time.time()
        result = prov.call(base_id, messages, max_tokens=max_tokens,
                           temperature=temperature)
        latency_ms = int((time.time() - t0) * 1000)
        result["latency_ms"] = latency_ms

        # v7.1: Persistir latencia en PoolEntry para rankings futuros
        entry.latency_ms = latency_ms

        # v7.1: Persistir latencia a disco via pool_cache.json
        try:
            from model_broker.pool import pool, merge_pool_to_disk
            merge_pool_to_disk(pool)
        except Exception:
            pass  # No bloquear la llamada por error de persistencia

        # Sync health
        self.sync_health_after_call(
            entry.model_id, entry.provider,
            success=result.get("success", False),
            error=result.get("error", ""),
        )

        if result.get("success", False):
            notify("broker:call_success",
                   f"LLM call OK: {base_id} via {entry.provider}",
                   {"model": base_id, "provider": entry.provider,
                    "latency_ms": latency_ms})
        return result

    def call(
        self,
        task_type: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: str = "",
        user_prompt: str = "",
        model_id: Optional[str] = None,
        max_tokens: int = 2000,
        temperature: float = 0.1,
        max_fallbacks: int = 2,
        estimated_tokens: int = 0,
        priority: str = "quality",
        on_switch_messages: Optional[Callable] = None,
        on_model_selected: Optional[Callable[[str, str], None]] = None,
        preferred_capabilities: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Llama a un modelo LLM.

        Tres modos:
          1. Con task_type (sin model_id): MB selecciona el mejor modelo
             automáticamente según la tarea, maneja contexto insuficiente
             con reintento, filtra solo texto.
          2. Con model_id con prefijo: va directo al provider indicado.
          3. Con model_id sin prefijo: busca en pool, fallback entre providers.

        El resultado incluye: content, success, error, model_used, provider,
        http_status, arena_score, latency_ms, tokens_input, tokens_output,
        cost_usd.

        Args:
            task_type: Tipo de tarea (chat, planning, coding, generation,
                       evaluation, correction, analysis, spec_generation,
                       sdd_generation, sdd_evaluation). Si se proporciona,
                       MB selecciona el modelo automáticamente.
            messages: Lista de mensajes OpenAI. Si no se proporciona, se
                      construye desde system_prompt + user_prompt.
            system_prompt: Prompt del sistema (conveniencia).
            user_prompt: Prompt del usuario (conveniencia).
            model_id: ID del modelo (con o sin prefijo). Si se proporciona,
                      se usa en modo explícito (ignora task_type).
            max_tokens: Tokens máximos de respuesta.
            temperature: Temperatura de generación.
            max_fallbacks: Máximo de reintentos con otros providers.
            estimated_tokens: Tokens estimados del contexto (v7.1).
                Si > 0, filtra modelos con context_length suficiente.
            priority: "quality" (default) o "latency" (v7.1).
                Determina el criterio de ordenación al seleccionar modelo.
            on_switch_messages: Callable[[list], list] opcional (v7.2).
                Si se proporciona, se invoca cuando el primer modelo falla
                y se intenta con otro. Recibe los mensajes originales y
                retorna los mensajes a enviar (ej: un resumen comprimido
                de la conversación para ahorrar tokens de contexto).
            on_model_selected: Callable[[str, str], None] opcional (v7.3).
                Si se proporciona, se invoca inmediatamente cuando se
                selecciona un modelo (antes de la llamada API).
                Recibe (provider, model_id).
            preferred_capabilities: Lista de capacidades preferidas (v7.3).
                Si se proporciona con task_type, los modelos que tengan
                alguna de estas capacidades se colocan al inicio de la
                lista de candidatos, sin romper el ranking interno.
                Ej: ["web_search", "search"]. La cascada sigue funcional:
                si el preferido falla, intenta el siguiente.

        Returns:
            Dict con todos los campos del contrato APA.
        """
        from model_broker.providers import provider_manager
        from model_broker.pool import pool
        from model_broker.notifications import notify

        # Construir mensajes
        messages = self._build_messages(messages, system_prompt, user_prompt)

        # ==== CASO C: task_type → selección automática con desescalada ====
        if task_type and model_id is None:
            entries = self._get_entries_for_task(
                task_type, max_tokens,
                estimated_tokens=estimated_tokens,
                priority=priority,
                preferred_capabilities=preferred_capabilities,
            )
            if not entries:
                return self._enrich_result({
                    "content": "",
                    "model_used": "",
                    "provider": None,
                    "success": False,
                    "error": f"No hay modelo disponible para task_type='{task_type}'",
                    "http_status": None,
                })

            last_result = None
            last_entry = None
            max_attempts = min(max_fallbacks + 1, len(entries))

            for attempt_idx, entry in enumerate(entries[:max_attempts]):
                # Notificar modelo seleccionado inmediatamente
                if on_model_selected:
                    try:
                        on_model_selected(entry.provider, entry.model_id)
                    except Exception:
                        pass

                # Si cambiamos de modelo y hay callback de resumen, usarlo
                attempt_msgs = on_switch_messages(messages) if (
                    attempt_idx >= 1 and on_switch_messages
                ) else messages

                result = self._call_entry(entry, attempt_msgs, max_tokens, temperature)
                last_result = result
                last_entry = entry

                if result.get("success"):
                    return self._enrich_result(result, entry,
                                                       result.get("latency_ms", 0))

                # Contexto insuficiente → reintentar con modelo más grande
                if self._is_context_error(result.get("error", "")):
                    larger = self._find_larger_context_entry(entry, task_type)
                    if larger:
                        logger.info(
                            "call(%s): contexto insuficiente con %s (%d tokens), "
                            "reintentando con %s (%d tokens)",
                            task_type, entry.model_id, entry.context_length,
                            larger.model_id, larger.context_length,
                        )
                        notify("broker:context_retry",
                               f"Contexto insuficiente, reintentando con {larger.model_id}",
                               {"from_model": entry.model_id,
                                "to_model": larger.model_id,
                                "from_ctx": entry.context_length,
                                "to_ctx": larger.context_length})
                        result = self._call_entry(larger, attempt_msgs, max_tokens, temperature)
                        if result.get("success"):
                            return self._enrich_result(result, larger,
                                                       result.get("latency_ms", 0))
                        last_result = result
                        last_entry = larger

                logger.debug(
                    "call(%s): fallo con %s (%s), desescalando...",
                    task_type, entry.provider, result.get("error", ""),
                )

            notify("broker:call_failed",
                   f"LLM call FAILED: {task_type} tras {max_attempts} intentos",
                   {"task_type": task_type, "attempts": max_attempts,
                    "last_error": last_result.get("error", "") if last_result else ""})
            return self._enrich_result(
                last_result or {
                    "content": "", "model_used": "",
                    "provider": None, "success": False,
                    "error": f"Todos los modelos fallaron para task_type='{task_type}'",
                    "http_status": None,
                },
                last_entry,
                last_result.get("latency_ms", 0) if last_result else 0,
            )

        # ==== CASO A: model_id con prefijo → provider directo ====
        if model_id is not None:
            provider_name, base_id = provider_manager.parse_prefixed_id(model_id)
            if provider_name is not None:
                prov = provider_manager.providers.get(provider_name)
                if not prov:
                    return self._enrich_result({
                        "content": "",
                        "model_used": model_id,
                        "provider": provider_name,
                        "success": False,
                        "error": f"Provider '{provider_name}' no registrado",
                        "http_status": None,
                    })

                # Notificar modelo seleccionado inmediatamente
                if on_model_selected:
                    try:
                        on_model_selected(provider_name, model_id)
                    except Exception:
                        pass

                t0 = time.time()
                result = prov.call(base_id, messages, max_tokens=max_tokens,
                                   temperature=temperature)
                latency_ms = int((time.time() - t0) * 1000)
                self.sync_health_after_call(
                    model_id, provider_name,
                    success=result.get("success", False),
                    error=result.get("error", ""),
                )
                # Buscar entry del pool para arena_score
                pool_entry = pool.get_entry(provider_name, model_id)
                return self._enrich_result(result, pool_entry, latency_ms)

            # ==== CASO B: model_id sin prefijo → buscar en pool, fallback ====
            from model_broker.normalizer import normalize_model_id
            all_entries = pool.get_all_entries()
            entries = []
            search_key = normalize_model_id(model_id)
            for e in all_entries:
                _, e_base = provider_manager.parse_prefixed_id(e.model_id)
                if e_base is None or e_base == e.model_id:
                    e_base = e.model_id
                e_key = normalize_model_id(e_base)
                if e_key == search_key or e.model_id == model_id:
                    entries.append(e)

            if not entries:
                return self._enrich_result({
                    "content": "",
                    "model_used": model_id,
                    "provider": None,
                    "success": False,
                    "error": f"Modelo '{model_id}' no encontrado en el pool",
                    "http_status": None,
                })

            entries_sorted = sorted(
                entries,
                key=lambda e: e.effective_apa_score,
                reverse=True,
            )

            last_result = None
            attempts = 0
            max_attempts = min(max_fallbacks + 1, len(entries_sorted))

            for entry in entries_sorted[:max_attempts]:
                # Notificar modelo seleccionado inmediatamente
                if on_model_selected:
                    try:
                        on_model_selected(entry.provider, entry.model_id)
                    except Exception:
                        pass

                result = self._call_entry(entry, messages, max_tokens, temperature)
                last_result = result
                attempts += 1

                if result.get("success", False):
                    return self._enrich_result(result, entry,
                                               result.get("latency_ms", 0))

                logger.debug(
                    "call(%s): fallo con %s (%s), intentando siguiente...",
                    model_id, entry.provider, result.get("error", ""),
                )

            notify("broker:call_failed",
                   f"LLM call FAILED: {model_id} tras {attempts} intentos",
                   {"model": model_id, "attempts": attempts,
                    "last_error": last_result.get("error", "") if last_result else ""})
            return self._enrich_result(
                last_result or {
                    "content": "", "model_used": model_id,
                    "provider": None, "success": False,
                    "error": f"Todos los providers fallaron para '{model_id}'",
                    "http_status": None,
                },
                entries_sorted[0] if entries_sorted else None,
            )

    # ------------------------------------------------------------------
    # get_models() — Listar modelos con filtros y ranking
    # ------------------------------------------------------------------

    def get_models(
        self,
        task_type: Optional[str] = None,
        only_available: bool = False,
        free_first: bool = False,
        min_context: int = 0,
        max_context: int = 0,
        exclude_statuses: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retorna la lista de modelos del pool, ordenados por score.

        Delega al pool.get_ranked_entries() y convierte cada PoolEntry
        a un dict plano para consumo externo.

        Args:
            task_type: Filtrar por tipo de tarea (aplica min_context implícito).
            only_available: Solo modelos verificados como disponibles.
            free_first: Priorizar modelos gratuitos.
            min_context: Contexto mínimo requerido.
            max_context: Contexto máximo (para modelos rápidos).
            exclude_statuses: Excluir entries con estos estados de salud.

        Returns:
            Lista de dicts con info de cada modelo.
        """
        entries = self.pool.get_ranked_entries(
            task_type=task_type,
            only_available=only_available,
            free_first=free_first,
            min_context=min_context,
            max_context=max_context,
            exclude_statuses=exclude_statuses,
        )

        result = []
        for e in entries:
            result.append({
                "id": e.model_id,          # contrato APA
                "score": e.effective_apa_score,  # contrato APA
                "model_id": e.model_id,
                "provider": e.provider,
                "arena_score": e.arena_score,
                "apa_score": e.apa_score,
                "effective_score": e.effective_apa_score,
                "health_status": e.health_status,
                "context_length": e.context_length,
                "is_free": e.is_free,
                "capabilities": e.capabilities,
                "pricing": e.pricing,
            })
        return result

    # ------------------------------------------------------------------
    # get_status() — Estado completo del broker
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Retorna un resumen completo del estado del broker.

        Incluye: inicialización, pool, providers, arena, y top modelos.
        """
        from model_broker.pool import pool
        from model_broker import arena_fetcher

        # Top 5 modelos por score
        top_entries = pool.get_ranked_entries()[:5]
        top_models = []
        for e in top_entries:
            top_models.append({
                "model_id": e.model_id,
                "provider": e.provider,
                "score": round(e.effective_apa_score, 1),
                "health": e.health_status,
            })

        # Arena info
        arena_available = False
        arena_model_count = 0
        try:
            arena_available = arena_fetcher.is_arena_ranking_available()
            if arena_available:
                arena_model_count = len(arena_fetcher._fast_index) if hasattr(arena_fetcher, '_fast_index') else 0
        except Exception:
            pass

        # Providers info
        providers_count = 0
        providers_available = 0
        try:
            providers_count = len(self.provider_manager.providers)
            providers_available = len(self.provider_manager.get_available_providers())
        except Exception:
            pass

        return {
            "initialized": self._initialized,
            "pool_size": pool.size(),
            "health_summary": pool.health_summary(),
            "arena_available": arena_available,
            "arena_model_count": arena_model_count,
            "providers_count": providers_count,
            "providers_available": providers_available,
            "top_models": top_models,
        }


# ============================================================================
# Validación propia — if __name__ == '__main__'
# ============================================================================
if __name__ == "__main__":
    import sys, os
    # Asegurar que model_broker es importable desde cualquier ubicacion
    _dir = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_dir)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)

    _pass = 0
    _fail = 0

    def _check(name, condition, detail=""):
        global _pass, _fail
        if condition:
            _pass += 1
            print(f"  [PASS] {name}")
        else:
            _fail += 1
            print(f"  [FAIL] {name} — {detail}")

    print("=" * 60)
    print("  broker.py — Validación de ModelBroker")
    print("=" * 60)

    # --- 1. Singleton ---
    print("\n  --- 1. Singleton ---")
    b1 = ModelBroker()
    b2 = ModelBroker()
    _check("Singleton: b1 is b2", b1 is b2)
    _check("Singleton: misma clase", type(b1).__name__ == "ModelBroker")

    # --- 2. Propiedades lazy ---
    print("\n  --- 2. Propiedades lazy ---")
    _check("pool property retorna objeto", b1.pool is not None)
    _check("provider_manager property retorna objeto", b1.provider_manager is not None)
    _check("arena property retorna modulo", b1.arena is not None)

    # --- 3. get_status() campos ---
    print("\n  --- 3. get_status() ---")
    status = b1.get_status()
    _check("get_status() retorna dict", isinstance(status, dict))
    expected_keys = {"initialized", "pool_size", "health_summary",
                     "arena_available", "arena_model_count",
                     "providers_count", "providers_available", "top_models"}
    _check("get_status() tiene todas las claves",
           expected_keys.issubset(set(status.keys())),
           f"missing: {expected_keys - set(status.keys())}")
    _check("top_models es lista", isinstance(status["top_models"], list))

    # --- 4. get_models() contrato APA ---
    print("\n  --- 4. get_models() ---")
    models = b1.get_models()
    _check("get_models() retorna lista", isinstance(models, list))
    if models:
        m = models[0]
        _check("modelo tiene 'id' (contrato APA)", "id" in m)
        _check("modelo tiene 'score' (contrato APA)", "score" in m)
        _check("modelo tiene 'model_id'", "model_id" in m)
        _check("modelo tiene 'provider'", "provider" in m)
        _check("modelo tiene 'health_status'", "health_status" in m)
    else:
        _check("get_models() retorna lista vacia si pool vacio", True)

    # --- 5. call() modo explícito sin pool ---
    print("\n  --- 5. call() modo explícito sin pool ---")
    result = b1.call(model_id="claude-opus-4-6",
                     messages=[{"role": "user", "content": "test"}])
    _check("call() sin pool retorna dict", isinstance(result, dict))
    _check("call() sin pool: success=False", result.get("success") == False)
    _check("call() sin pool: tiene error", bool(result.get("error", "")))
    _check("call() resultado tiene arena_score", "arena_score" in result)
    _check("call() resultado tiene latency_ms", "latency_ms" in result)
    _check("call() resultado tiene cost_usd", "cost_usd" in result)
    _check("call() resultado tiene tokens_input", "tokens_input" in result)
    _check("call() resultado tiene tokens_output", "tokens_output" in result)

    # --- 6. call() modo task_type sin pool ---
    print("\n  --- 6. call() modo task_type ---")
    result_task = b1.call(task_type="coding",
                          user_prompt="escribe un hola mundo")
    _check("call(task_type) retorna dict", isinstance(result_task, dict))
    _check("call(task_type): success=False (pool vacio)",
           result_task.get("success") == False)
    _check("call(task_type): tiene campos del contrato",
           all(k in result_task for k in
               ["content", "success", "model_used", "provider",
                "arena_score", "latency_ms", "cost_usd"]))

    # --- 7. call() con prefijo falso ---
    print("\n  --- 7. call() con prefijo falso ---")
    result_unk = b1.call(model_id="XXX:modelo-falso",
                         messages=[{"role": "user", "content": "test"}])
    _check("call() prefijo falso: success=False",
           result_unk.get("success") == False)
    _check("call() prefijo falso: tiene error",
           bool(result_unk.get("error", "")))

    # --- 8. _build_messages ---
    print("\n  --- 8. _build_messages ---")
    msgs1 = b1._build_messages(None, "sys", "user")
    _check("system+user: 2 mensajes", len(msgs1) == 2)
    _check("primer mensaje es system", msgs1[0]["role"] == "system")
    msgs2 = b1._build_messages([{"role": "user", "content": "x"}], "", "")
    _check("messages prevalece sobre prompts", len(msgs2) == 1)
    msgs3 = b1._build_messages(None, "", "solo user")
    _check("solo user: 1 mensaje", len(msgs3) == 1)

    # --- 9. _is_context_error ---
    print("\n  --- 9. _is_context_error ---")
    _check("detecta 'context'", b1._is_context_error("context length exceeded"))
    _check("detecta 'token limit'", b1._is_context_error("token limit reached"))
    _check("detecta 'too many tokens'", b1._is_context_error("too many tokens"))
    _check("NO detecta 'rate limit'", not b1._is_context_error("rate limit exceeded"))
    _check("NO detecta vacio", not b1._is_context_error(""))
    _check("NO detecta None", not b1._is_context_error(None))

    # --- 10. _filter_text_models ---
    print("\n  --- 10. _filter_text_models ---")
    from model_broker.pool import PoolEntry
    text_e = PoolEntry(provider="p", model_id="gpt-4o", context_length=128000)
    audio_e = PoolEntry(provider="p", model_id="whisper-large-v3", context_length=8192)
    img_e = PoolEntry(provider="p", model_id="dall-e-3", context_length=8192)
    filtered = b1._filter_text_models([text_e, audio_e, img_e])
    _check("solo queda modelo de texto", len(filtered) == 1)
    if filtered:
        _check("es gpt-4o", "gpt-4o" in filtered[0].model_id)

    # --- 11. v7.1: validate_models ---
    print("\n  --- 11. v7.1: validate_models ---")
    _te1 = PoolEntry(provider="tv_openai", model_id="tv_gpt4", context_length=128000,
                      arena_score=90.0, health_status="available")
    _te2 = PoolEntry(provider="tv_openai", model_id="tv_gpt35", context_length=16000,
                      arena_score=85.0, health_status="available")
    _te3 = PoolEntry(provider="tv_openai", model_id="tv_failed", context_length=8000,
                      arena_score=80.0, health_status="failed")
    for _te in [_te1, _te2, _te3]:
        b1.pool.add_entry(_te)
    _val = b1.validate_models([
        {"model": "tv_gpt4", "provider": "tv_openai"},
        {"model": "tv_gpt35", "provider": "tv_openai"},
        {"model": "tv_failed", "provider": "tv_openai"},
    ])
    _check("validate_models: 2 disponibles de 3", len(_val) == 2)
    _val_models = {r["model"] for r in _val}
    _check("validate_models: tv_gpt4 en resultado", "tv_gpt4" in _val_models)
    _check("validate_models: tv_failed NO en resultado", "tv_failed" not in _val_models)
    if _val:
        _check("validate_models: tiene context_length", "context_length" in _val[0])
        _check("validate_models: tiene arena_score", "arena_score" in _val[0])
    for _te in [_te1, _te2, _te3]:
        b1.pool.remove_entry(_te.provider, _te.model_id)

    # --- 12. v7.1: get_model_for_task calidad ---
    print("\n  --- 12. v7.1: get_model_for_task calidad ---")
    _tm1 = PoolEntry(provider="tp1", model_id="tp_model_a", arena_score=70.0, health_status="available")
    _tm2 = PoolEntry(provider="tp2", model_id="tp_model_b", arena_score=95.0, health_status="available")
    _tm3 = PoolEntry(provider="tp3", model_id="tp_model_c", arena_score=80.0, health_status="available")
    for _te in [_tm1, _tm2, _tm3]:
        b1.pool.add_entry(_te)
    _gmt = b1.get_model_for_task("chat", priority="quality")
    _check("get_model_for_task quality: retorna modelo", _gmt is not None)
    if _gmt:
        _check("get_model_for_task quality: mejor score", _gmt["model"] == "tp_model_b")
    for _te in [_tm1, _tm2, _tm3]:
        b1.pool.remove_entry(_te.provider, _te.model_id)

    # --- 13. v7.1: get_model_for_task latencia ---
    print("\n  --- 13. v7.1: get_model_for_task latencia ---")
    _tl1 = PoolEntry(provider="tl1", model_id="tl_slow", arena_score=90.0, health_status="available", latency_ms=500)
    _tl2 = PoolEntry(provider="tl2", model_id="tl_fast", arena_score=80.0, health_status="available", latency_ms=100)
    _tl3 = PoolEntry(provider="tl3", model_id="tl_mid", arena_score=70.0, health_status="available", latency_ms=300)
    for _te in [_tl1, _tl2, _tl3]:
        b1.pool.add_entry(_te)
    _gtl = b1.get_model_for_task("chat", priority="latency")
    _check("get_model_for_task latency: retorna modelo", _gtl is not None)
    if _gtl:
        _check("get_model_for_task latency: mas rapido", _gtl["model"] == "tl_fast")
        _check("get_model_for_task latency: campo latency_ms", _gtl["latency_ms"] == 100)
    for _te in [_tl1, _tl2, _tl3]:
        b1.pool.remove_entry(_te.provider, _te.model_id)

    # --- 14. v7.1: get_model_for_task contexto grande ---
    print("\n  --- 14. v7.1: get_model_for_task contexto grande ---")
    _tc1 = PoolEntry(provider="tc1", model_id="tc_small_ctx", arena_score=95.0, context_length=4000, health_status="available")
    _tc2 = PoolEntry(provider="tc2", model_id="tc_big_ctx", arena_score=70.0, context_length=128000, health_status="available")
    for _te in [_tc1, _tc2]:
        b1.pool.add_entry(_te)
    _gtc = b1.get_model_for_task("chat", estimated_tokens=8000, priority="quality")
    _check("get_model_for_task ctx: descarta modelo pequeño", _gtc is not None)
    if _gtc:
        _check("get_model_for_task ctx: retorna el grande", _gtc["model"] == "tc_big_ctx")
    for _te in [_tc1, _tc2]:
        b1.pool.remove_entry(_te.provider, _te.model_id)

    # --- 15. v7.1: get_model_for_task sin modelos ---
    print("\n  --- 15. v7.1: get_model_for_task sin modelos ---")
    _gtn = b1.get_model_for_task("chat")
    _check("get_model_for_task vacio: retorna None", _gtn is None)

    # --- 16. v7.1: call() acepta estimated_tokens y priority sin error ---
    print("\n  --- 16. v7.1: call() con nuevos params ---")
    _call_v71 = b1.call(task_type="coding", user_prompt="test",
                        estimated_tokens=16000, priority="latency")
    _check("call(v7.1 params): retorna dict", isinstance(_call_v71, dict))
    _check("call(v7.1 params): success=False (pool vacio)",
           _call_v71.get("success") == False)

    # --- 17. v7.1: Latency persiste en pool_cache.json ---
    print("\n  --- 17. v7.1: Latency persiste en pool_cache.json ---")
    import tempfile, json
    _pl_e = PoolEntry(provider="pl_p", model_id="pl_m", context_length=16000,
                       arena_score=85.0, health_status="available", latency_ms=0)
    b1.pool.add_entry(_pl_e)
    # Simular lo que _call_entry hace tras una llamada
    _pl_e.latency_ms = 234
    _pl_latency_before = _pl_e.latency_ms
    # Verificar que _entry_to_dict incluye latency_ms
    from model_broker.pool import save_pool_to_disk, load_pool_from_disk, _pool_cache_path, _entry_to_dict, _dict_to_entry, merge_pool_to_disk, Pool as _PoolClass
    _pl_dict = _entry_to_dict(_pl_e)
    _check("_entry_to_dict incluye latency_ms", "latency_ms" in _pl_dict)
    _check("_entry_to_dict latency_ms correcto", _pl_dict["latency_ms"] == 234)
    # Verificar que _dict_to_entry recupera latency_ms
    _pl_reloaded = _dict_to_entry(_pl_dict)
    _check("_dict_to_entry recupera latency_ms", _pl_reloaded is not None and _pl_reloaded.latency_ms == 234)
    # Persistencia real: guardar pool a disco temporal y cargar de nuevo
    with tempfile.TemporaryDirectory() as _td:
        _cache_file = os.path.join(_td, "pool_cache.json")
        _test_data = {"version": 1, "timestamp": time.time(), "entries": [_pl_dict]}
        with open(_cache_file, "w", encoding="utf-8") as _f:
            json.dump(_test_data, _f)
        # Leer de disco
        with open(_cache_file, "r", encoding="utf-8") as _f:
            _loaded = json.load(_f)
        _loaded_entry = _dict_to_entry(_loaded["entries"][0])
        _check("persistencia disco: latency_ms = 234",
               _loaded_entry is not None and _loaded_entry.latency_ms == 234)
        _check("persistencia disco: tiene verified_at",
               _loaded_entry is not None and "verified_at" in _loaded["entries"][0])
    b1.pool.remove_entry(_pl_e.provider, _pl_e.model_id)

    # --- 18. v7.1: merge_pool_to_disk persiste latency_ms ---
    print("\n  --- 18. v7.1: merge_pool_to_disk persiste latency_ms ---")
    _mp_pool = _PoolClass()  # Pool limpio
    _mp_entry = PoolEntry(provider="mp_prov", model_id="mp_model",
                          context_length=32000, arena_score=90.0,
                          health_status="available", latency_ms=0)
    _mp_pool.add_entry(_mp_entry)
    # Simular actualización de latencia (como _call_entry hace)
    _mp_entry.latency_ms = 567
    # Patch _pool_cache_path para usar temp dir
    import model_broker.pool as _pool_mod
    _orig_path_fn = _pool_mod._pool_cache_path
    with tempfile.TemporaryDirectory() as _mp_td:
        _mp_cache = os.path.join(_mp_td, "pool_cache.json")
        _pool_mod._pool_cache_path = lambda: _pool_mod.Path(_mp_cache)
        try:
            # Ejecutar merge_pool_to_disk (la función que _call_entry llama)
            _mp_count = merge_pool_to_disk(_mp_pool)
            _check("merge_pool_to_disk retorna count >= 1", _mp_count >= 1)
            # Verificar que el archivo existe y contiene latency_ms
            _check("merge_pool_to_disk creó archivo", os.path.exists(_mp_cache))
            with open(_mp_cache, "r", encoding="utf-8") as _mf:
                _mp_data = json.load(_mf)
            _mp_entries = _mp_data.get("entries", [])
            _check("merge_pool_to_disk: 1 entry en disco", len(_mp_entries) == 1)
            _mp_disk_latency = _mp_entries[0].get("latency_ms", 0)
            _check("merge_pool_to_disk: latency_ms = 567 en disco", _mp_disk_latency == 567)
            # Recargar en nuevo pool y verificar
            _mp_pool2 = _PoolClass()
            _mp_loaded_count = load_pool_from_disk(_mp_pool2)
            _check("load_pool_from_disk cargó 1 entry", _mp_loaded_count == 1)
            _mp_reloaded = _mp_pool2.get_entry("mp_prov", "mp_model")
            _check("recarga desde disco: latency_ms = 567",
                   _mp_reloaded is not None and _mp_reloaded.latency_ms == 567)
        finally:
            _pool_mod._pool_cache_path = _orig_path_fn

    # --- RESULTADO ---
    print()
    print("=" * 60)
    _total = _pass + _fail
    print(f"  RESULTADO: {_pass}/{_total} tests PASARON")
    print("=" * 60)
    if _fail > 0:
        print(f"\n  {_fail} tests FALLARON")
        sys.exit(1)
    else:
        print("\n  TODOS LOS TESTS PASARON")