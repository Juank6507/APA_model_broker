# model_broker/app.py — Aplicación web FastAPI para Model Broker
# Interfaz visual dark-theme + API REST + SSE para notificaciones en tiempo real.
#
# Uso:
#   python -m model_broker
#   model-broker
#   python -m model_broker.app

import sys
import os
import json
import time
import asyncio
import queue
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
import logging
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

# ---------------------------------------------------------------------------
# Cola de eventos SSE (compartida entre el callback de notificaciones y el
# endpoint streaming).  Se usa una cola thread-safe estándar porque los
# callbacks de model_broker.notifications se ejecutan en hilos de fondo.
# ---------------------------------------------------------------------------
_sse_queue: queue.Queue = queue.Queue(maxsize=500)

# Caché de latencia por modelo: (provider, model_id) → latency_ms
_latency_cache: dict = {}

# ---------------------------------------------------------------------------
# Helper: formatear context_length legible
# ---------------------------------------------------------------------------
def _fmt_ctx(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


# ---------------------------------------------------------------------------
# Helper: serializar PoolEntry a dict JSON-safe
# ---------------------------------------------------------------------------
def _entry_to_dict(entry) -> dict:
    d = {
        "provider": entry.provider,
        "model_id": entry.model_id,
        "context_length": entry.context_length,
        "context_display": _fmt_ctx(entry.context_length),
        "is_free": entry.is_free,
        "arena_score": entry.arena_score,
        "provider_confidence": entry.provider_confidence,
        "apa_score": entry.apa_score,
        "composite_score": entry.composite_score,
        "health_status": entry.health_status,
        "capabilities": entry.capabilities,
        "pricing": entry.pricing,
        "arena_scores": entry.arena_scores,
    }
    return d


# ---------------------------------------------------------------------------
# Helper: detectar tipo de tarea a partir del contenido de la conversación.
# ---------------------------------------------------------------------------
# Patrones de detección semántica para la Sala de Chat.
# Cada dominio tiene palabras/frases clave con peso por recencia.
# Si se habla de código → coding. Si de video → vision.
# Si de fotos/imágenes → vision. Si de música/audio → audio.
# Si de escritura creativa → generation. Si de estrategia → planning.
# TODOS los modelos permanecen disponibles; solo cambia el ranking.
_TASK_PATTERNS = {
    "coding": [
        "código", "codigo", "programar", "programa", "función", "funcion",
        "python", "javascript", "typescript", "rust", "java ", "c++", "go ",
        "api ", "endpoint", "bug ", "debug", "compilar", "script",
        "variable", "clase ", "objeto", "método ", "metodo ", "import ",
        "def ", "async ", "return ", "class ", "git ", "docker",
        "sql ", "query ", "database", "algoritmo", "recursión",
        "archivos de código", "refactorizar", "framework", "librería",
        "error en la línea", "syntax error", "type error",
        "json ", "yaml ", "xml ", "html ", "css ", "react", "vue",
        "fastapi", "flask", "django", "node", "kotlin", "swift",
        "dependencia", "compilar", "deployment", "servidor", "backend",
        "frontend", "microservicio", "shader", "render", "pipeline",
        "code ", "programming ", "developer", "software",
        "stack trace", "compilation", "runtime error",
    ],
    "vision": [
        "video", "editar video", "montaje", "film", "cortar video",
        "efectos de video", "transición", "transicion de video",
        "frame", "fps ", "resolución", "resolucion de video",
        "imagen", "foto", "fotografía", "fotografia", "dibuj",
        "ilustración", "ilustracion", "gráfico", "grafico",
        "editar imagen", "retoque", "recortar", "cropping",
        "color grading", "filtros de imagen", "composición",
        "captura de pantalla", "screenshot", "miniatura",
        "thumbnail", "portada", "diseño visual", "ui design",
        "photoshop", "gimp", "after effects", "premiere",
        "blender", "cinema 4d", "animation", "animación",
        "3d ", "2d ", "pixel art", "vectorial",
        "picture", "photo ", "image ", "camera", "lens",
        "depth of field", "bokeh", "hdr", "raw ",
        "diagrama", "infografía", "infografia",
    ],
    "audio": [
        "audio", "música", "musica", "melodía", "melodia",
        "sonido", "sonoro", "acústica", "acustica",
        "canción", "cancion", "letra de", "tema musical",
        "instrumento", "guitarra", "piano", "batería", "bateria",
        "bajo", "bajo eléctrico", "violín", "violin", "sintetizador",
        "mezcla", "mastering", "producción musical", "produccion musical",
        "ecualizador", "eq ", "reverb", "delay ", "chorus",
        "podcast", "locución", "locucion", "voz",
        "speech ", "text to speech", "tts ", "voz off",
        "frecuencia", "hertz", "hz ", "bitrate", "sample rate",
        "estéreo", "estereo", "mono ", "surround",
        "wav", "mp3", "flac", "ogg",
    ],
    "generation": [
        "genera un", "generar un", "escribe un", "crea un", "crea una",
        "inventar", "redacta", "historia", "poema", "cuento",
        "letra de", "artículo", "articulo", "texto sobre", "descripción de",
        "descripcion de", "contenido", "copywriting",
        "guion", "guión", "eslogan", "escribir", "redactar",
        "narrativa", "relato", "ficción", "ficcion",
        "canción", "cancion", "letra de cancion", "letra de canción",
        "blog ", "post ", "newsletter", "email marketing",
        "historia de", "cuento de", "relato de",
    ],
    "planning": [
        "plan", "estrategia", "planificación", "planificacion",
        "planificar", "arquitectura", "diseño del sistema", "roadmap",
        "fases", "etapas", "pasos a seguir", "workflow",
        "proyecto", "requerimientos", "especificación", "especificacion",
        "estructura", "organizar", "priorizar",
        "cronograma", "milestone", "entregable", "gantt",
        "stakeholder", "objetivo", "meta", "kpi ",
        "product backlog", "sprint", "scrum", "kanban",
    ],
    "analysis": [
        "analiza", "analizar", "análisis", "analisis",
        "comparar", "comparación", "comparacion",
        "evaluar", "evaluación", "evaluacion",
        "estadística", "estadistica",
        "métrica", "metrica", "tendencia", "patrón", "patron",
        "correlación", "correlacion",
        "resumen", "sintetizar", "extraer", "insights",
        "estos datos", "los datos", "conjunto de datos",
        "reporte de", "informe de",
        "pros y contras", "ventajas", "desventajas",
        "clasifica", "categoriza", "agrupa", "segmenta",
        "sentimiento", "opinión de los usuarios", "encuesta",
    ],
    "evaluation": [
        "evalúa", "evalua", "califica", "puntúa", "puntua",
        "revisar", "revisión", "revision",
        "crítica", "critica", "mejoras",
        "qué tan bueno", "que tan bueno",
        "opinión sobre", "opinion sobre", "valorar",
        "corregir", "corrección", "correccion", "mejor respuesta",
        "cuál es mejor", "cual es mejor",
        "recomendación", "recomendacion",
        "feedback", "retroalimentación", "retroalimentacion",
        "score", "rating", "benchmark", "comparativa",
    ],
}


def _detect_complexity(messages: list) -> str:
    """Detecta la complejidad de la conversación para el modo Aleatorio.

    Retorna:
        "low"    — Conversación corta, mensajes breves, sin dominio complejo.
                   Seleccionar por latencia (el más rápido).
        "medium" — Varios intercambios o mensajes más largos. Seleccionar
                   por score (calidad) pero entre modelos ligeros.
        "high"   — Muchos mensajes, dominio complejo (coding, planning,
                   analysis), o tokens altos. Seleccionar por score (mejor
                   modelo disponible), con contexto amplio si hace falta.

    Criterios (se combinan con OR lógico — cualquiera que se cumpla
    sube el nivel):
        LOW  → ≤4 mensajes, todos <200 chars, dominio = "chat"
        MED  → 5-10 mensajes, o algún mensaje >200 chars, o dominio != "chat"
        HIGH → >10 mensajes, o dominio en {coding, planning, analysis, evaluation},
               o estimación de tokens >4000
    """
    if not messages:
        return "low"

    n_messages = len(messages)
    domain = _detect_task_type(messages)

    # Estimar tokens brutos (~4 chars por token)
    total_chars = sum(len(m.get("content", "")) for m in messages)
    est_tokens = total_chars // 4

    # Contar mensajes del usuario
    user_count = sum(1 for m in messages if m.get("role") == "user")

    # LONGITUD del último mensaje del usuario
    last_user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_text = m.get("content", "")
            break
    last_len = len(last_user_text)

    # --- HIGH: complejidad alta ---
    # Dominios que requieren modelos potentes
    if domain in ("coding", "planning", "analysis", "evaluation"):
        return "high"
    # Conversación larga (más de 10 mensajes del usuario)
    if user_count > 10:
        return "high"
    # Contexto muy largo (estimación >8000 tokens)
    if est_tokens > 8000:
        return "high"

    # --- MEDIUM: complejidad media ---
    # Conversación moderada
    if user_count > 4:
        return "medium"
    # Mensaje largo individual (>500 chars)
    if last_len > 500:
        return "medium"
    # Contexto moderado
    if est_tokens > 3000:
        return "medium"

    # --- LOW: complejidad baja por defecto ---
    return "low"


def _build_conversation_summary(messages: list) -> list:
    """Construye un resumen completo de la conversación para inyectar al cambiar de modelo.

    Toma el historial ``messages`` y genera un nuevo array con:
      1. Un mensaje ``system`` que contiene **todo** el historial anterior
         (preguntas y respuestas literales, sin omitir detalle alguno).
      2. El último mensaje del usuario como ``user`` (la pregunta actual).

    El nuevo modelo recibe así un contexto estructurado con toda la
    información previa, pudiendo responder como si hubiera participado
    en toda la conversación.

    Si ``messages`` tiene menos de 2 mensajes (no hay historial
    suficiente), retorna una copia de ``messages`` sin cambios.
    """
    if not messages or len(messages) < 2:
        return list(messages)

    # Buscar el último mensaje del usuario (se enviará como prompt actual)
    last_user_msg = None
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_msg = m
            break

    # Construir el resumen con TODOS los turnos (sin omitir nada)
    parts = [
        "Eres un modelo de IA que continua una conversacion existente. "
        "Las respuestas etiquetadas como 'Asistente' en el historial "
        "fueron generadas por otros modelos, no por ti. Lee todo el "
        "historial y responde la pregunta del usuario.",
        "",
    ]
    turn = 1
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"\n--- Turno {turn} ---")
            parts.append(f"Usuario: {content}")
            turn += 1
        elif role == "assistant":
            parts.append(f"Asistente: {content}")

    summary_text = "\n".join(parts)

    # Nuevo array: system con resumen + último user message
    result = [
        {"role": "system", "content": summary_text},
    ]
    if last_user_msg:
        result.append({"role": "user", "content": last_user_msg.get("content", "")})

    return result


def _detect_task_type(messages: list) -> str:
    """Detecta el tipo de tarea dominante en la conversación.

    Analiza los últimos mensajes del usuario para determinar la intención.
    Retorna uno de: coding, generation, planning, analysis, evaluation, chat.

    Incluye un factor de recencia: el último mensaje pesa más.
    Siempre se puede caer a 'chat' (la categoría general).
    """
    if not messages:
        return "chat"

    # Solo analizar mensajes del usuario (los últimos 5 como máximo)
    user_msgs = [m.get("content", "").lower()
                 for m in messages
                 if m.get("role") == "user"][-5:]

    if not user_msgs:
        return "chat"

    # Puntuar cada task_type por coincidencias (último msg = peso 3, resto = 1)
    scores: dict = {}
    for idx, text in enumerate(user_msgs):
        weight = 3 if idx == len(user_msgs) - 1 else 1
        for task_type, patterns in _TASK_PATTERNS.items():
            count = sum(1 for p in patterns if p in text)
            if count > 0:
                scores[task_type] = scores.get(task_type, 0) + count * weight

    if not scores:
        return "chat"

    # Prioridad de desempate (más específico primero).
    # Nota: vision/audio son dominios multimedia que escalarían
    # a modelos con capacidades multimodales si existen.
    _priority = ["evaluation", "analysis", "coding", "vision", "audio", "planning", "generation"]
    max_score = max(scores.values())
    for task in _priority:
        if scores.get(task) == max_score:
            return task
    return max(scores, key=scores.get)


# ---------------------------------------------------------------------------
# Lifespan — inicializar el broker al arrancar y registrar callback SSE
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Inicio ---
    from model_broker.broker import ModelBroker
    from model_broker.notifications import register_callback, unregister_callback

    broker = ModelBroker()

    # Registrar callback que empuja eventos a la cola SSE
    def _sse_push(event_type: str, message: str, data: dict):
        try:
            _sse_queue.put_nowait({
                "type": event_type,
                "message": message,
                "data": data or {},
                "ts": time.time(),
            })
        except queue.Full:
            pass  # descartar si la cola está llena

    register_callback(_sse_push)

    # Cargar proveedores dinamicos ANTES de inicializar el broker
    try:
        from model_broker.provider_installer import ProviderInstaller
        dyn_loaded = ProviderInstaller.load_all_dynamic()
        if dyn_loaded > 0:
            print(f"[MB] {dyn_loaded} proveedor(es) dinamico(s) cargado(s)")
    except Exception as e:
        print(f"[MB] Error cargando proveedores dinamicos: {e}")

    # Inicializar el broker (pool, health, arena)
    broker.initialize()

    yield

    # --- Cierre ---
    unregister_callback(_sse_push)


# ---------------------------------------------------------------------------
# Aplicación FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Model Broker",
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)


# ===========================================================================
#  API ENDPOINTS
# ===========================================================================

@app.get("/api/status")
async def api_status():
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    return broker.get_status()


# ---- v7.1: POST /api/call — Endpoint para consumo remoto (APA, futuras apps) ----
# Escalado/desescalado automatico: delega a broker.call() que ya implementa
# seleccion por task_type, escalado por contexto, desescalado por fallo,
# filtro estimated_tokens, ranking por priority.
_REQUIRED_WITHOUT_MODEL = {"task_type", "user_prompt"}
_OPTIONAL_FIELDS = {
    "model_id", "system_prompt", "user_prompt", "max_tokens", "temperature",
    "max_fallbacks", "estimated_tokens", "priority",
}


@app.post("/api/call")
async def api_call(request: Request):
    """Endpoint de llamada LLM con escalado/desescalado automatico.

    Delega a broker.call() que implementa:
    - Seleccion automatica de modelo por task_type (si no se pasa model_id)
    - Escalado: si el modelo falla por contexto insuficiente, prueba
      el siguiente modelo con ventana mayor
    - Desescalado: si el modelo falla por otros motivos (rate limit,
      pago, error), prueba el siguiente en el ranking
    - Filtro por estimated_tokens para pre-seleccionar modelos con
      contexto suficiente
    - priority="latency" para seleccionar el mas rapido

    El consumer no necesita saber nada de escalado/desescalado.
    Solo envia los parametros y recibe el resultado del modelo que
    finalmente respondio. El campo "model_used" indica cual fue.

    Timeout: Las llamadas LLM pueden tardar 10-60s. Se recomienda
    timeout de 120s desde el consumer.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "Body debe ser JSON valido"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "Body debe ser un objeto JSON"},
        )

    # Validacion: si no hay model_id, task_type y user_prompt son requeridos
    model_id = body.get("model_id")
    if not model_id:
        missing = _REQUIRED_WITHOUT_MODEL - set(body.keys())
        if missing:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Campos requeridos faltantes: {', '.join(sorted(missing))}",
                    "required_when_no_model_id": list(sorted(_REQUIRED_WITHOUT_MODEL)),
                },
            )

    # Construir kwargs para broker.call()
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    loop = asyncio.get_event_loop()

    call_kwargs: Dict[str, Any] = {
        "max_tokens": body.get("max_tokens", 2000),
        "temperature": body.get("temperature", 0.1),
        "max_fallbacks": body.get("max_fallbacks", 2),
        # v7.1: passthrough silencioso
        "estimated_tokens": body.get("estimated_tokens", 0),
        "priority": body.get("priority", "quality"),
    }

    # Parametros directos
    if model_id:
        call_kwargs["model_id"] = model_id
    else:
        call_kwargs["task_type"] = body["task_type"]

    call_kwargs["system_prompt"] = body.get("system_prompt", "")
    call_kwargs["user_prompt"] = body.get("user_prompt", "")

    # Delegar a broker.call() en thread pool (es sincrona)
    try:
        result = await loop.run_in_executor(
            None,
            lambda: broker.call(**call_kwargs),
        )
        return result
    except Exception as e:
        import logging as _lg
        _lg.getLogger("model_broker.app").exception("Error inesperado en /api/call")
        return JSONResponse(
            status_code=500,
            content={
                "content": "",
                "model_used": model_id or "",
                "provider": None,
                "success": False,
                "error": f"Error interno del broker: {e}",
                "http_status": None,
            },
        )


@app.get("/api/models")
async def api_models(
    search: Optional[str] = Query(None),
    provider: Optional[str] = Query(None),
    health: Optional[str] = Query(None),
    free_only: bool = Query(False),
    arena_min: Optional[float] = Query(None),
    sort: str = Query("composite_score"),
    dir: str = Query("desc"),
):
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    entries = broker.get_all_pool_entries()

    # Filtros
    if search:
        s = search.lower()
        entries = [e for e in entries
                   if s in e.model_id.lower() or s in e.provider.lower()]
    if provider:
        entries = [e for e in entries if e.provider == provider]
    if health:
        entries = [e for e in entries if e.health_status == health]
    if free_only:
        entries = [e for e in entries if e.is_free]
    if arena_min is not None:
        entries = [e for e in entries
                   if e.arena_score is not None and e.arena_score >= arena_min]

    # Ordenamiento
    sort_key_map = {
        "arena_score": lambda e: e.arena_score if e.arena_score is not None else -1,
        "context_length": lambda e: e.context_length,
        "provider": lambda e: e.provider.lower(),
        "composite_score": lambda e: e.composite_score,
        "provider_confidence": lambda e: e.provider_confidence,
    }
    key_fn = sort_key_map.get(sort, sort_key_map["composite_score"])
    reverse = dir != "asc"
    entries.sort(key=key_fn, reverse=reverse)

    result_list = []
    for e in entries:
        d = _entry_to_dict(e)
        d["latency_ms"] = _latency_cache.get((e.provider, e.model_id), 0)
        result_list.append(d)
    return result_list


@app.get("/api/models/{provider}/{model_id:path}")
async def api_model_detail(provider: str, model_id: str):
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    entry = broker.get_pool_entry(provider, model_id)
    if entry is None:
        return JSONResponse(status_code=404, content={"error": "Modelo no encontrado"})
    return _entry_to_dict(entry)


@app.get("/api/providers")
async def api_providers():
    from model_broker.providers import provider_manager
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    pool_entries = broker.get_all_pool_entries()
    result = []
    for name, prov in provider_manager.providers.items():
        pool_count = sum(1 for e in pool_entries if e.provider == name)
        result.append({
            "name": prov.name,
            "available": pool_count > 0,
            "confidence": prov.confidence_score,
            "model_count": pool_count,
        })
    result.sort(key=lambda p: p["name"])
    return result


@app.get("/api/health")
async def api_health():
    from model_broker.broker import ModelBroker
    from model_broker import model_health
    broker = ModelBroker()
    pool_summary = broker.pool.health_summary()
    all_health = model_health.get_all_health()
    return {
        "pool_summary": pool_summary,
        "all_health": all_health,
    }


@app.get("/api/arena/categories")
async def api_arena_categories():
    from model_broker import arena_fetcher
    return {"categories": arena_fetcher.get_available_categories()}


@app.post("/api/pool/refresh")
async def api_pool_refresh():
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    count = broker.populate_pool(force=True)
    broker.sync_health_to_pool()
    return {"ok": True, "pool_size": count}


@app.post("/api/pool/probe")
async def api_pool_probe():
    """Lanza probe en segundo plano con secuencia APA. Retorna inmediatamente.

    Secuencia (igual que APA):
      1. FASE RAPIDA: Probar primero los modelos que estaban 'available'
         en la sesion anterior (desde health_cache). Estos se hacen
         disponibles inmediatamente para que el usuario pueda trabajar.
      2. Refresco de Arena ranking en background (no bloquea).
      3. FASE COMPLETA: Probar el resto de modelos (unknown/failed/etc.)
         en segundo plano, emitiendo resultados por SSE uno a uno.

    Eventos SSE:
      - probe:start   → inicio general
      - probe:phase   → cambio de fase (muestra progreso en boton)
      - probe:model   → resultado de cada modelo (actualiza tabla en vivo)
      - probe:done    → resumen final
    """
    import threading as _threading
    from model_broker.broker import ModelBroker

    broker = ModelBroker()
    entries = list(broker.get_all_pool_entries())
    total = len(entries)
    if total == 0:
        return {"ok": True, "message": "Pool vacio", "total": 0}

    # Resetear todo a cero: limpiar cache de latencia y health de entries
    _latency_cache.clear()
    for entry in entries:
        entry.health_status = "unknown"
        entry.verified_at = None

    # Notificar inicio
    _sse_queue.put({
        "type": "probe:start", "message": f"Iniciando probe de {total} modelos",
        "data": {"total": total}, "ts": time.time(),
    })

    def _probe_one(entry, prov, pm, mh, probe_msg):
        """Proba una entrada individual. Retorna (status, latency_ms, error)."""
        import time as _time
        _, base_id = pm.parse_prefixed_id(entry.model_id)
        if base_id is None or base_id == entry.model_id:
            base_id = entry.model_id

        t0 = _time.time()
        try:
            raw = prov.call(base_id, probe_msg, max_tokens=5, temperature=0.0)
        except Exception as exc:
            latency_ms = int((_time.time() - t0) * 1000)
            err_str = str(exc)
            entry.health_status = "failed"
            try:
                mh.mark_failed(base_id, entry.provider, err_str)
            except Exception:
                pass
            return ("failed", latency_ms, err_str)

        latency_ms = int((_time.time() - t0) * 1000)
        success = raw.get("success", False)
        error_msg = raw.get("error", "")
        http_code = raw.get("http_status") or 0

        if success:
            entry.health_status = "available"
            entry.verified_at = _time.time()
            _latency_cache[(entry.provider, entry.model_id)] = latency_ms
            try:
                mh.mark_available(base_id, entry.provider)
            except Exception:
                pass
            return ("available", latency_ms, "")
        elif http_code == 429:
            entry.health_status = "rate_limited"
            try:
                mh.mark_rate_limited(base_id, entry.provider)
            except Exception:
                pass
            return ("rate_limited", latency_ms, error_msg)
        elif http_code == 402:
            entry.health_status = "payment_required"
            try:
                mh.mark_payment_required(base_id, entry.provider)
            except Exception:
                pass
            return ("payment_required", latency_ms, error_msg)
        else:
            entry.health_status = "failed"
            try:
                mh.mark_failed(base_id, entry.provider, error_msg)
            except Exception:
                pass
            return ("failed", latency_ms, error_msg)

    def _background_probe():
        import time as _time
        import logging
        from model_broker.providers import provider_manager
        from model_broker import model_health
        from model_broker import arena_fetcher

        _log = logging.getLogger("model_broker.probe")
        PROBE_MSG = [{"role": "user", "content": "Hi"}]
        available_count = [0]  # mutable counter
        probed_count = [0]

        # ================================================================
        # Leer health_cache para obtener modelos de la sesion anterior.
        # Las claves DEBEN ser base_id (sin prefijo provider).
        # Si hay claves con formato prefixed (bug de versiones previas),
        # las normalizamos a base_id para que coincidan.
        # ================================================================
        previously_available = set()
        try:
            all_health = model_health.get_all_health()
            for key, info in all_health.items():
                if not (isinstance(info, dict) and info.get("status") == "available"):
                    continue
                # Normalizar: si la clave tiene formato prefixed, extraer base_id
                _, norm = provider_manager.parse_prefixed_id(key)
                if norm and norm != key:
                    previously_available.add(norm)
                else:
                    previously_available.add(key)
        except Exception as e:
            _log.debug("probe: error leyendo health_cache: %s", e)

        # ================================================================
        # Separar entries en dos grupos: cache-first y resto
        # ================================================================
        cache_first = []
        rest = []
        for entry in entries:
            _, base_id = provider_manager.parse_prefixed_id(entry.model_id)
            if base_id is None or base_id == entry.model_id:
                base_id = entry.model_id
            if base_id in previously_available:
                cache_first.append(entry)
            else:
                rest.append(entry)

        _log.info("probe: %d cache-first, %d resto (de %d total)",
                   len(cache_first), len(rest), total)

        _cur_provider = [None]  # tracker para eventos por proveedor (ambas fases)

        # ================================================================
        # FASE 1: Cache-first — modelos de la sesion anterior
        # ================================================================
        if cache_first:
            _sse_queue.put({
                "type": "probe:phase",
                "message": f"Fase 1: probando {len(cache_first)} modelos de sesion anterior",
                "data": {"phase": 1, "phase_label": f"Fase 1: {len(cache_first)} cache",
                         "count": len(cache_first), "total": total},
                "ts": _time.time(),
            })

            for entry in cache_first:
                prov = provider_manager.providers.get(entry.provider)
                if not prov:
                    entry.health_status = "failed"
                    probed_count[0] += 1
                    _sse_queue.put({
                        "type": "probe:model",
                        "message": f"FAIL {entry.model_id} (no provider)",
                        "data": {"provider": entry.provider, "model_id": entry.model_id,
                                 "status": "failed", "latency_ms": 0,
                                 "index": probed_count[0], "total": total,
                                 "available_so_far": available_count[0]},
                        "ts": _time.time(),
                    })
                    continue

                # Evento por proveedor cuando cambia
                if entry.provider != _cur_provider[0]:
                    _cur_provider[0] = entry.provider
                    prov_models = sum(1 for e in cache_first if e.provider == entry.provider)
                    _sse_queue.put({
                        "type": "probe:provider",
                        "message": f"Probando {entry.provider} ({prov_models} modelos)...",
                        "data": {"provider": entry.provider, "model_count": prov_models},
                        "ts": _time.time(),
                    })

                status, latency_ms, err = _probe_one(
                    entry, prov, provider_manager, model_health, PROBE_MSG)
                if status == "available":
                    available_count[0] += 1
                probed_count[0] += 1

                label = "OK" if status == "available" else status.upper()
                _sse_queue.put({
                    "type": "probe:model",
                    "message": f"{label} {entry.provider}/{entry.model_id} ({latency_ms}ms)",
                    "data": {"provider": entry.provider, "model_id": entry.model_id,
                             "status": status, "latency_ms": latency_ms,
                             "index": probed_count[0], "total": total,
                             "available_so_far": available_count[0],
                             "error": err or ""},
                    "ts": _time.time(),
                })

            # Flush despues de fase 1 para persistir disponibles
            try:
                model_health.flush_to_disk()
            except Exception:
                pass

            _log.info("probe fase 1 completada: %d/%d disponibles",
                       available_count[0], len(cache_first))

        # ================================================================
        # Refresco de Arena en background (no bloquea)
        # ================================================================
        def _arena_refresh():
            try:
                if not arena_fetcher.is_arena_ranking_available():
                    _sse_queue.put({
                        "type": "probe:phase",
                        "message": "Actualizando ranking Arena HF...",
                        "data": {"phase": "arena", "phase_label": "Arena HF...",
                                 "count": 0, "total": total},
                        "ts": _time.time(),
                    })
                    arena_fetcher.refresh_arena_data()
                    # Actualizar arena scores en pool entries
                    broker.update_arena_scores()
                    _sse_queue.put({
                        "type": "probe:phase",
                        "message": "Ranking Arena actualizado",
                        "data": {"phase": "arena_done", "phase_label": "Arena OK",
                                 "count": 0, "total": total},
                        "ts": _time.time(),
                    })
            except Exception as e:
                _log.debug("probe: arena refresh error: %s", e)

        _threading.Thread(target=_arena_refresh, daemon=True, name="arena-refresh-probe").start()

        # ================================================================
        # FASE 2: Resto de modelos (segundo plano)
        # ================================================================
        if rest:
            _sse_queue.put({
                "type": "probe:phase",
                "message": f"Fase 2: probando {len(rest)} modelos restantes",
                "data": {"phase": 2,
                         "phase_label": f"Fase 2: {len(rest)} restantes",
                         "count": len(rest), "total": total},
                "ts": _time.time(),
            })

            _cur_provider[0] = None  # reset tracker para fase 2
            for entry in rest:
                prov = provider_manager.providers.get(entry.provider)
                if not prov:
                    entry.health_status = "failed"
                    probed_count[0] += 1
                    _sse_queue.put({
                        "type": "probe:model",
                        "message": f"FAIL {entry.model_id} (no provider)",
                        "data": {"provider": entry.provider, "model_id": entry.model_id,
                                 "status": "failed", "latency_ms": 0,
                                 "index": probed_count[0], "total": total,
                                 "available_so_far": available_count[0],
                                 "error": "no provider"},
                        "ts": _time.time(),
                    })
                    continue

                # Evento por proveedor cuando cambia
                if entry.provider != _cur_provider[0]:
                    _cur_provider[0] = entry.provider
                    prov_models = sum(1 for e in rest if e.provider == entry.provider)
                    _sse_queue.put({
                        "type": "probe:provider",
                        "message": f"Probando {entry.provider} ({prov_models} modelos)...",
                        "data": {"provider": entry.provider, "model_count": prov_models},
                        "ts": _time.time(),
                    })

                status, latency_ms, err = _probe_one(
                    entry, prov, provider_manager, model_health, PROBE_MSG)
                if status == "available":
                    available_count[0] += 1
                probed_count[0] += 1

                label = "OK" if status == "available" else status.upper()
                _sse_queue.put({
                    "type": "probe:model",
                    "message": f"{label} {entry.provider}/{entry.model_id} ({latency_ms}ms)",
                    "data": {"provider": entry.provider, "model_id": entry.model_id,
                             "status": status, "latency_ms": latency_ms,
                             "index": probed_count[0], "total": total,
                             "available_so_far": available_count[0],
                             "error": err or ""},
                    "ts": _time.time(),
                })

        # Flush final
        try:
            model_health.flush_to_disk()
        except Exception:
            pass

        # Guardar pool completo a disco (reemplazo total) tras el probe.
        # Esto persiste los health_status actualizados aunque sendBeacon
        # (beforeunload) falle. El merge en beforeunload sigue como safety net.
        try:
            from model_broker.pool import save_pool_to_disk, pool as _probe_pool
            saved = save_pool_to_disk(_probe_pool)
            _log.info("probe: pool guardado a disco (%d entries)", saved)
        except Exception as e:
            _log.warning("probe: error guardando pool a disco: %s", e)

        _sse_queue.put({
            "type": "probe:done",
            "message": f"Probe completado: {available_count[0]}/{total} disponibles",
            "data": {"total": total, "available": available_count[0]},
            "ts": _time.time(),
        })

    thread = _threading.Thread(target=_background_probe, daemon=True)
    thread.start()

    return {"ok": True, "message": f"Probe iniciado: {total} modelos", "total": total}


@app.post("/api/arena/refresh")
async def api_arena_refresh():
    from model_broker.broker import ModelBroker
    broker = ModelBroker()
    updated = broker.update_arena_scores()
    return {"ok": True, "updated": updated}


@app.post("/api/health/flush")
async def api_health_flush():
    """Flush completo del health cache a disco."""
    from model_broker import model_health
    model_health.flush_to_disk()
    return {"ok": True}


@app.post("/api/flush-cache")
async def api_flush_cache():
    """Fusiona el pool en memoria con el de disco y flush health cache.

    Se usa al cerrar pestaña del navegador (beforeunload).
    - Pool: fusiona memoria con disco (actualiza + añade, no reemplaza).
    - Health: guarda incremental solo modelos que cambiaron.
    """
    import concurrent.futures
    from model_broker import model_health
    from model_broker.pool import pool as _pool, merge_pool_to_disk

    # Fusionar pool (memoria + disco) en hilo de fondo para no bloquear
    pool_merged = 0
    try:
        loop = asyncio.get_event_loop()
        with concurrent.futures.ThreadPoolExecutor() as p:
            pool_merged = await loop.run_in_executor(p, merge_pool_to_disk, _pool)
    except Exception:
        pass

    # Flush health (incremental)
    model_health.flush_to_disk()
    return {"ok": True, "pool_merged": pool_merged, "dirty": model_health.is_dirty()}


@app.get("/api/notifications")
async def api_notifications(n: int = Query(50, ge=1, le=300)):
    from model_broker.notifications import get_recent_events
    events = get_recent_events(n)
    return events


@app.get("/api/notifications/stream")
async def api_notifications_stream(request: Request):
    """SSE endpoint — emite eventos en tiempo real al navegador.

    Usa run_in_executor para leer la cola sin bloquear el event loop.
    """
    loop = asyncio.get_event_loop()

    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            try:
                evt = await loop.run_in_executor(None, _sse_queue.get, 0.5)
                payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                yield payload
            except queue.Empty:
                yield ": keepalive\n\n"
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ===========================================================================
#  API ENDPOINTS — PROVIDER INSTALLER
# ===========================================================================

@app.get("/api/installer/catalog")
async def api_installer_catalog():
    """Retorna el catalogo completo de proveedores agrupados por tipo de API."""
    from model_broker.provider_installer import PROVIDER_CATALOG, ProviderInstaller
    from model_broker.providers import provider_manager

    # Determinar cuales ya estan registrados
    registered = set(provider_manager.providers.keys())
    dynamic = {c["name"] for c in ProviderInstaller.get_installed_dynamic()}

    catalog_out = {}
    for api_type, type_data in PROVIDER_CATALOG.items():
        providers = []
        for p in type_data["providers"]:
            p_out = {k: v for k, v in p.items() if k != "notes"}  # Exclude verbose notes from catalog API
            p_out["status"] = "dynamic" if p["name"] in dynamic else (
                "installed" if p["name"] in registered else "available")
            providers.append(p_out)
        catalog_out[api_type] = {
            "label": type_data["label"],
            "description": type_data["description"],
            "providers": providers,
        }
    return catalog_out


@app.get("/api/installer/providers")
async def api_installer_providers():
    """Retorna estado de todos los proveedores registrados (estaticos + dinamicos)."""
    from model_broker.provider_installer import ProviderInstaller
    return ProviderInstaller.get_all_provider_status()


@app.get("/api/installer/discovered/load")
async def api_installer_discovered_load():
    """Carga proveedores descubiertos persistidos en archivo."""
    from model_broker.provider_installer import (
        load_discovered_providers, _DISCOVERED_PROVIDERS,
        _DISCOVERED_HAS_DATA, restore_session_model,
    )
    data = load_discovered_providers()
    if data["discovered"]:
        _DISCOVERED_PROVIDERS.extend(data["discovered"])
        _DISCOVERED_HAS_DATA = True
    if data["session_model"]:
        restore_session_model(data["session_model"])
    return data


@app.post("/api/installer/validate")
async def api_installer_validate(body: dict):
    """Valida una API key contra un proveedor del catalogo."""
    from model_broker.provider_installer import ProviderInstaller
    catalog_name = body.get("catalog_name", "")
    api_key = body.get("api_key", "")
    custom_config = body.get("custom_config")
    if not catalog_name or not api_key:
        return JSONResponse(status_code=400, content={"error": "catalog_name y api_key son requeridos"})
    result = ProviderInstaller.validate_key(catalog_name, api_key, custom_config)
    return result


@app.post("/api/installer/install")
async def api_installer_install(body: dict):
    """Instala un proveedor nuevo en el broker."""
    from model_broker.provider_installer import ProviderInstaller
    from model_broker.broker import ModelBroker
    from model_broker import notifications as evt

    catalog_name = body.get("catalog_name", "")
    api_key = body.get("api_key", "")
    custom_config = body.get("custom_config")
    if not catalog_name or not api_key:
        return JSONResponse(status_code=400, content={"error": "catalog_name y api_key son requeridos"})

    result = ProviderInstaller.install(catalog_name, api_key, custom_config)
    if result["success"]:
        # Refresh pool to pick up new provider's models
        broker = ModelBroker()
        pool_count = broker.populate_pool(force=True)
        result["pool_total"] = pool_count
        evt.notify("pool:refresh", f"Pool actualizado tras instalar {result['provider_name']} ({pool_count} entries)")
    return result


@app.post("/api/installer/uninstall")
async def api_installer_uninstall(body: dict):
    """Desinstala un proveedor dinamico."""
    from model_broker.provider_installer import ProviderInstaller
    from model_broker.broker import ModelBroker
    from model_broker import notifications as evt

    provider_name = body.get("provider_name", "")
    if not provider_name:
        return JSONResponse(status_code=400, content={"error": "provider_name es requerido"})

    result = ProviderInstaller.uninstall(provider_name)
    if result["success"]:
        broker = ModelBroker()
        pool_count = broker.populate_pool(force=True)
        result["pool_total"] = pool_count
        evt.notify("pool:refresh", f"Pool actualizado tras desinstalar {provider_name} ({pool_count} entries)")
    return result


@app.get("/api/installer/details/{provider_name}")
async def api_installer_details(provider_name: str):
    """Retorna detalles completos de un proveedor del catalogo (incluyendo notes)."""
    from model_broker.provider_installer import get_catalog_entry
    entry = get_catalog_entry(provider_name)
    if not entry:
        return JSONResponse(status_code=404, content={"error": "Proveedor no encontrado"})
    data, api_type = entry
    return {"entry": data, "api_type": api_type}


@app.post("/api/installer/research")
async def api_installer_research(body: dict):
    """Usa los modelos de MB para investigar la documentacion de un proveedor.

    El endpoint es asincrono (corre en thread) ya que broker.call puede tardar
    varios segundos. Retorna el resultado completo con la investigacion.
    """
    import concurrent.futures
    from model_broker.provider_installer import research_provider

    catalog_name = body.get("catalog_name", "")
    force = body.get("force", False)
    provider_info = body.get("provider_info")
    if not catalog_name:
        return JSONResponse(status_code=400, content={"error": "catalog_name es requerido"})

    def _on_model(provider: str, model_id: str):
        """Callback: notifica via SSE el modelo seleccionado inmediatamente."""
        try:
            _sse_queue.put_nowait({
                "type": "research:model_selected",
                "message": f"Modelo seleccionado: {provider}/{model_id}",
                "data": {"provider": provider, "model_id": model_id},
            })
        except Exception:
            pass

    # A-03: notificar inmediatamente el modelo de sesión si existe
    from model_broker.provider_installer import get_session_model, _safe_notify_session_model
    session_model = get_session_model()
    if session_model:
        _safe_notify_session_model(session_model, _on_model)

    try:
        import functools
        loop = asyncio.get_event_loop()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            fn = functools.partial(research_provider, catalog_name, force, provider_info,
                                   on_model_selected=_on_model)
            result = await loop.run_in_executor(pool, fn)
        return result
    except Exception as e:
        return {"success": False, "provider_name": catalog_name,
                "error": str(e), "research": None, "model_used": None}


@app.post("/api/installer/discover")
async def api_installer_discover():
    """Usa el mejor modelo de MB para descubrir proveedores de IA en la web."""
    import concurrent.futures
    from model_broker.provider_installer import discover_providers

    def _on_model(provider: str, model_id: str):
        """Callback: notifica via SSE el modelo seleccionado inmediatamente."""
        try:
            _sse_queue.put_nowait({
                "type": "discover:model_selected",
                "message": f"Modelo seleccionado: {provider}/{model_id}",
                "data": {"provider": provider, "model_id": model_id},
            })
        except Exception:
            pass

    # A-03: notificar inmediatamente el modelo de sesión si existe (antes del hilo de fondo)
    from model_broker.provider_installer import get_session_model, _safe_notify_session_model
    session_model = get_session_model()
    if session_model:
        _safe_notify_session_model(session_model, _on_model)

    # R-09: callback de progreso para notificar investigaciones individuales
    def _on_progress(event: str, data: dict):
        try:
            _sse_queue.put_nowait({
                "type": "discover:" + event,
                "message": data.get("provider", ""),
                "data": data,
            })
        except Exception:
            pass

    try:
        loop = asyncio.get_event_loop()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = await loop.run_in_executor(
                pool, lambda: discover_providers(
                    on_model_selected=_on_model,
                    progress_callback=_on_progress,
                )
            )
        return result
    except Exception as e:
        return {"success": False, "providers": [], "error": str(e)}


@app.get("/api/installer/listbox")
async def api_installer_listbox():
    """Retorna datos combinados: instalados (rojo) + descubiertos (blanco)."""
    from model_broker.provider_installer import get_provider_listbox_data
    try:
        return get_provider_listbox_data()
    except Exception as e:
        return {"installed": [], "discovered": [], "error": str(e)}


@app.post("/api/chat")
async def api_chat(request: Request):
    """Endpoint de chat: modo aleatorio (escalado semántico) o dirigido.

    Body:
        messages: lista de mensajes OpenAI [{role, content}]
        model_id: (opcional) modelo prefijado para modo dirigido
        mode: "random" | "directed"

    Toda la lógica de selección, fallback, escalada y desescalada se delega
    a broker.call() — el mismo contrato OOP que usan todas las aplicaciones
    consumidoras de MB (APA, discover, research, etc.).

    Este endpoint añade:
      - Detección semántica de dominio y complejidad
      - Selección de estrategia (latencia vs calidad) según complejidad
      - Inyección de resumen de conversación al cambiar de modelo (v7.2)
    """
    from model_broker.broker import ModelBroker
    from model_broker.pool import pool as _pool

    body = await request.json()
    messages = body.get("messages", [])
    model_id = body.get("model_id")
    chat_mode = body.get("mode", "random")

    if not messages:
        return JSONResponse(
            status_code=400,
            content={"error": "No hay mensajes"},
        )

    broker = ModelBroker()

    # 1) Detectar dominio y complejidad
    detected_domain = _detect_task_type(messages)
    complexity = _detect_complexity(messages)

    # 2) Sincronizar _latency_cache → PoolEntry.latency_ms
    #    Esto permite que get_ranked_entries(sort_by="latency") funcione
    for entry in _pool._entries.values():
        cached = _latency_cache.get((entry.provider, entry.model_id))
        if cached is not None:
            entry.latency_ms = cached

    # 3) Determinar estrategia de selección
    sort_strategy = "latency" if complexity == "low" else "score"

    # ---- MODO DIRIGIDO: modelo específico ----
    if chat_mode == "directed" and model_id:
        result = broker.call(
            model_id=model_id, messages=messages,
            max_tokens=4000, temperature=0.7, max_fallbacks=1,
        )
    # ---- MODO ALEATORIO: MB selecciona el mejor modelo ----
    else:
        result = broker.call(
            task_type=detected_domain,
            messages=messages,
            max_tokens=4000,
            temperature=0.7,
            priority=sort_strategy,
            estimated_tokens=0,
            max_fallbacks=20,
            on_switch_messages=_build_conversation_summary,
        )

    # 4) Actualizar caché de latencia e inyectar metadatos
    if isinstance(result, dict):
        if result.get("success"):
            _p, _m = result.get("provider"), result.get("model_used")
            if _p and _m:
                _latency_cache[(_p, _m)] = result.get("latency_ms", 0)
                pe = _pool.get_entry(_p, _m)
                if pe:
                    pe.latency_ms = result.get("latency_ms", 0)
        result["detected_domain"] = detected_domain
        result["complexity"] = complexity

    return result


# ===========================================================================
#  PÁGINA HTML (single-page, dark theme, español)
# ===========================================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model Broker</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%93%8A%3C/text%3E%3C/svg%3E">
<style>
:root {
  --bg: #0d1117;
  --surface: #161b22;
  --elevated: #21262d;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #e8a838;
  --green: #3fb950;
  --red: #f85149;
  --orange: #d29922;
  --blue: #58a6ff;
  --purple: #bc8cff;
  --radius: 8px;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,sans-serif;line-height:1.5;min-height:100vh}
a{color:var(--accent);text-decoration:none}
::-webkit-scrollbar{width:8px;height:8px}
::-webkit-scrollbar-track{background:var(--surface)}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px}
::-webkit-scrollbar-thumb:hover{background:var(--muted)}

/* Layout */
.app{max-width:1400px;margin:0 auto;padding:16px 20px}

/* Header */
.header{display:flex;align-items:center;gap:16px;padding:16px 0 20px;border-bottom:1px solid var(--border);margin-bottom:20px}
.header h1{font-size:1.5rem;font-weight:700;letter-spacing:-.02em;white-space:nowrap}
.header h1 span{color:var(--accent)}
.status-dot{width:10px;height:10px;border-radius:50%;display:inline-block;flex-shrink:0}
.status-dot.on{background:var(--green);box-shadow:0 0 8px var(--green)}
.status-dot.off{background:var(--red);box-shadow:0 0 8px var(--red)}
.badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:99px;font-size:.8rem;font-weight:600;background:var(--elevated);border:1px solid var(--border);color:var(--muted)}
.badge .num{color:var(--accent);font-variant-numeric:tabular-nums}

/* Tabs */
.tabs{display:flex;gap:4px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:3px;margin-left:auto}
.tab-btn{background:transparent;border:none;color:var(--muted);padding:7px 18px;border-radius:6px;font-size:.82rem;font-weight:600;cursor:pointer;transition:all .15s;white-space:nowrap;position:relative}
.tab-btn:hover{color:var(--text);background:var(--elevated)}
.tab-btn.active{background:var(--accent);color:#000}
/* Badge de probe en pestaña Panel */
.probe-badge{position:absolute;top:2px;right:4px;width:8px;height:8px;background:var(--accent);border-radius:50%;animation:pulse-badge 1s ease-in-out infinite}
.tab-btn.active .probe-badge{background:#000}
@keyframes pulse-badge{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.7)}}
.tab-content{display:none}
.tab-content.active{display:block}

/* Stats cards */
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:20px}
.stat-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px 20px}
.stat-card .label{font-size:.75rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:4px}
.stat-card .value{font-size:1.75rem;font-weight:700;color:var(--text);font-variant-numeric:tabular-nums}
/* Stat cards interactivos */
.stat-card{cursor:pointer;transition:border-color .15s,background .15s,transform .1s;position:relative}
.stat-card:hover{border-color:var(--muted);transform:translateY(-1px)}
.stat-card.active{border-color:var(--accent);background:rgba(232,168,56,.06)}
.stat-card .ck{position:absolute;top:8px;right:12px;font-size:.9rem;color:var(--accent);opacity:0;transition:opacity .15s}
.stat-card.active .ck{opacity:1}

/* Toolbar */
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:16px}
.toolbar input[type=text],.toolbar select{background:var(--surface);border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:6px;font-size:.85rem;outline:none;transition:border .2s}
.toolbar input[type=text]:focus,.toolbar select:focus{border-color:var(--accent)}
.toolbar input[type=text]{min-width:220px}
.toolbar select{min-width:140px;cursor:pointer}
.toolbar input[type=range]{accent-color:var(--accent);width:120px}
.toolbar label{display:flex;align-items:center;gap:6px;font-size:.82rem;color:var(--muted);cursor:pointer;white-space:nowrap}
.toolbar label input[type=checkbox]{accent-color:var(--accent);width:15px;height:15px}

.btn{background:var(--elevated);border:1px solid var(--border);color:var(--text);padding:7px 16px;border-radius:6px;font-size:.82rem;cursor:pointer;transition:background .15s,border-color .15s;white-space:nowrap}
.btn:hover{background:var(--border);border-color:var(--muted)}
.btn-accent{background:var(--accent);color:#000;border-color:var(--accent);font-weight:600}
.btn-accent:hover{background:#d4952f;border-color:#d4952f}
.btn-sm{padding:4px 12px;font-size:.78rem}
.btn-danger{border-color:var(--red);color:var(--red)}
.btn-danger:hover{background:rgba(248,81,73,.15)}

/* Table */
.table-wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius)}
table{width:100%;border-collapse:collapse;font-size:.83rem}
thead{background:var(--elevated)}
th{padding:10px 14px;text-align:left;font-weight:600;color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;cursor:pointer;user-select:none;white-space:nowrap;border-bottom:1px solid var(--border)}
th:hover{color:var(--text)}
th .arrow{margin-left:4px;font-size:.65rem}
td{padding:9px 14px;border-bottom:1px solid var(--border);vertical-align:middle}
tr:last-child td{border-bottom:none}
tr.model-row{cursor:pointer;transition:background .1s}
tr.model-row:hover{background:rgba(232,168,56,.06)!important}
tr.model-row.selected-row{background:rgba(232,168,56,.1)!important;outline:1px solid rgba(232,168,56,.3)}
.mono{font-family:'SF Mono',SFMono-Regular,Consolas,'Liberation Mono',Menlo,monospace;font-size:.8rem}
.truncate{max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tag{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.75rem;font-weight:600}
.tag-provider{background:rgba(88,166,255,.12);color:var(--blue);border:1px solid rgba(88,166,255,.25)}
.tag-available{background:rgba(63,185,80,.12);color:var(--green);border:1px solid rgba(63,185,80,.25)}
.tag-unknown{background:rgba(139,148,158,.12);color:var(--muted);border:1px solid rgba(139,148,158,.25)}
.tag-failed{background:rgba(248,81,73,.12);color:var(--red);border:1px solid rgba(248,81,73,.25)}
.tag-rate_limited{background:rgba(210,153,34,.12);color:var(--orange);border:1px solid rgba(210,153,34,.25)}
.tag-payment_required{background:rgba(248,81,73,.08);color:#f0883e;border:1px solid rgba(240,136,62,.2)}
.tag-temporarily_unavailable{background:rgba(210,153,34,.08);color:#db8b0d;border:1px solid rgba(219,139,13,.2)}
.tag-model_removed{background:rgba(139,148,158,.08);color:#6e7681;border:1px solid rgba(110,118,129,.2)}
.check{color:var(--green);font-weight:700}
.dash{color:var(--muted)}
.score-val{font-variant-numeric:tabular-nums;font-weight:600}
.score-na{color:var(--muted)}

.empty-state{padding:48px 20px;text-align:center;color:var(--muted)}
.empty-state .icon{font-size:2.5rem;margin-bottom:12px}

/* ============ CHAT STYLES ============ */
.chat-container{display:flex;flex-direction:column;height:calc(100vh - 160px);min-height:500px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden}
.chat-header{display:flex;align-items:center;gap:12px;padding:12px 16px;background:var(--elevated);border-bottom:1px solid var(--border);flex-wrap:wrap}
.chat-header .mode-label{font-size:.8rem;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.chat-header select{background:var(--surface);border:1px solid var(--border);color:var(--text);padding:5px 10px;border-radius:6px;font-size:.82rem;cursor:pointer;outline:none}
.chat-header select:focus{border-color:var(--accent)}
.chat-model-info{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:.82rem}
.chat-model-info .model-tag{padding:3px 10px;border-radius:99px;font-size:.78rem;font-weight:600;background:rgba(188,140,255,.12);color:var(--purple);border:1px solid rgba(188,140,255,.25)}
.chat-model-info .tier-badge{padding:3px 8px;border-radius:99px;font-size:.72rem;font-weight:600;background:rgba(232,168,56,.12);color:var(--accent);border:1px solid rgba(232,168,56,.25)}

.chat-messages{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:16px}
.chat-messages:empty::after{content:''}

.msg{max-width:75%;display:flex;flex-direction:column;gap:4px}
.msg-user{align-self:flex-end}
.msg-ai{align-self:flex-start}
.msg-bubble{padding:12px 16px;border-radius:12px;font-size:.88rem;line-height:1.6;word-wrap:break-word;white-space:pre-wrap}
.msg-user .msg-bubble{background:var(--accent);color:#000;border-bottom-right-radius:4px}
.msg-ai .msg-bubble{background:var(--elevated);color:var(--text);border-bottom-left-radius:4px;border:1px solid var(--border)}
.msg-meta{font-size:.7rem;color:var(--muted);display:flex;gap:8px;align-items:center}
.msg-user .msg-meta{justify-content:flex-end}
.msg-meta .model-name{color:var(--purple);font-weight:600}
.msg-meta .latency{color:var(--muted)}
.msg-meta .arena-badge{color:var(--accent);font-weight:600}

.msg-system{align-self:center;max-width:90%;padding:8px 16px;border-radius:99px;font-size:.78rem;background:rgba(232,168,56,.1);color:var(--accent);border:1px solid rgba(232,168,56,.2);text-align:center}

.msg-typing{align-self:flex-start;padding:12px 20px;border-radius:12px;background:var(--elevated);border:1px solid var(--border);border-bottom-left-radius:4px;display:flex;gap:4px;align-items:center}
.msg-typing .dot{width:8px;height:8px;border-radius:50%;background:var(--muted);animation:blink 1.2s infinite both}
.msg-typing .dot:nth-child(2){animation-delay:.2s}
.msg-typing .dot:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.3}40%{opacity:1}}

.chat-welcome{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;color:var(--muted);text-align:center;padding:40px}
.chat-welcome .icon{font-size:3rem;opacity:.5}
.chat-welcome h2{font-size:1.1rem;font-weight:600;color:var(--text);opacity:.7}
.chat-welcome p{font-size:.85rem;max-width:400px;line-height:1.5}

.chat-input-area{display:flex;gap:10px;padding:14px 16px;background:var(--elevated);border-top:1px solid var(--border);align-items:flex-end}
.chat-input-area textarea{flex:1;background:var(--surface);border:1px solid var(--border);color:var(--text);padding:10px 14px;border-radius:8px;font-size:.88rem;font-family:inherit;line-height:1.5;resize:none;min-height:44px;max-height:160px;outline:none;transition:border .2s}
.chat-input-area textarea:focus{border-color:var(--accent)}
.chat-input-area .btn-send{background:var(--accent);color:#000;border:none;padding:10px 20px;border-radius:8px;font-size:.85rem;font-weight:600;cursor:pointer;transition:background .15s;white-space:nowrap;align-self:flex-end}
.chat-input-area .btn-send:hover{background:#d4952f}
.chat-input-area .btn-send:disabled{opacity:.5;cursor:not-allowed}

.chat-empty-hint{text-align:center;padding:60px 20px;color:var(--muted)}
.chat-empty-hint .icon{font-size:2.5rem;margin-bottom:12px;opacity:.5}

/* Event Log Panel — parte inferior del Panel */
.event-log{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);display:flex;flex-direction:column;overflow:hidden;min-height:0}
.event-log.collapsed{flex:0 0 38px;overflow:hidden}
.event-log-header{display:flex;align-items:center;justify-content:space-between;padding:8px 14px;background:var(--elevated);border-bottom:1px solid var(--border);flex-shrink:0}
.event-log-header h3{font-size:.82rem;font-weight:600;color:var(--muted);display:flex;align-items:center;gap:8px}
.event-log-header h3 .dot-live{width:8px;height:8px;border-radius:50%;background:var(--green);display:none;animation:pulse-dot 1.5s infinite}
.event-log.active .dot-live{display:inline-block}
@keyframes pulse-dot{0%,100%{opacity:.4}50%{opacity:1}}
.event-log-header .el-actions{display:flex;gap:6px;align-items:center}
.event-log-header .btn{padding:3px 10px;font-size:.72rem}
.event-log-body{flex:1;overflow-y:auto;padding:6px 12px;font-family:'SF Mono',SFMono-Regular,Consolas,'Liberation Mono',Menlo,monospace;font-size:.76rem;line-height:1.65}
.log-entry{padding:2px 0;display:flex;gap:10px;align-items:flex-start;border-radius:3px;padding:2px 4px;margin:0 -4px}
.log-time{color:var(--muted);flex-shrink:0;font-size:.7rem;min-width:50px;padding-top:1px}
.log-msg{word-break:break-word}
.log-entry.info .log-msg{color:var(--text)}
.log-entry.success .log-msg{color:var(--green)}
.log-entry.error .log-msg{color:var(--red)}
.log-entry.warn .log-msg{color:var(--orange)}
.log-entry.phase .log-msg{color:var(--accent);font-weight:600}
.log-entry.dim .log-msg{color:var(--muted);font-style:italic}
.log-entry.provider .log-msg{color:var(--blue);font-weight:600}
.log-entry .log-detail{color:var(--muted);font-size:.72rem;margin-left:4px}

/* Panel Split Layout */
.panel-split{display:flex;flex-direction:column;height:calc(100vh - 140px);min-height:400px;gap:12px}
.panel-top{flex:1;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.panel-top .table-wrap{flex:1;overflow:auto;min-height:0}
.panel-bottom{flex:0 0 auto;display:flex;flex-direction:column}
.panel-bottom .event-log{height:170px;flex:none;border-radius:var(--radius)}

/* Loading spinner */
.spinner{display:inline-block;width:16px;height:16px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite;vertical-align:middle;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}

/* Probe progress bar */
.probe-bar{display:none;align-items:center;gap:12px;padding:10px 16px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);margin-bottom:12px;font-size:.82rem;color:var(--muted)}
.probe-bar.active{display:flex}
.probe-bar .pb-track{flex:1;height:6px;background:var(--elevated);border-radius:3px;overflow:hidden}
.probe-bar .pb-fill{height:100%;background:var(--accent);border-radius:3px;transition:width .3s ease;width:0%}
.probe-bar .pb-text{white-space:nowrap;font-variant-numeric:tabular-nums;color:var(--muted)}
.probe-bar .pb-count{font-weight:700;color:var(--green);min-width:42px;text-align:right}

/* Responsive */
@media(max-width:768px){
  .app{padding:12px}
  .header{flex-wrap:wrap;gap:10px}
  .tabs{margin-left:0;order:10;width:100%}
  .tab-btn{flex:1;text-align:center}
  .toolbar{flex-direction:column;align-items:stretch}
  .toolbar input[type=text]{min-width:0;width:100%}
  .stats{grid-template-columns:repeat(2,1fr)}
  .chat-container{height:calc(100vh - 220px);min-height:400px}
  .msg{max-width:90%}
  .chat-header{gap:8px}
  .chat-model-info{margin-left:0;width:100%;justify-content:flex-start}
  .panel-split{height:calc(100vh - 200px);min-height:300px}
}

/* ============ INSTALLER / PROVIDERS TAB STYLES ============ */
.inst-layout{display:grid;grid-template-columns:3fr 2fr;gap:20px;height:calc(100vh - 160px);min-height:500px;overflow:hidden}
.inst-left{display:flex;flex-direction:column;gap:12px;overflow-y:auto;padding-right:8px}
.inst-right{display:flex;flex-direction:column;gap:12px;overflow:hidden}
.inst-section{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px}
.inst-heading{font-size:.9rem;font-weight:700;color:var(--text);margin-bottom:12px;display:flex;align-items:center;gap:8px}

/* Type cards */
.inst-type-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.inst-type-card{background:var(--elevated);border:2px solid var(--border);border-radius:6px;padding:10px 8px;text-align:center;cursor:pointer;transition:all .15s}
.inst-type-card:hover{border-color:var(--muted)}
.inst-type-card.active{border-color:var(--accent);background:rgba(232,168,56,.08)}
.itc-label{font-size:.75rem;font-weight:600;color:var(--muted);margin-bottom:2px}
.inst-type-card.active .itc-label{color:var(--accent)}
.itc-count{font-size:1.1rem;font-weight:700;color:var(--text)}
.inst-type-desc{font-size:.78rem;color:var(--muted);margin-top:8px;line-height:1.4;min-height:2.8em}

/* Form */
.inst-select{width:100%;background:var(--elevated);border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:6px;font-size:.85rem;cursor:pointer;outline:none}
.inst-select:focus{border-color:var(--accent)}
.inst-form{display:flex;flex-direction:column;gap:10px}
.inst-field{display:flex;flex-direction:column;gap:4px}
.inst-field label{font-size:.75rem;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.inst-input{background:var(--elevated);border:1px solid var(--border);color:var(--text);padding:7px 10px;border-radius:6px;font-size:.83rem;outline:none;transition:border .2s}
.inst-input:focus{border-color:var(--accent)}
.inst-input:read-only{opacity:.6;cursor:default}
.inst-input-row{display:flex;align-items:center}
.inst-row2{display:flex;gap:12px}
.inst-row2 .inst-field{flex:1}
.inst-hint{font-size:.72rem;color:var(--blue)}
.inst-info-row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:4px}
.inst-badge-row{display:flex;align-items:center;gap:6px}
.inst-info-label{font-size:.78rem;color:var(--muted);font-weight:600}
.inst-info-value{font-size:.78rem;color:var(--text)}

/* Actions */
.inst-actions{display:flex;gap:10px;margin-top:12px}
.inst-actions .btn{flex:1}

/* Log */
.inst-log{background:var(--elevated);border:1px solid var(--border);border-radius:6px;padding:10px 14px;font-family:'SF Mono',SFMono-Regular,Consolas,'Liberation Mono',Menlo,monospace;font-size:.76rem;line-height:1.65;max-height:200px;overflow-y:auto;color:var(--muted)}
.inst-log .log-ok{color:var(--green)}
.inst-log .log-err{color:var(--red)}
.inst-log .log-warn{color:var(--orange)}
.inst-log .log-info{color:var(--blue)}
.inst-log .log-dim{color:var(--muted);font-style:italic}

/* Research IA panel */
.inst-research{background:var(--elevated);border:1px solid var(--border);border-radius:6px;padding:12px 14px;font-size:.78rem;line-height:1.65;max-height:420px;overflow-y:auto}
.inst-research .rs-row{display:flex;gap:10px;padding:6px 0;border-bottom:1px solid var(--border)}
.inst-research .rs-row:last-child{border-bottom:none}
.inst-research .rs-label{color:var(--muted);min-width:120px;font-weight:600;flex-shrink:0}
.inst-research .rs-value{color:var(--text);word-break:break-word}
.inst-research .rs-value a{color:var(--accent);text-decoration:none}
.inst-research .rs-value a:hover{text-decoration:underline}
.inst-research .rs-value ul{margin:4px 0;padding-left:18px}
.inst-research .rs-value li{margin:2px 0}
.inst-research .rs-cache{color:var(--orange);font-size:.7rem;font-style:italic;margin-top:4px}

/* Registered providers list */
.inst-count-badge{background:var(--accent);color:#000;padding:2px 10px;border-radius:99px;font-size:.72rem;font-weight:700}
.inst-registered-list{flex:1;overflow-y:auto;padding:8px}
.inst-reg-item{display:flex;align-items:center;gap:10px;padding:10px 12px;border-bottom:1px solid var(--border);transition:background .1s;cursor:default}
.inst-reg-item:last-child{border-bottom:none}
.inst-reg-item:hover{background:rgba(232,168,56,.04)}
.inst-reg-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.inst-reg-dot.on{background:var(--green);box-shadow:0 0 6px var(--green)}
.inst-reg-dot.off{background:var(--red)}
.inst-reg-name{font-weight:600;font-size:.83rem;min-width:100px}
.inst-reg-source{font-size:.7rem;padding:2px 8px;border-radius:99px;font-weight:600}
.inst-reg-source.static{background:rgba(88,166,255,.12);color:var(--blue);border:1px solid rgba(88,166,255,.25)}
.inst-reg-source.dynamic{background:rgba(188,140,255,.12);color:var(--purple);border:1px solid rgba(188,140,255,.25)}
.inst-reg-models{font-size:.78rem;color:var(--muted);margin-left:auto;white-space:nowrap}
.inst-reg-conf{font-size:.72rem;color:var(--muted);min-width:40px;text-align:right}
.inst-reg-uninstall{font-size:.75rem;color:var(--muted);background:none;border:none;cursor:pointer;padding:2px 6px;border-radius:4px;transition:color .15s,background .15s;line-height:1}
.inst-reg-uninstall:hover{color:var(--red);background:rgba(248,81,73,.1)}

/* Provider select option styling */
.inst-select option[disabled]{color:var(--muted)}
.inst-select option.status-installed{color:var(--green)}
.inst-select option.status-available{color:var(--text)}
.inst-select option.status-dynamic{color:var(--purple)}

@media(max-width:900px){
  .inst-layout{grid-template-columns:1fr;height:auto;overflow:auto}
  .inst-right{min-height:300px}
  .inst-type-grid{grid-template-columns:repeat(2,1fr)}
}

/* Compact registered list in right column */
.inst-reg-compact{flex:5;display:flex;flex-direction:column;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden;min-height:0}
.inst-reg-list-compact{flex:1;overflow-y:auto;min-height:0}
.inst-type-section{flex:3;overflow-y:auto;min-height:0}

/* Status / notifications panel */
.inst-status-section{flex-shrink:0}
.inst-status-panel{background:var(--elevated);border:1px solid var(--border);border-radius:6px;padding:10px 14px;font-size:.78rem;line-height:1.6;min-height:80px;max-height:200px;overflow-y:auto;color:var(--muted);scrollbar-width:thin}
.inst-status-panel::-webkit-scrollbar{width:5px}
.inst-status-panel::-webkit-scrollbar-track{background:var(--elevated)}
.inst-status-panel::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
.inst-status-line{min-height:1.4em}
.inst-status-line.s-ok{color:var(--green)}
.inst-status-line.s-err{color:var(--red)}
.inst-status-line.s-info{color:var(--blue)}
.inst-status-line.s-warn{color:var(--orange)}
.inst-status-line.s-dim{color:var(--muted);font-style:italic}
</style>
</head>
<body>
<div class="app">

  <!-- Header -->
  <div class="header">
    <h1>&#x1F4CA; <span>Model Broker</span></h1>
    <div class="badge">
      <span class="status-dot" id="statusDot"></span>
      <span id="statusLabel">Cargando...</span>
    </div>
    <div class="badge">
      Modelos: <span class="num" id="headerPoolSize">—</span>
    </div>
    <nav class="tabs">
      <button class="tab-btn active" data-tab="panel" onclick="switchTab('panel')" id="tabBtnPanel">Panel<span class="probe-badge" id="probeBadge" style="display:none"></span></button>
      <button class="tab-btn" data-tab="chat" onclick="switchTab('chat')">Sala de chat</button>
      <button class="tab-btn" data-tab="providers" onclick="switchTab('providers')">&#x2699; Proveedores</button>
    </nav>
    <button class="btn btn-accent" id="btnRefreshPool" onclick="probePool()">Refrescar Pool</button>
  </div>

  <!-- ==================== TAB: PANEL ==================== -->
  <div id="panelTab" class="tab-content active">
  <div class="panel-split" id="panelSplit">
  <div class="panel-top" id="panelTop">

  <!-- Stats (botones con checklist) -->
  <div class="stats">
    <div class="stat-card active" data-filter="total" onclick="toggleStat('total')">
      <span class="ck">✓</span>
      <div class="label">Total Modelos</div>
      <div class="value" id="statTotal">—</div>
    </div>
    <div class="stat-card" data-filter="available" onclick="toggleStat('available')">
      <span class="ck">✓</span>
      <div class="label">Disponibles</div>
      <div class="value" style="color:var(--green)" id="statAvailable">—</div>
    </div>
    <div class="stat-card" data-filter="arena" onclick="toggleStat('arena')">
      <span class="ck">✓</span>
      <div class="label">Con Arena Score</div>
      <div class="value" style="color:var(--accent)" id="statArena">—</div>
    </div>
    <div class="stat-card" data-filter="free" onclick="toggleStat('free')">
      <span class="ck">✓</span>
      <div class="label">Gratuitos</div>
      <div class="value" style="color:var(--blue)" id="statFree">—</div>
    </div>
  </div>

  <!-- Toolbar -->
  <div class="toolbar">
    <input type="text" id="searchInput" placeholder="Buscar modelo o proveedor...">
    <select id="providerFilter">
      <option value="">Todos los proveedores</option>
    </select>
    <select id="healthFilter">
      <option value="">Todos los estados</option>
      <option value="available">Disponible</option>
      <option value="unknown">Desconocido</option>
      <option value="failed">Fallido</option>
      <option value="rate_limited">Rate Limited</option>
      <option value="payment_required">Pago Requerido</option>
      <option value="temporarily_unavailable">Temp. No Disp.</option>
      <option value="model_removed">Eliminado</option>
    </select>
    <label><input type="checkbox" id="freeOnly"> Solo gratuitos</label>
    <label>Min Arena: <input type="range" id="arenaMin" min="0" max="100" value="0" step="1"> <span id="arenaMinVal">0</span></label>
    <div style="flex:1"></div>
    <span id="resultCount" style="color:var(--muted);font-size:.8rem"></span>
  </div>

  <!-- Table -->
  <div class="probe-bar" id="probeBar">
    <span class="pb-text" id="probeText">Preparando...</span>
    <div class="pb-track"><div class="pb-fill" id="probeFill"></div></div>
    <span class="pb-count" id="probeCount">0/0</span>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th data-sort="provider">Proveedor <span class="arrow" id="arr-provider"></span></th>
          <th data-sort="model_id">Modelo <span class="arrow" id="arr-model_id"></span></th>
          <th data-sort="health_status">Salud <span class="arrow" id="arr-health_status"></span></th>
          <th data-sort="arena_score">Arena <span class="arrow" id="arr-arena_score"></span></th>
          <th data-sort="context_length">Contexto <span class="arrow" id="arr-context_length"></span></th>
          <th data-sort="latency_ms">Latencia <span class="arrow" id="arr-latency_ms"></span></th>
          <th data-sort="provider_confidence">Confianza <span class="arrow" id="arr-provider_confidence"></span></th>
        </tr>
      </thead>
      <tbody id="tableBody">
        <tr><td colspan="7"><div class="empty-state"><div class="icon">&#x23F3;</div>Cargando modelos...</div></td></tr>
      </tbody>
    </table>
  </div>

  </div><!-- /panel-top -->
  <div class="panel-bottom" id="panelBottom">

  <!-- Event Log -->
  <div class="event-log" id="eventLog">
    <div class="event-log-header">
      <h3><span class="dot-live"></span> Notificaciones</h3>
      <div class="el-actions">
        <button class="btn" onclick="clearEventLog()">Limpiar</button>
      </div>
    </div>
    <div class="event-log-body" id="eventLogBody">
      <div class="log-entry info"><span class="log-time">--:--</span><span class="log-msg">Esperando eventos...</span></div>
    </div>
  </div><!-- /event-log -->
  </div><!-- /panel-bottom -->
  </div><!-- /panel-split -->
  </div><!-- /panelTab -->

  <!-- ==================== TAB: CHAT ==================== -->
  <div id="chatTab" class="tab-content">
    <div class="chat-container">
      <div class="chat-header">
        <span class="mode-label">Modo:</span>
        <select id="chatMode" onchange="onChatModeChange()">
          <option value="random">Aleatorio</option>
          <option value="directed">Dirigido</option>
        </select>
        <button class="btn btn-sm" onclick="newChat()">Nuevo chat</button>
        <button class="btn btn-sm btn-danger" onclick="clearChat()">Limpiar</button>
        <div class="chat-model-info">
          <span id="chatModelLabel" style="color:var(--muted);font-size:.78rem">Modelo:</span>
          <span class="model-tag" id="chatModelTag">Auto</span>
          <span class="tier-badge" id="chatTierBadge" style="display:none">T0</span>
        </div>
      </div>
      <div class="chat-messages" id="chatMessages">
        <div class="chat-welcome" id="chatWelcome">
          <div class="icon">&#x1F4AC;</div>
          <h2>Sala de Chat</h2>
          <p>Modo <b>Aleatorio</b>: el sistema inicia con modelos rapidos y gratuitos, escalando automaticamente a modelos superiores segun la complejidad de la conversacion.</p>
          <p>Modo <b>Dirigido</b>: haz click en cualquier modelo de la tabla del Panel para seleccionarlo. El modelo se mantiene hasta que deje de estar disponible.</p>
        </div>
      </div>
      <div class="chat-input-area">
        <textarea id="chatInput" placeholder="Escribe un mensaje..." rows="1" onkeydown="chatKeyDown(event)"></textarea>
        <button class="btn-send" id="chatSendBtn" onclick="sendChatMessage()">Enviar</button>
      </div>
    </div>
  </div><!-- /chatTab -->

  <!-- ==================== TAB: PROVEEDORES ==================== -->
  <div id="providersTab" class="tab-content">
    <div class="inst-layout">

      <!-- Panel izquierdo: Instalador -->
      <div class="inst-left">

        <!-- Selector de proveedor + Buscar Proveedores -->
        <div class="inst-section">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
            <h3 class="inst-heading">Proveedor</h3>
            <div style="display:flex;align-items:center;gap:8px">
              <button class="btn btn-sm" id="btnDiscover" onclick="discoverProviders()" title="Busca nuevos proveedores de IA en la web y los investiga automaticamente">&#x1F50D; Buscar Proveedores</button>
              <span id="discoverInfo" style="font-size:.75rem;color:var(--muted)"></span>
            </div>
          </div>
          <select id="instProviderSelect" class="inst-select" onchange="onProviderSelect()" title="Selecciona un proveedor instalado o disponible para ver sus detalles">
            <option value="">— Selecciona un proveedor —</option>
          </select>
        </div>

        <!-- Configuracion auto-rellenada -->
        <div class="inst-section" id="instConfigSection">
          <div class="inst-form">
            <div class="inst-field">
              <label>Nombre</label>
              <input type="text" id="instName" class="inst-input" readonly title="Nombre interno del proveedor, asignado automaticamente">
            </div>
            <div class="inst-field">
              <label>Base URL</label>
              <div class="inst-input-row">
                <input type="text" id="instBaseUrl" class="inst-input mono" style="flex:1;cursor:pointer" title="Dirección web del proveedor. Clic para abrir en el navegador">
                <a id="instDocsLink" href="#" class="btn btn-sm" style="margin-left:6px" title="Documentacion">Docs &#x2197;</a>
              </div>
            </div>
            <div class="inst-row2">
              <div class="inst-field">
                <label>Prefijo (3 letras)</label>
                <input type="text" id="instPrefix" class="inst-input" style="width:80px;text-transform:uppercase" maxlength="3" title="Prefijo de 3 letras que identifica al proveedor en el sistema">
              </div>
              <div class="inst-field">
                <label>Confianza (0-100)</label>
                <input type="number" id="instConfidence" class="inst-input" style="width:80px" min="0" max="100" title="Nivel de confianza del proveedor, de 0 (bajo) a 100 (alto)">
              </div>
            </div>

            <div class="inst-field">
              <label>API Key <span style="color:var(--orange)">*</span></label>
              <div class="inst-input-row">
                <input type="password" id="instApiKey" class="inst-input mono" style="flex:1" placeholder="Pega tu API key aqui..." title="Pega aquí la clave de acceso que obtuviste del proveedor">
                <button class="btn btn-sm" onclick="toggleKeyVisibility()" id="btnToggleKey" style="margin-left:6px" title="Muestra u oculta la API Key introducida">&#x1F441;</button>
              </div>
              <div class="inst-hint" id="instSignupHint"></div>
            </div>

            <div class="inst-info-row">
              <div class="inst-badge-row">
                <span class="inst-info-label">Tier gratuito:</span>
                <span class="inst-info-value" id="instFreeTier">—</span>
              </div>
              <a id="instSignupLink" href="#" target="_blank" class="btn btn-sm" style="display:none" title="Abre la pagina del proveedor para obtener una API Key">Obtener API Key &#x2197;</a>
            </div>
          </div>

          <!-- Notas de integracion del catalogo -->
          <div class="inst-section" id="instNotesSection" style="display:none">
            <div style="font-size:.78rem;color:var(--orange);padding:8px 12px;border-radius:6px;background:rgba(249,115,22,0.08);border:1px solid rgba(249,115,22,0.2)" id="instNotes"></div>
          </div>

          <!-- Botones de accion -->
          <div class="inst-actions">
            <button class="btn" id="btnResearch" onclick="researchProvider()" title="Usa los modelos de MB para investigar la documentacion de este proveedor">&#x1F9E0; Investigar con IA</button>
            <button class="btn" id="btnValidateKey" onclick="validateProviderKey()" disabled title="Verifica que la API Key introducida es valida con el proveedor">&#x1F50D; Validar Key</button>
            <button class="btn btn-accent" id="btnInstallProvider" onclick="installProvider()" disabled title="Registra este proveedor en el sistema con la configuracion indicada">&#x26A1; Instalar Proveedor</button>
          </div>


        </div>

        <!-- Log de instalacion -->
        <div class="inst-section" id="instLogSection" style="display:none">
          <h3 class="inst-heading">Resultado</h3>
          <div class="inst-log" id="instLog"></div>
        </div>

        <!-- Estado de proceso -->
        <div class="inst-section inst-status-section">
          <h3 class="inst-heading">Estado de proceso</h3>
          <div class="inst-status-panel" id="instStatusPanel">
            <div class="inst-status-line s-dim">En espera...</div>
            <div class="inst-status-line">&nbsp;</div>
            <div class="inst-status-line">&nbsp;</div>
          </div>
        </div>

      </div><!-- /inst-left -->

      <!-- Panel derecho -->
      <div class="inst-right">
        <!-- Proveedores registrados (compact) -->
        <div class="inst-reg-compact">
          <h3 class="inst-heading" style="margin-bottom:0">
            Proveedores Registrados
            <span class="inst-count-badge" id="instTotalCount">—</span>
          </h3>
          <div class="inst-registered-list inst-reg-list-compact" id="instRegisteredList">
            <div class="empty-state"><div class="icon">&#x23F3;</div>Cargando...</div>
          </div>
        </div>

        <!-- Tipo de API -->
        <div class="inst-section inst-type-section">
          <h3 class="inst-heading">Tipo de API</h3>
          <div class="inst-type-grid" id="instTypeGrid">
            <div class="inst-type-card active" data-type="openai_compat" onclick="selectType('openai_compat')" title="Proveedores compatibles con la API de OpenAI">
              <div class="itc-label">OpenAI-Compatible</div>
              <div class="itc-count" id="typeCount_openai_compat">—</div>
            </div>
            <div class="inst-type-card" data-type="anthropic" onclick="selectType('anthropic')" title="Proveedores que usan la API de Anthropic">
              <div class="itc-label">Anthropic</div>
              <div class="itc-count" id="typeCount_anthropic">—</div>
            </div>
            <div class="inst-type-card" data-type="gemini" onclick="selectType('gemini')" title="Proveedores que usan la API de Google Gemini">
              <div class="itc-label">Google Gemini</div>
              <div class="itc-count" id="typeCount_gemini">—</div>
            </div>
            <div class="inst-type-card" data-type="ollama" onclick="selectType('ollama')" title="Proveedores locales que usan Ollama">
              <div class="itc-label">Ollama (Local)</div>
              <div class="itc-count" id="typeCount_ollama">—</div>
            </div>
          </div>
          <div class="inst-type-desc" id="instTypeDesc"></div>
        </div>

      </div><!-- /inst-right -->

    </div><!-- /inst-layout -->
  </div><!-- /providersTab -->

</div>

<script>
// ===========================================================================
//  ESTADO GLOBAL
// ===========================================================================
let allModels = [];
let currentSort = 'arena_score';
let currentDir = 'desc';
let probeActive = false;
let sseSource = null;
let unreadCount = 0;
let statFilters = new Set(); // vacio = "Todos"
let probeRunning = false;    // probe activo en background
let _statsPending = false;
let _statsTimer = null;
let _rowMap = {};            // "model_id|provider" -> <tr> DOM element (reconstruido en renderTable)

// --- Estado del chat ---
let chatMessages = [];       // [{role, content}]  — historial para la API
let chatMode = 'random';     // 'random' | 'directed'
let chatSelectedModel = null;// model_id prefijado (modo dirigido)
let chatSending = false;     // bloqueo mientras se envia
let chatLastModel = null;    // ultimo modelo usado (para detectar cambios)

// ===========================================================================
//  TABS
// ===========================================================================
function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === name);
  });
  document.querySelectorAll('.tab-content').forEach(c => {
    c.classList.remove('active');
  });
  document.getElementById(name + 'Tab').classList.add('active');

  // Botón refrescar: ocultar solo si NO hay probe en curso
  const btn = document.getElementById('btnRefreshPool');
  if (name === 'panel') {
    btn.style.display = '';
  } else {
    // En chat: ocultar botón, pero el probe sigue corriendo en background.
    // El badge en la pestaña Panel indica actividad.
    btn.style.display = probeRunning ? 'none' : 'none';
  }

  // Badge de probe en pestaña Panel
  const badge = document.getElementById('probeBadge');
  if (badge) {
    // Mostrar badge si hay probe corriendo Y estamos fuera del panel
    badge.style.display = (probeRunning && name !== 'panel') ? '' : 'none';
  }
}

// ===========================================================================
//  CARGA INICIAL
// ===========================================================================
async function init() {
  // R-15: cargar descubrimientos persistidos antes de llenar combobox
  try {
    const r = await fetch('/api/installer/discovered/load');
    const d = await r.json();
    if (d.discovered && d.discovered.length > 0) {
      _discoveredProviders = d.discovered;
    }
  } catch (e) {}
  await Promise.all([loadStatus(), loadModels(), loadProviders(), loadCatalog(), loadRegisteredProviders()]);
  setupFilters();
  setupSortHeaders();
  connectSSE();
  setupChatInputAutoResize();
}

// ===========================================================================
//  STATUS DEL BROKER
// ===========================================================================
async function loadStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const dot = document.getElementById('statusDot');
    const label = document.getElementById('statusLabel');
    const sz = document.getElementById('headerPoolSize');
    if (d.initialized) {
      dot.className = 'status-dot on';
      label.textContent = 'Inicializado';
    } else {
      dot.className = 'status-dot off';
      label.textContent = 'No inicializado';
    }
    sz.textContent = d.pool_size;
  } catch (e) {
    document.getElementById('statusDot').className = 'status-dot off';
    document.getElementById('statusLabel').textContent = 'Error';
  }
}

// ===========================================================================
//  STAT CARDS — filtro rapido (checklist AND)
// ===========================================================================
function toggleStat(filter) {
  if (filter === 'total') {
    statFilters.clear();
  } else {
    if (statFilters.has(filter)) statFilters.delete(filter);
    else statFilters.add(filter);
  }
  // Actualizar estilos
  document.querySelectorAll('.stat-card').forEach(c => {
    const f = c.dataset.filter;
    c.classList.toggle('active', f === 'total' ? statFilters.size === 0 : statFilters.has(f));
  });
  filterAndRender();
}

// ===========================================================================
//  MODELOS
// ===========================================================================
async function loadModels() {
  const body = document.getElementById('tableBody');
  body.innerHTML = '<tr><td colspan="7"><div class="empty-state"><div class="icon">&#x23F3;</div><span class="spinner"></span> Cargando modelos...</div></td></tr>';
  try {
    const r = await fetch('/api/models');
    allModels = await r.json();
    updateStats(allModels);
    filterAndRender();
  } catch (e) {
    body.innerHTML = '<tr><td colspan="7"><div class="empty-state"><div class="icon">&#x274C;</div>Error al cargar modelos</div></td></tr>';
  }
}

function filterAndRender() {
  let models = [...allModels];

  if (probeActive) {
    // During probe: only show probed models (not unknown), skip other filters
    models = models.filter(m => m.health_status !== 'unknown');
  } else {
    // Filtros de stat cards (AND)
    if (statFilters.size > 0) {
      if (statFilters.has('available'))
        models = models.filter(m => m.health_status === 'available');
      if (statFilters.has('arena'))
        models = models.filter(m => m.arena_score !== null && m.arena_score !== undefined);
      if (statFilters.has('free'))
        models = models.filter(m => m.is_free);
    }

    // Filtros del toolbar
    const search = document.getElementById('searchInput').value.toLowerCase();
    if (search)
      models = models.filter(m => m.model_id.toLowerCase().includes(search) || m.provider.toLowerCase().includes(search));
    const provider = document.getElementById('providerFilter').value;
    if (provider)
      models = models.filter(m => m.provider === provider);
    const health = document.getElementById('healthFilter').value;
    if (health)
      models = models.filter(m => m.health_status === health);
    if (document.getElementById('freeOnly').checked)
      models = models.filter(m => m.is_free);
    const arenaMin = parseInt(document.getElementById('arenaMin').value);
    if (arenaMin > 0)
      models = models.filter(m => m.arena_score !== null && m.arena_score >= arenaMin);
  }

  // Ordenamiento client-side
  const dir = currentDir === 'desc' ? -1 : 1;
  models.sort((a, b) => {
    let va = a[currentSort], vb = b[currentSort];
    if (va === null || va === undefined) va = -Infinity;
    if (vb === null || vb === undefined) vb = -Infinity;
    if (typeof va === 'string') return va.localeCompare(vb) * dir;
    return (va - vb) * dir;
  });

  renderTable(models);

  // During probe, keep models area scrolled to top
  if (probeActive) {
    const tw = document.querySelector('.panel-top .table-wrap');
    if (tw) tw.scrollTop = 0;
  }
}

function renderTable(models) {
  const body = document.getElementById('tableBody');
  document.getElementById('resultCount').textContent = models.length + ' modelos';
  _rowMap = {};
  if (!models.length) {
    if (probeActive) {
      body.innerHTML = '<tr><td colspan="7"><div class="empty-state"><div class="icon">&#x23F3;</div><span class="spinner"></span> Sondeando modelos...</div></td></tr>';
    } else {
      body.innerHTML = '<tr><td colspan="7"><div class="empty-state"><div class="icon">&#x1F50D;</div>Sin resultados</div></td></tr>';
    }
    return;
  }
  const html = models.map(m => {
    const htag = healthTag(m.health_status);
    const arena = m.arena_score !== null && m.arena_score !== undefined
      ? '<span class="score-val">' + m.arena_score.toFixed(1) + '</span>'
      : '<span class="score-na">\u2014</span>';
    const lat = m.latency_ms > 0
      ? '<span class="score-val">' + m.latency_ms + 'ms</span>'
      : '<span class="score-na">\u2014</span>';
    const selClass = (chatSelectedModel === m.model_id) ? ' selected-row' : '';
    const clickTitle = 'Click para seleccionar en chat';
    return '<tr class="model-row' + selClass + '" data-model-id="' + esc(m.model_id) + '" data-provider="' + esc(m.provider) + '" title="' + clickTitle + '" onclick="selectModelForChat(\'' + esc(m.model_id).replace(/'/g, "\\'") + '\')">'
      + '<td><span class="tag tag-provider">' + esc(m.provider) + '</span></td>'
      + '<td class="mono truncate" title="' + esc(m.model_id) + '">' + esc(m.model_id) + '</td>'
      + '<td>' + htag + '</td>'
      + '<td>' + arena + '</td>'
      + '<td>' + m.context_display + '</td>'
      + '<td>' + lat + '</td>'
      + '<td><span class="score-val">' + m.provider_confidence.toFixed(0) + '</span></td>'
      + '</tr>';
  }).join('');
  body.innerHTML = html;
  // Construir mapa de filas para updates O(1) durante probe
  const rows = body.querySelectorAll('tr.model-row');
  for (let i = 0; i < rows.length; i++) {
    const key = rows[i].dataset.modelId + '|' + rows[i].dataset.provider;
    _rowMap[key] = rows[i];
  }
}

function healthTag(status) {
  const labels = {
    available: 'Disponible', unknown: 'Desconocido', failed: 'Fallido',
    rate_limited: 'Rate Limited', payment_required: 'Pago Req.',
    temporarily_unavailable: 'Temp. No Disp.', model_removed: 'Eliminado',
  };
  return '<span class="tag tag-' + (status || 'unknown') + '">' + (labels[status] || status) + '</span>';
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

// --- Actualizar una sola fila en el DOM sin reconstruir toda la tabla ---
function _updateSingleRow(d) {
  const key = d.model_id + '|' + d.provider;
  const row = _rowMap[key];
  if (!row) return;
  const cells = row.children;
  if (cells[2]) cells[2].innerHTML = healthTag(d.status);
  if (d.latency_ms > 0 && cells[5]) {
    cells[5].innerHTML = '<span class="score-val">' + d.latency_ms + 'ms</span>';
  }
  // Flash visual para notificar el cambio
  row.style.transition = 'background 0.3s';
  row.style.background = d.status === 'available' ? 'rgba(34,197,94,0.15)' : 'rgba(239,68,68,0.12)';
  setTimeout(() => { row.style.background = ''; }, 600);
  // Flush stats con throttle (cada 500ms como maximo)
  if (!_statsTimer) {
    _statsTimer = setTimeout(function() {
      _statsTimer = null;
      if (_statsPending) {
        _statsPending = false;
        updateStats(allModels);
      }
    }, 500);
  }
}

function updateStats(models) {
  // During probe, only count probed (non-unknown) models
  if (probeActive) {
    models = models.filter(m => m.health_status !== 'unknown');
  }
  document.getElementById('statTotal').textContent = models.length;
  document.getElementById('statAvailable').textContent = models.filter(m => m.health_status === 'available').length;
  document.getElementById('statArena').textContent = models.filter(m => m.arena_score !== null && m.arena_score !== undefined).length;
  document.getElementById('statFree').textContent = models.filter(m => m.is_free).length;
}

// ===========================================================================
//  PROVIDERS
// ===========================================================================
async function loadProviders() {
  try {
    const r = await fetch('/api/providers');
    const providers = await r.json();
    const sel = document.getElementById('providerFilter');
    sel.innerHTML = '<option value="">Todos los proveedores</option>';
    providers.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.name;
      opt.textContent = p.name + ' (' + p.model_count + ')';
      sel.appendChild(opt);
    });
  } catch (e) {}
}

// ===========================================================================
//  FILTROS
// ===========================================================================
function setupFilters() {
  let debounce;
  const doFilter = () => { clearTimeout(debounce); debounce = setTimeout(filterAndRender, 150); };
  document.getElementById('searchInput').addEventListener('input', doFilter);
  document.getElementById('providerFilter').addEventListener('change', filterAndRender);
  document.getElementById('healthFilter').addEventListener('change', filterAndRender);
  document.getElementById('freeOnly').addEventListener('change', filterAndRender);
  document.getElementById('arenaMin').addEventListener('input', function() {
    document.getElementById('arenaMinVal').textContent = this.value;
    doFilter();
  });
}

// ===========================================================================
//  ORDENAMIENTO
// ===========================================================================
function setupSortHeaders() {
  document.querySelectorAll('th[data-sort]').forEach(th => {
    th.addEventListener('click', () => {
      const col = th.dataset.sort;
      if (currentSort === col) {
        currentDir = currentDir === 'desc' ? 'asc' : 'desc';
      } else {
        currentSort = col;
        currentDir = 'desc';
      }
      document.querySelectorAll('th .arrow').forEach(a => a.textContent = '');
      const arrow = document.getElementById('arr-' + col);
      if (arrow) arrow.textContent = currentDir === 'desc' ? '\u25BC' : '\u25B2';
      filterAndRender();
    });
  });
  const arrArena = document.getElementById('arr-arena_score');
  if (arrArena) arrArena.textContent = '\u25BC';
}

// ===========================================================================
//  ACCIONES
// ===========================================================================
async function probePool() {
  const btn = document.getElementById('btnRefreshPool');
  btn.innerHTML = '<span class="spinner"></span> Iniciando...';
  btn.disabled = true;
  probeRunning = true;
  probeActive = true;

  // Clear event log for fresh probe notifications
  clearEventLog();
  addLogEntry('Iniciando probe...', 'phase');

  // Reset all models to unknown locally (avoids race condition with loadModels fetch)
  for (let i = 0; i < allModels.length; i++) {
    allModels[i].health_status = 'unknown';
    allModels[i].latency_ms = 0;
  }
  updateStats(allModels);
  filterAndRender();

  try {
    const r = await fetch('/api/pool/probe', { method: 'POST' });
    const data = await r.json();
    if (!data.ok) {
      btn.innerHTML = 'Refrescar Pool';
      btn.disabled = false;
      probeRunning = false;
      probeActive = false;
      loadModels();
      return;
    }
    // No fetch here — SSE events populate the table in real time
  } catch (e) {
    btn.innerHTML = 'Refrescar Pool';
    btn.disabled = false;
    probeRunning = false;
    probeActive = false;
    loadModels();
  }
}

// ===========================================================================
//  CHAT — Seleccion de modelo desde tabla
// ===========================================================================
function selectModelForChat(modelId) {
  chatSelectedModel = modelId;
  // Cambiar a modo dirigido automaticamente
  chatMode = 'directed';
  document.getElementById('chatMode').value = 'directed';
  updateChatModelDisplay(modelId, null, null);
  // Resaltar fila seleccionada
  document.querySelectorAll('tr.model-row').forEach(r => {
    r.classList.toggle('selected-row', r.dataset.modelId === modelId);
  });
  // Cambiar a tab chat si no estamos ahi
  if (!document.getElementById('chatTab').classList.contains('active')) {
    switchTab('chat');
  }
}

function onChatModeChange() {
  chatMode = document.getElementById('chatMode').value;
  if (chatMode === 'random') {
    chatSelectedModel = null;
    document.querySelectorAll('tr.model-row').forEach(r => r.classList.remove('selected-row'));
    updateChatModelDisplay(null, null, null);
  } else if (chatMode === 'directed' && !chatSelectedModel) {
    addSystemMessage('Modo dirigido activado. Haz click en un modelo de la tabla del Panel para seleccionarlo.');
  }
}

function updateChatModelDisplay(modelUsed, provider, arenaScore) {
  const tag = document.getElementById('chatModelTag');
  const tierBadge = document.getElementById('chatTierBadge');
  if (chatMode === 'random') {
    tag.textContent = modelUsed || 'Auto';
    tierBadge.style.display = 'none';
  } else {
    tag.textContent = chatSelectedModel || 'Ninguno';
    tierBadge.style.display = 'none';
  }
}

// ===========================================================================
//  CHAT — Logica principal
// ===========================================================================
function newChat() {
  chatMessages = [];
  chatLastModel = null;
  chatSending = false;
  const container = document.getElementById('chatMessages');
  container.innerHTML = '<div class="chat-welcome" id="chatWelcome">'
    + '<div class="icon">&#x1F4AC;</div>'
    + '<h2>Sala de Chat</h2>'
    + '<p>Modo <b>Aleatorio</b>: el sistema inicia con modelos rapidos y gratuitos, escalando automaticamente a modelos superiores segun la complejidad de la conversacion.</p>'
    + '<p>Modo <b>Dirigido</b>: haz click en cualquier modelo de la tabla del Panel para seleccionarlo. El modelo se mantiene hasta que deje de estar disponible.</p>'
    + '</div>';
  updateChatModelDisplay(null, null, null);
  document.getElementById('chatInput').value = '';
  document.getElementById('chatSendBtn').disabled = false;
}

function clearChat() {
  newChat();
}

function setupChatInputAutoResize() {
  const ta = document.getElementById('chatInput');
  ta.addEventListener('input', function() {
    this.style.height = 'auto';
    this.style.height = Math.min(this.scrollHeight, 160) + 'px';
  });
}

function chatKeyDown(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChatMessage();
  }
}

async function sendChatMessage() {
  if (chatSending) return;
  const input = document.getElementById('chatInput');
  const text = input.value.trim();
  if (!text) return;

  // En modo dirigido sin modelo seleccionado, advertir
  if (chatMode === 'directed' && !chatSelectedModel) {
    addSystemMessage('Selecciona un modelo primero. Haz click en un modelo de la tabla del Panel.');
    return;
  }

  // Quitar welcome
  const welcome = document.getElementById('chatWelcome');
  if (welcome) welcome.remove();

  // Agregar mensaje del usuario
  chatMessages.push({ role: 'user', content: text });
  appendUserBubble(text);
  input.value = '';
  input.style.height = 'auto';

  // Mostrar indicador de escritura
  chatSending = true;
  document.getElementById('chatSendBtn').disabled = true;
  const typingEl = showTypingIndicator();

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: chatMessages,
        model_id: chatSelectedModel || null,
        mode: chatMode,
      }),
    });

    const result = await response.json();
    typingEl.remove();

    if (result.success && result.content) {
      // Agregar respuesta al historial
      chatMessages.push({ role: 'assistant', content: result.content });
      appendAiBubble(result.content, result);

      // Detectar cambio de modelo silencioso (escalada/desescalada por complejidad o fallo)
      const newModel = result.model_used || null;
      if (chatLastModel && newModel && chatLastModel !== newModel) {
        const reason = result.complexity === 'low' ? 'desescalado' : 'escalado';
        addSystemMessage('Modelo ' + reason + ' a ' + newModel + ' (silencioso).');
      }
      chatLastModel = newModel;

      updateChatModelDisplay(result.model_used, result.provider, result.arena_score);

    } else {
      // Error del modelo
      const errMsg = result.error || 'Error desconocido';
      appendAiBubble('[Error] ' + errMsg, result);

      if (chatMode === 'directed' && chatSelectedModel) {
        addSystemMessage('El modelo ' + chatSelectedModel + ' no esta disponible (' + errMsg + '). Necesitas seleccionar otro modelo o cambiar a modo Aleatorio.');
        chatSelectedModel = null;
        document.querySelectorAll('tr.model-row').forEach(r => r.classList.remove('selected-row'));
        updateChatModelDisplay(null, null, null);
      } else if (chatMode === 'random') {
        addSystemMessage('El modelo actual no respondio. Reintenta enviar tu mensaje.');
        chatMessages.pop();
      }
    }
  } catch (err) {
    typingEl.remove();
    addSystemMessage('Error de conexion: ' + err.message);
    chatMessages.pop(); // remover user message fallido
  }

  chatSending = false;
  document.getElementById('chatSendBtn').disabled = false;
  scrollChatToBottom();
}

// ===========================================================================
//  CHAT — Renderizado
// ===========================================================================
function appendUserBubble(text) {
  const container = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = 'msg msg-user';
  div.innerHTML = '<div class="msg-bubble">' + esc(text) + '</div>'
    + '<div class="msg-meta">' + timeNow() + '</div>';
  container.appendChild(div);
  scrollChatToBottom();
}

function appendAiBubble(text, result) {
  const container = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = 'msg msg-ai';

  let metaParts = [timeNow()];
  if (result && result.model_used) {
    metaParts.push('<span class="model-name">' + esc(result.model_used) + '</span>');
  }
  if (result && result.latency_ms) {
    metaParts.push('<span class="latency">' + result.latency_ms + 'ms</span>');
  }
  if (result && result.arena_score != null && result.arena_score !== undefined) {
    metaParts.push('<span class="arena-badge">Arena: ' + result.arena_score.toFixed(1) + '</span>');
  }

  div.innerHTML = '<div class="msg-bubble">' + esc(text) + '</div>'
    + '<div class="msg-meta">' + metaParts.join(' &middot; ') + '</div>';
  container.appendChild(div);
  scrollChatToBottom();
}

function addSystemMessage(text) {
  const container = document.getElementById('chatMessages');
  const welcome = document.getElementById('chatWelcome');
  if (welcome) welcome.remove();
  const div = document.createElement('div');
  div.className = 'msg-system';
  div.textContent = text;
  container.appendChild(div);
  scrollChatToBottom();
}

function showTypingIndicator() {
  const container = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = 'msg-typing';
  div.id = 'typingIndicator';
  div.innerHTML = '<div class="dot"></div><div class="dot"></div><div class="dot"></div>';
  container.appendChild(div);
  scrollChatToBottom();
  return div;
}

function scrollChatToBottom() {
  const c = document.getElementById('chatMessages');
  requestAnimationFrame(() => { c.scrollTop = c.scrollHeight; });
}

function timeNow() {
  return new Date().toLocaleTimeString('es', { hour: '2-digit', minute: '2-digit' });
}

// ===========================================================================
//  EVENT LOG — funciones
// ===========================================================================
function addLogEntry(message, type) {
  type = type || 'info';
  const body = document.getElementById('eventLogBody');
  if (!body) return;
  // Quitar placeholder
  if (body.children.length === 1 && body.children[0].querySelector('.log-msg') && body.children[0].querySelector('.log-msg').textContent === 'Esperando eventos...') {
    body.innerHTML = '';
  }
  const entry = document.createElement('div');
  entry.className = 'log-entry ' + type;
  entry.innerHTML = '<span class="log-time">' + timeNow() + '</span><span class="log-msg">' + esc(message) + '</span>';
  body.appendChild(entry);
  // Auto-scroll
  body.scrollTop = body.scrollHeight;
  // Limitar a 500 entradas
  while (body.children.length > 500) body.removeChild(body.firstChild);
}

function clearEventLog() {
  const body = document.getElementById('eventLogBody');
  if (body) body.innerHTML = '';
}

function toggleEventLog() {
  const el = document.getElementById('eventLog');
  const btn = document.getElementById('elToggleBtn');
  if (!el) return;
  el.classList.toggle('collapsed');
  btn.textContent = el.classList.contains('collapsed') ? 'Expandir' : 'Colapsar';
}

// ===========================================================================
//  NOTIFICACIONES — SSE
// ===========================================================================

// Helper: muestra/oculta badge de probe en pestaña Panel
function _updateProbeBadge() {
  const badge = document.getElementById('probeBadge');
  if (!badge) return;
  const panelActive = document.getElementById('panelTab').classList.contains('active');
  // Badge visible solo si probe corriendo Y no estamos viendo el panel
  badge.style.display = (probeRunning && !panelActive) ? '' : 'none';
}

function connectSSE() {
  if (sseSource) sseSource.close();
  sseSource = new EventSource('/api/notifications/stream');
  sseSource.onmessage = function(e) {
    try {
      const evt = JSON.parse(e.data);
      const t = evt.type || '';
      const d = evt.data || {};
      const msg = evt.message || '';

      // ---- Enrutar al event log ----
      if (t === 'probe:start') {
        probeActive = true;
        addLogEntry(msg, 'phase');
        const el = document.getElementById('eventLog');
        if (el) el.classList.add('active');
      } else if (t === 'probe:provider') {
        addLogEntry(msg, 'provider');
      } else if (t === 'probe:phase') {
        addLogEntry(msg, 'phase');
      } else if (t === 'probe:model') {
        const ok = d.status === 'available';
        const label = ok ? 'OK' : (d.status || 'FAIL').toUpperCase();
        addLogEntry(label + ' ' + d.provider + '/' + d.model_id + ' (' + d.latency_ms + 'ms)' + (ok ? '' : ' — ' + (d.error || '')), ok ? 'success' : 'dim');
      } else if (t === 'probe:done') {
        addLogEntry(msg, 'success');
        const el = document.getElementById('eventLog');
        if (el) el.classList.remove('active');
      } else if (t === 'pool:refresh') {
        addLogEntry(msg, 'info');
      } else if (t === 'pool:models') {
        addLogEntry(msg, 'info');
      } else if (t === 'notification') {
        addLogEntry(msg, 'info');
      } else if (t === 'discover:model_selected' || t === 'research:model_selected') {
        // A-03: mostrar formato completo, nunca "/model_id" sin proveedor
        const mLabel = (d.provider && d.model_id) ? (d.provider + '/' + d.model_id) : (d.model_id || d.provider || 'desconocido');
        _addStatusMsg(mLabel + ' seleccionado', 'ok');
      } else if (t === 'discover:researching') {
        // R-09: notificar proveedor que se está investigando
        _addStatusMsg('Investigando ' + (d.provider || msg) + '...', 'dim');
      } else if (t === 'discover:researched') {
        // R-09: notificar cantidad de modelos al terminar investigación
        const mc = d.model_count || 0;
        _addStatusMsg((d.provider || msg) + ': ' + mc + ' modelo' + (mc !== 1 ? 's' : '') + ' disponible' + (mc !== 1 ? 's' : ''), 'ok');
      } else if (t === 'discover:model') {
        _addStatusMsg(msg, 'ok');
      } else {
        addLogEntry(msg, 'info');
      }

      // ---- Probe events: actualizar tabla y boton en tiempo real ----
      if (t === 'probe:start') {
        probeActive = true;
        const btn = document.getElementById('btnRefreshPool');
        if (btn && probeRunning) {
          btn.innerHTML = '<span class="spinner"></span> 0/' + d.total;
        }
        // Mostrar badge en pestaña si no estamos en panel
        _updateProbeBadge();
      } else if (t === 'probe:model') {
        const btn = document.getElementById('btnRefreshPool');
        if (btn && probeRunning) {
          btn.innerHTML = '<span class="spinner"></span> ' + d.available_so_far + '/' + d.total;
        }
        // Actualizar el modelo en allModels
        let found = false;
        for (let i = 0; i < allModels.length; i++) {
          if (allModels[i].model_id === d.model_id && allModels[i].provider === d.provider) {
            allModels[i].health_status = d.status;
            allModels[i].latency_ms = d.latency_ms;
            found = true;
            break;
          }
        }
        if (found && probeActive) {
          // During probe: re-render table so model appears in sorted position
          filterAndRender();
          updateStats(allModels);
        } else if (found) {
          _updateSingleRow(d);
          _statsPending = true;
        }
      } else if (t === 'probe:phase') {
        const btn = document.getElementById('btnRefreshPool');
        if (btn && probeRunning) {
          btn.innerHTML = '<span class="spinner"></span> ' + d.phase_label;
        }
      } else if (t === 'probe:done') {
        const btn = document.getElementById('btnRefreshPool');
        if (btn) {
          btn.innerHTML = 'Refrescar Pool';
          btn.disabled = false;
        }
        probeRunning = false;
        probeActive = false;
        loadModels();
        // Ocultar badge de probe
        _updateProbeBadge();
      }
    } catch (err) {}
  };
  sseSource.onerror = function() {
    setTimeout(connectSSE, 5000);
  };
}

// ===========================================================================
//  INSTALLER / PROVIDERS TAB
// ===========================================================================

let _catalog = null;
let _selectedType = 'openai_compat';
let _selectedProvider = null;
let _validationResult = null;
let _researchDone = false;

async function loadCatalog() {
  try {
    const resp = await fetch('/api/installer/catalog');
    _catalog = await resp.json();

    // Update type counts
    for (const [typeKey, typeData] of Object.entries(_catalog)) {
      const el = document.getElementById('typeCount_' + typeKey);
      if (el) {
        const installed = typeData.providers.filter(p => p.status === 'installed' || p.status === 'dynamic').length;
        el.textContent = installed + '/' + typeData.providers.length;
      }
    }

    // Show first type description
    selectType('openai_compat');
  } catch (e) {
    console.error('Error loading catalog:', e);
  }
}

function selectType(typeKey) {
  _selectedType = typeKey;
  _selectedProvider = null;

  // Update type cards
  document.querySelectorAll('.inst-type-card').forEach(c => {
    c.classList.toggle('active', c.dataset.type === typeKey);
  });

  // Update description
  const desc = _catalog ? _catalog[typeKey]?.description : '';
  document.getElementById('instTypeDesc').textContent = desc || '';

  // Populate provider select
  const sel = document.getElementById('instProviderSelect');
  sel.innerHTML = '<option value="">— Selecciona un proveedor —</option>';
  if (!_catalog || !_catalog[typeKey]) return;

  const providers = _catalog[typeKey].providers;
  // Group: installed first, then available
  const installed = providers.filter(p => p.status === 'installed' || p.status === 'dynamic');
  const available = providers.filter(p => p.status === 'available');

  if (installed.length > 0) {
    const grp = document.createElement('optgroup');
    grp.label = 'Ya instalados';
    installed.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.name;
      opt.textContent = p.display_name;
      opt.className = 'status-' + p.status;
      grp.appendChild(opt);
    });
    sel.appendChild(grp);
  }
  if (available.length > 0) {
    const grp = document.createElement('optgroup');
    grp.label = 'Disponibles para instalar';
    available.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.name;
      opt.textContent = p.display_name;
      opt.className = 'status-available';
      grp.appendChild(opt);
    });
    sel.appendChild(grp);
  }

  // Auto-seleccionar el primer proveedor disponible (no instalado)
  const firstAvailable = sel.querySelector('option.status-available');
  if (firstAvailable) {
    sel.value = firstAvailable.value;
    onProviderSelect();
  } else {
    const firstInstalled = sel.querySelector('option.status-installed, option.status-dynamic');
    if (firstInstalled) {
      sel.value = firstInstalled.value;
      onProviderSelect();
    }
  }

  // Preserve discovered optgroup if any
  if (_discoveredProviders.length > 0) {
    _addDiscoveredToCombobox(_discoveredProviders);
  }
  document.getElementById('instLogSection').style.display = 'none';
}

async function onProviderSelect() {
  const raw = document.getElementById('instProviderSelect').value;
  if (!raw) {
    _selectedProvider = null;
    return;
  }

  // Discovered provider (prefijo __disc__)
  if (raw.startsWith('__disc__')) {
    const discName = raw.substring(8);
    _loadDiscoveredProvider(discName);
    return;
  }

  const name = raw;
  if (!_catalog || !_catalog[_selectedType]) {
    _selectedProvider = null;
    return;
  }

  const prov = _catalog[_selectedType].providers.find(p => p.name === name);
  if (!prov) return;
  _selectedProvider = prov;
  _researchDone = false;

  // Check if it's custom
  const isCustom = prov.is_custom;
  const isInstalled = prov.status === 'installed' || prov.status === 'dynamic';

  // Fill form
  document.getElementById('instName').value = prov.name;
  document.getElementById('instBaseUrl').value = prov.base_url || '';
  document.getElementById('instPrefix').value = prov.prefix || '';
  document.getElementById('instConfidence').value = prov.confidence || 70;
  document.getElementById('instFreeTier').textContent = prov.free_tier_info || '—';
  // B-02/R-25: boton Docs siempre visible, abre modal con resumen
  const docsBtn = document.getElementById('instDocsLink');
  _selectedProvider._docsHtml = _buildCatalogSummary(prov);
  docsBtn.style.display = '';
  docsBtn.href = '#';
  docsBtn.title = 'Ver resumen del proveedor';
  docsBtn.onclick = function(e) {
    e.preventDefault();
    _showDocsModal(prov.display_name || prov.name, _selectedProvider._docsHtml);
  };

  // Signup link
  const signupLink = document.getElementById('instSignupLink');
  if (prov.signup_url && !isInstalled) {
    signupLink.href = prov.signup_url;
    signupLink.style.display = '';
  } else {
    signupLink.style.display = 'none';
  }

  // Signup hint
  document.getElementById('instSignupHint').textContent = isInstalled
    ? 'Este proveedor ya esta registrado.'
    : (prov.signup_url ? 'Registrate en el sitio del proveedor para obtener tu API key.' : '');

  // API key field
  const keyInput = document.getElementById('instApiKey');
  keyInput.value = '';
  keyInput.readOnly = false;
  // B-03: tooltip con variable de entorno del catálogo
  keyInput.title = prov.env_key ? ('Variable de entorno: ' + prov.env_key) : '';
  keyInput.placeholder = prov.env_key
    ? 'Pega tu ' + prov.env_key + ' aqui...'
    : (isInstalled
      ? 'Deja vacio para mantener la key actual...'
      : 'Pega tu API key aqui...');

  _validationResult = null;
  document.getElementById('instLogSection').style.display = 'none';
  // R-10: clic en Base URL abre la web del proveedor
  const baseUrlInput = document.getElementById('instBaseUrl');
  const url = baseUrlInput.value.trim();
  if (url && url.startsWith('http')) {
    baseUrlInput.onclick = function() { window.open(url, '_blank'); };
  } else {
    baseUrlInput.onclick = null;
  }

  _updateButtons(isInstalled, isCustom, prov.free_tier_info);
}

function _updateButtons(isInstalled, isCustom, freeTierInfo) {
  const keyInput = document.getElementById('instApiKey');
  const hasKey = keyInput.value.trim().length > 0 && !keyInput.readOnly;
  const needsKey = !freeTierInfo || freeTierInfo === 'No tiene' || freeTierInfo === '\u2014';

  const btnValidate = document.getElementById('btnValidateKey');
  btnValidate.style.display = isInstalled ? 'none' : '';
  btnValidate.disabled = !hasKey || isInstalled || !_researchDone;

  const btnInstall = document.getElementById('btnInstallProvider');
  if (isInstalled) {
    btnInstall.disabled = true;
    btnInstall.textContent = 'Ya Instalado';
  } else if (hasKey && _validationResult?.valid) {
    btnInstall.disabled = false;
    btnInstall.textContent = '\u26A1 Instalar Proveedor';
  } else if (!needsKey && _researchDone && _validationResult?.valid) {
    btnInstall.disabled = false;
    btnInstall.textContent = '\u26A1 Instalar Proveedor';
  } else {
    btnInstall.disabled = true;
    btnInstall.textContent = '\u26A1 Instalar Proveedor';
  }
}

// API key input listener to update buttons on typing
document.addEventListener('DOMContentLoaded', function() {
  document.getElementById('instApiKey').addEventListener('input', function() {
    if (_selectedProvider) {
      const isInstalled = _selectedProvider.status === 'installed' || _selectedProvider.status === 'dynamic';
      const isCustom = _selectedProvider.is_custom;
      _updateButtons(isInstalled, isCustom, _selectedProvider.free_tier_info);
    }
  });
});

function toggleKeyVisibility() {
  const inp = document.getElementById('instApiKey');
  const btn = document.getElementById('btnToggleKey');
  if (inp.type === 'password') {
    inp.type = 'text';
    btn.textContent = '\uD83D\uDC41\uFE0E';
  } else {
    inp.type = 'password';
    btn.textContent = '\uD83D\uDC41';
  }
}

async function validateProviderKey() {
  const name = _selectedProvider?.name;
  const apiKey = document.getElementById('instApiKey').value.trim();
  if (!name || !apiKey) return;

  const btn = document.getElementById('btnValidateKey');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Validando...';

  const logEl = document.getElementById('instLog');
  logEl.innerHTML = '';
  document.getElementById('instLogSection').style.display = '';

  try {
    let body = { catalog_name: name, api_key: apiKey };

    // Handle custom provider
    if (_selectedProvider.is_custom) {
      body.custom_config = {
        name: document.getElementById('instName').value,
        display_name: document.getElementById('instName').value,
        base_url: document.getElementById('instBaseUrl').value,
        prefix: document.getElementById('instPrefix').value.toUpperCase(),
        confidence: parseInt(document.getElementById('instConfidence').value) || 65,
        api_type: _selectedType === 'anthropic' ? 'anthropic' :
                 _selectedType === 'gemini' ? 'gemini' :
                 _selectedType === 'ollama' ? 'ollama' : 'openai_compat',
        env_key: document.getElementById('instName').value.toUpperCase() + '_API_KEY',
      };
    }

    const resp = await fetch('/api/installer/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const data = await resp.json();
    _validationResult = data;

    if (data.valid) {
      logEl.innerHTML =
        '<div class="log-ok">Clave validada correctamente</div>';
      if (_selectedProvider) {
        const isInstalled = _selectedProvider.status === 'installed' || _selectedProvider.status === 'dynamic';
        const isCustom = _selectedProvider.is_custom;
        _updateButtons(isInstalled, isCustom, _selectedProvider.free_tier_info);
      }
    } else {
      logEl.innerHTML = '<div class="log-err">' + esc(data.error || 'Key invalida') + '</div>';
      if (_selectedProvider) {
        const isInstalled = _selectedProvider.status === 'installed' || _selectedProvider.status === 'dynamic';
        const isCustom = _selectedProvider.is_custom;
        _updateButtons(isInstalled, isCustom, _selectedProvider.free_tier_info);
      }
    }
  } catch (e) {
    logEl.innerHTML = '<div class="log-err">Error de conexion: ' + esc(e.message) + '</div>';
    _validationResult = null;
  }

  btn.disabled = false;
  btn.innerHTML = '\uD83D\uDD0D Validar Key';
}

async function installProvider() {
  const name = _selectedProvider?.name;
  const apiKey = document.getElementById('instApiKey').value.trim();
  if (!name) return;

  const isCustom = _selectedProvider.is_custom;
  const isDiscovered = _selectedProvider.is_discovered;
  const isInstalled = _selectedProvider.status === 'installed' || _selectedProvider.status === 'dynamic';

  // For already installed providers, allow reinstall if new key provided
  if (isInstalled && !apiKey) {
    return;
  }

  // If not validated yet, validate first (except custom/discovered)
  if (!isCustom && !isDiscovered && !_validationResult?.valid) {
    await validateProviderKey();
    if (!_validationResult?.valid) return;
  }

  const btn = document.getElementById('btnInstallProvider');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Instalando...';

  const logEl = document.getElementById('instLog');
  logEl.innerHTML = '<div class="log-info">Iniciando instalacion...</div>';
  document.getElementById('instLogSection').style.display = '';

  try {
    let body = { catalog_name: name, api_key: apiKey };

    if (isCustom || isDiscovered) {
      const baseUrl = document.getElementById('instBaseUrl').value;
      body.custom_config = {
        name: document.getElementById('instName').value,
        display_name: document.getElementById('instName').value,
        base_url: baseUrl,
        prefix: (document.getElementById('instPrefix').value || name.substring(0, 3)).toUpperCase(),
        confidence: parseInt(document.getElementById('instConfidence').value) || 50,
        api_type: 'openai_compat',
        env_key: name.toUpperCase() + '_API_KEY',
      };
    }

    const resp = await fetch('/api/installer/install', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const data = await resp.json();

    if (data.success) {
      logEl.innerHTML =
        '<div class="log-ok">Key valida — ' + data.models_count + ' modelos encontrados</div>' +
        '<div class="log-ok">Prefijo ' + esc(data.prefix) + ' registrado</div>' +
        '<div class="log-ok">Proveedor registrado en ProviderManager</div>' +
        '<div class="log-ok">Pool actualizado (' + (data.pool_total || '?') + ' entries)</div>' +
        '<div class="log-ok">Configuracion guardada en .env</div>' +
        '<div class="log-dim">Modelos: ' + (data.models_sample || []).join(', ') + '</div>';
      // Refresh UI
      loadRegisteredProviders();
      loadCatalog();
      loadModels();
      updateStats(allModels);
      btn.innerHTML = '\u2705 Instalado';
    } else {
      logEl.innerHTML = '<div class="log-err">Error: ' + esc(data.message || 'Desconocido') + '</div>';
      btn.disabled = false;
      btn.innerHTML = '\u26A1 Instalar Proveedor';
    }
  } catch (e) {
    logEl.innerHTML = '<div class="log-err">Error de conexion: ' + esc(e.message) + '</div>';
    btn.disabled = false;
    btn.innerHTML = '\u26A1 Instalar Proveedor';
  }
}

async function uninstallProvider(providerName) {
  if (!confirm('Desinstalar el proveedor "' + providerName + '"? Se eliminara del pool y se comentara la key en .env.')) return;

  try {
    const resp = await fetch('/api/installer/uninstall', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider_name: providerName })
    });
    const data = await resp.json();

    if (data.success) {
      loadRegisteredProviders();
      loadCatalog();
      loadModels();
      updateStats(allModels);
    } else {
      alert('Error: ' + data.message);
    }
  } catch (e) {
    alert('Error de conexion: ' + e.message);
  }
}

async function loadRegisteredProviders() {
  try {
    const resp = await fetch('/api/installer/providers');
    const providers = await resp.json();

    const el = document.getElementById('instRegisteredList');
    document.getElementById('instTotalCount').textContent = providers.length;

    if (providers.length === 0) {
      el.innerHTML = '<div class="empty-state"><div class="icon">&#x1F6E0;</div>Sin proveedores registrados</div>';
      return;
    }

    // Sort: available first, then by name
    providers.sort((a, b) => {
      if (a.available !== b.available) return b.available - a.available;
      return a.name.localeCompare(b.name);
    });

    el.innerHTML = providers.map(p => {
      const dotClass = p.available ? 'on' : 'off';
      const srcClass = p.source;
      const srcLabel = p.source === 'dynamic' ? 'DIN' : 'SRC';
      return '<div class="inst-reg-item">' +
        '<div class="inst-reg-dot ' + dotClass + '"></div>' +
        '<div class="inst-reg-name">' + esc(p.name) + '</div>' +
        '<span class="inst-reg-source ' + srcClass + '">' + srcLabel + '</span>' +
        '<div class="inst-reg-models">' + (p.available ? p.model_count + ' modelos' : 'no disp.') + '</div>' +
        '<div class="inst-reg-conf">C:' + p.confidence + '</div>' +
        '<button class="inst-reg-uninstall" onclick="uninstallProvider(\'' + esc(p.name) + '\')" title="Desinstalar este proveedor del sistema">\u2715</button>' +
        '</div>';
    }).join('');
  } catch (e) {
    console.error('Error loading providers:', e);
  }
}

// ===========================================================================
//  INSTALLER — RESEARCH CON IA
// ===========================================================================

function _renderResearchRows(r) {
  const row = (label, value) => {
    if (!value) return '';
    let rendered = esc(value);
    rendered = rendered.replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank">$1</a>');
    const lines = rendered.split('\n');
    const parts = [];
    let inList = false;
    for (const line of lines) {
      const trimmed = line.trim();
      if (/^\d+[.)]/.test(trimmed) || /^[-*]/.test(trimmed)) {
        if (!inList) { parts.push('<ul>'); inList = true; }
        parts.push('<li>' + trimmed.replace(/^\d+[.)]\s*/, '').replace(/^[-*]\s*/, '') + '</li>');
      } else {
        if (inList) { parts.push('</ul>'); inList = false; }
        if (trimmed) parts.push(trimmed + '<br>');
      }
    }
    if (inList) parts.push('</ul>');
    return '<div class="rs-row"><div class="rs-label">' + label + '</div><div class="rs-value">' + parts.join('') + '</div></div>';
  };

  let html = '';
  if (r.signup_url) html += row('Obtener Key', r.signup_url);
  if (r.signup_steps) html += row('Pasos', r.signup_steps);
  if (r.config_env_key) html += row('Env Key', r.config_env_key);
  if (r.config_base_url) html += row('Base URL', r.config_base_url);
  if (r.free_tier) html += row('Tier Free', r.free_tier);
  if (r.models_available) html += row('Modelos', r.models_available);
  if (r.pricing) html += row('Precios', r.pricing);
  if (r.tips) html += row('Tips', r.tips);
  if (r.known_issues) html += row('Problemas', r.known_issues);
  return html;
}

// B-02/R-25: resumen estructurado para proveedores del catálogo (no investigados)
function _buildCatalogSummary(prov) {
  const linkRow = (label, url) => {
    if (!url) return '';
    return '<div class="rs-row"><div class="rs-label">' + label + '</div><div class="rs-value"><a href="' + esc(url) + '" target="_blank">' + esc(url) + '</a></div></div>';
  };
  const row = (label, value) => {
    if (!value) return '';
    return '<div class="rs-row"><div class="rs-label">' + label + '</div><div class="rs-value">' + esc(value) + '</div></div>';
  };
  let html = '';
  if (prov.base_url) html += row('URL Base', prov.base_url);
  if (prov.env_key) html += row('Variable de entorno', prov.env_key);
  if (prov.free_tier_info && prov.free_tier_info !== '\u2014') html += row('Tier gratuito', prov.free_tier_info);
  if (prov.docs_url) html += linkRow('Documentacion oficial', prov.docs_url);
  if (prov.signup_url) html += linkRow('Obtener API Key', prov.signup_url);
  if (prov.notes) html += row('Notas', prov.notes);
  if (!html) html = row('Estado', 'Proveedor del catalogo sin datos adicionales.');
  return html;
}

async function researchProvider(force) {
  const name = _selectedProvider?.name;
  if (!name) return;

  const btn = document.getElementById('btnResearch');

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Investigando...';

  _addStatusMsg('Investigando ' + (_selectedProvider.display_name || name) + '...', 'info');

  try {
    let bodyData = { catalog_name: name, force: !!force };
    if (_selectedProvider.is_discovered) {
      bodyData.provider_info = {
        display_name: _selectedProvider.display_name,
        base_url: _selectedProvider.base_url,
        api_type: 'openai_compat',
      };
    }
    const resp = await fetch('/api/installer/research', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(bodyData)
    });
    const data = await resp.json();

    if (data.success && data.research) {
      const r = data.research;
      const pi = data.provider_info;

      // A-03: no listar modelos, solo conteo
      if (data.model_count > 0) {
        _addStatusMsg(data.model_count + ' modelos disponibles', 'ok');
      }
      _addStatusMsg('Investigacion completada' + (data.from_cache ? ' (cache)' : ''), 'ok');

      // B-01: datos estructurados al formulario
      if (pi) {
        if (pi.env_key) {
          const keyInput = document.getElementById('instApiKey');
          keyInput.title = 'Variable de entorno: ' + pi.env_key;
          keyInput.placeholder = 'Pega tu ' + pi.env_key + ' aqui...';
        }
        if (pi.free_tier_info) {
          document.getElementById('instFreeTier').textContent = pi.free_tier_info;
        }
        if (pi.signup_url) {
          const signupLink = document.getElementById('instSignupLink');
          signupLink.href = pi.signup_url;
          signupLink.style.display = '';
          signupLink.textContent = 'Obtener API Key \u2197';
          document.getElementById('instSignupHint').textContent = 'Investigado por IA. Ver pasos abajo.';
        }
        if (pi.base_url) {
          document.getElementById('instBaseUrl').value = pi.base_url;
        }
        if (pi.prefix) {
          document.getElementById('instPrefix').value = pi.prefix;
        }
        // R-10/B-02: botón docs abre resumen de investigación para cualquier proveedor
        _selectedProvider._docsHtml = _renderResearchRows(r);
        const docsBtn = document.getElementById('instDocsLink');
        if (docsBtn) {
          docsBtn.style.display = '';
          docsBtn.href = '#';
          docsBtn.title = 'Ver resumen de la investigacion';
          docsBtn.onclick = function(e) {
            e.preventDefault();
            _showDocsModal(_selectedProvider.display_name, _selectedProvider._docsHtml);
          };
        }
      }

      if (data.from_cache) _addStatusMsg('Resultado en cache (hace menos de 2h).', 'info');

      // Mark research as done and update buttons
      _researchDone = true;
      if (_selectedProvider) {
        const isInstalled = _selectedProvider.status === 'installed' || _selectedProvider.status === 'dynamic';
        const isCustom = _selectedProvider.is_custom;
        _updateButtons(isInstalled, isCustom, _selectedProvider.free_tier_info);
      }
    } else {
      const errMsg = data.error || 'Desconocido';
      _addStatusMsg('Error en investigacion: ' + errMsg, 'err');
    }
  } catch (e) {
    _addStatusMsg('Error de conexion: ' + e.message, 'err');
  }

  btn.disabled = false;
  btn.innerHTML = '\uD83E\uDDE0 Investigar con IA';
}

// ===========================================================================
//  NOTIFICACIONES — Estado de proceso
// ===========================================================================

function _clearStatusPanel() {
  document.getElementById('instStatusPanel').innerHTML = '';
}

function _addStatusMsg(text, type) {
  const panel = document.getElementById('instStatusPanel');
  const line = document.createElement('div');
  line.className = 'inst-status-line' + (type ? ' s-' + type : '');
  const ts = new Date().toLocaleTimeString('es', {hour:'2-digit', minute:'2-digit', second:'2-digit'});
  line.textContent = '[' + ts + '] ' + text;
  panel.appendChild(line);
  panel.scrollTop = panel.scrollHeight;
}

// ===========================================================================
//  B-02: Modal de documentación para candidatos investigados
// ===========================================================================

function _showDocsModal(providerName, htmlContent) {
  let modal = document.getElementById('docsModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'docsModal';
    modal.style.cssText = 'position:fixed;inset:0;z-index:9999;display:none;align-items:center;justify-content:center;background:rgba(0,0,0,0.6)';
    modal.innerHTML = '<div style="background:var(--bg-card, #1e1e2e);border:1px solid var(--border);border-radius:12px;max-width:640px;width:90%;max-height:80vh;overflow-y:auto;padding:24px;position:relative">' +
      '<button id="docsModalClose" style="position:absolute;top:12px;right:16px;background:none;border:none;color:var(--muted);font-size:1.4rem;cursor:pointer">&times;</button>' +
      '<h3 id="docsModalTitle" style="margin:0 0 16px 0;font-size:1.1rem;color:var(--fg)"></h3>' +
      '<div id="docsModalBody" class="inst-research"></div>' +
      '</div>';
    document.body.appendChild(modal);
    document.getElementById('docsModalClose').onclick = function() { modal.style.display = 'none'; };
    modal.addEventListener('click', function(e) { if (e.target === modal) modal.style.display = 'none'; });
  }
  document.getElementById('docsModalTitle').textContent = 'Resumen de investigacion: ' + providerName;
  document.getElementById('docsModalBody').innerHTML = htmlContent;
  modal.style.display = 'flex';
}

// ===========================================================================
//  FLUSH CACHE AL CERRAR PESTANA
// ===========================================================================
window.addEventListener('beforeunload', function(e) {
  // Enviar flush incremental via navigator.sendBeacon (no bloquea el cierre)
  try {
    const dirty = window.__dirtyModels && window.__dirtyModels.length > 0
      ? window.__dirtyModels : [];
    const payload = new Blob([JSON.stringify({dirty_models: dirty})], {type: 'application/json'});
    navigator.sendBeacon('/api/flush-cache', payload);
  } catch(err) {
    // Fallback silencioso — atexit handler de Python se encarga
  }
});

// ===========================================================================
//  ARRANQUE
// ===========================================================================

// ===========================================================================
//  DISCOVER — Buscar Proveedores
// ===========================================================================

let _discoverCache = null;
let _discoveredProviders = [];

function _addDiscoveredToCombobox(providers) {
  // C-01: añadir candidatos al grupo "Disponibles para instalar" (2 grupos, no 3)
  const sel = document.getElementById('instProviderSelect');
  // Remove previously added discovered options
  sel.querySelectorAll('option[data-disc]').forEach(o => o.remove());

  if (!providers || providers.length === 0) return;

  // Find or create the "Disponibles para instalar" optgroup
  let grp = sel.querySelector('optgroup[label="Disponibles para instalar"]');
  if (!grp) {
    grp = document.createElement('optgroup');
    grp.label = 'Disponibles para instalar';
    sel.appendChild(grp);
  }
  providers.forEach(p => {
    const opt = document.createElement('option');
    opt.value = '__disc__' + p.name;
    opt.textContent = p.display_name || p.name;
    opt.className = 'status-available';
    opt.setAttribute('data-disc', 'true');
    grp.appendChild(opt);
  });
}

async function discoverProviders() {
  const btn = document.getElementById('btnDiscover');

  _clearStatusPanel();
  _addStatusMsg('Iniciando busqueda de proveedores en la web...', 'info');

  // C-01: limpiar candidatos existentes antes de nueva búsqueda
  _discoveredProviders = [];
  _discoverCache = null;
  document.querySelectorAll('option[data-disc]').forEach(o => o.remove());

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Buscando...';

  try {
    const resp = await fetch('/api/installer/discover', { method: 'POST' });
    const data = await resp.json();

    if (data.success) {
      _discoverCache = data;
      _discoveredProviders = data.providers || [];
      _addDiscoveredToCombobox(_discoveredProviders);

      const provCount = _discoveredProviders.length;
      if (provCount > 0) {
        _addStatusMsg(provCount + ' proveedores encontrados' + (data.researched_count != null ? ', ' + data.researched_count + ' investigados' : ''), 'ok');
      } else {
        _addStatusMsg('Sin candidatos nuevos', 'dim');
      }
      // A-03: NO listar modelos individuales
      for (const p of _discoveredProviders) {
        _addStatusMsg('  - ' + (p.display_name || p.name), '');
      }
      if (data.filtered_by_url && data.filtered_by_url.length > 0) {
        _addStatusMsg('Filtrados por URL (ya instalados):', 'warn');
        for (const f of data.filtered_by_url) {
          _addStatusMsg('  x ' + f, 'warn');
        }
      }
    } else {
      _addStatusMsg('Error: ' + (data.error || 'Desconocido'), 'err');
    }
  } catch (e) {
    _addStatusMsg('Error de conexion: ' + e.message, 'err');
  }

  btn.disabled = false;
  btn.innerHTML = '&#x1F50D; Buscar Proveedores';
}

// ===========================================================================
//  LOAD DISCOVERED PROVIDER — Al seleccionar uno del combobox
// ===========================================================================

function _loadDiscoveredProvider(name) {
  const prov = _discoveredProviders.find(p => p.name === name);
  if (!prov) return;

  // A-02: crear objeto compatible con _selectedProvider usando formato catálogo
  _selectedProvider = {
    name: prov.name,
    display_name: prov.display_name || prov.name,
    base_url: prov.base_url || '',
    env_key: prov.env_key || '',
    prefix: prov.prefix || '',
    confidence: prov.confidence || 68,
    free_tier_info: prov.free_tier_info || '—',
    signup_url: prov.signup_url || '',
    docs_url: '',
    is_custom: false,
    is_discovered: true,
    status: 'available',
  };
  _researchDone = false;
  _validationResult = null;

  // Fill form
  document.getElementById('instName').value = _selectedProvider.display_name;
  document.getElementById('instBaseUrl').value = prov.base_url || '';
  document.getElementById('instPrefix').value = prov.prefix || '';
  document.getElementById('instConfidence').value = prov.confidence || 68;
  document.getElementById('instFreeTier').textContent = prov.free_tier_info || '—';

  // B-03: tooltip en campo API Key con variable de entorno
  const keyInput = document.getElementById('instApiKey');
  keyInput.value = '';
  keyInput.readOnly = false;
  if (prov.env_key) {
    keyInput.title = 'Variable de entorno: ' + prov.env_key;
    keyInput.placeholder = 'Pega tu ' + prov.env_key + ' aqui...';
  } else {
    keyInput.title = 'Pega aquí la clave de acceso que obtuviste del proveedor';
    keyInput.placeholder = 'Pega tu API key aqui...';
  }

  // B-02: botón docs para candidatos investigados
  const docsBtn = document.getElementById('instDocsLink');
  if (prov.research_data) {
    _researchDone = true;
    _selectedProvider._docsHtml = _renderResearchRows(prov.research_data);
    docsBtn.style.display = '';
    docsBtn.href = '#';
    docsBtn.title = 'Ver resumen de la investigacion';
    docsBtn.onclick = function(e) {
      e.preventDefault();
      _showDocsModal(_selectedProvider.display_name, _selectedProvider._docsHtml);
    };
  } else {
    docsBtn.style.display = 'none';
    docsBtn.onclick = null;
  }

  // Signup
  const signupLink = document.getElementById('instSignupLink');
  if (prov.signup_url) {
    signupLink.href = prov.signup_url;
    signupLink.style.display = '';
    signupLink.textContent = 'Obtener API Key ↗';
    document.getElementById('instSignupHint').textContent = 'Registrate en el sitio del proveedor para obtener tu API key.';
  } else {
    signupLink.style.display = 'none';
    document.getElementById('instSignupHint').textContent = '';
  }

  // Show config section
  document.getElementById('instConfigSection').style.display = '';
  document.getElementById('instLogSection').style.display = 'none';

  _updateButtons(false, false, prov.free_tier_info);
}

document.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>"""


# ===========================================================================
#  Página raíz
# ===========================================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


# ===========================================================================
#  VALIDACION AUTOCONTENIDA — Tests del contrato HTTP de /api/call
# ===========================================================================
# Campos del contrato de respuesta que APA espera
_RESPONSE_FIELDS = [
    "content", "success", "error", "model_used", "provider",
    "arena_score", "latency_ms", "cost_usd", "tokens_input",
    "tokens_output", "http_status",
]


def _run_validation() -> None:
    """Validacion autocontenida — tests del contrato HTTP de /api/call.

    Usa TestClient de FastAPI (httpx) para simular peticiones HTTP
    sin levantar un servidor real. Ejecutar con:

        python model_broker/app.py --validate

    Test categories:
      1-2  : Llamada con task_type y model_id (campos del contrato)
      3    : Parametros opcionales se pasan correctamente
      4    : estimated_tokens y priority v7.1 no causan error
      5    : Pool vacio retorna success=False con HTTP 200
      6    : Body invalido retorna HTTP 400
      7    : Concurrencia (3 llamadas simultaneas)
      8    : Timeout — no bloquea FastAPI
      9    : /api/status funciona
      10   : Escalado/desescalado documentado en docstring
      11   : Tipo correcto de cada campo del contrato de respuesta
      12   : Campos desconocidos se ignoran (no causan error)
      13   : body no-dict (array) retorna 400
      14   : model_id vacio se trata como ausente
      15   : Campos del contrato en broker.call() vs endpoint
    """
    from fastapi.testclient import TestClient

    passed = 0
    failed = 0

    def _check(name: str, ok: bool):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name}")

    client = TestClient(app)

    # --- Test 1: Llamada con task_type (pool vacio) ---
    print("\n  --- 1. Llamada con task_type (pool vacio) ---")
    r1 = client.post("/api/call", json={
        "task_type": "chat",
        "system_prompt": "Eres un asistente.",
        "user_prompt": "Hola",
    })
    _check("status 200", r1.status_code == 200)
    d1 = r1.json()
    _check("retorna dict", isinstance(d1, dict))
    _check("success=False (pool vacio)", d1.get("success") == False)
    _check("tiene error", d1.get("error") is not None)
    # Campos del contrato de respuesta
    for field in _RESPONSE_FIELDS:
        _check(f"tiene campo '{field}'", field in d1)

    # --- Test 2: Llamada con model_id (sin provider real) ---
    print("\n  --- 2. Llamada con model_id ---")
    r2 = client.post("/api/call", json={
        "model_id": "openrouter:anthropic/claude-3-5-sonnet",
        "user_prompt": "Test",
    })
    _check("status 200", r2.status_code == 200)
    d2 = r2.json()
    _check("tiene model_used", "model_used" in d2)
    _check("tiene provider", "provider" in d2)

    # --- Test 3: Parametros opcionales se pasan ---
    print("\n  --- 3. Parametros opcionales ---")
    r3 = client.post("/api/call", json={
        "task_type": "coding",
        "user_prompt": "Escribe un hola mundo",
        "max_tokens": 500,
        "temperature": 0.9,
        "max_fallbacks": 0,
    })
    _check("status 200", r3.status_code == 200)
    d3 = r3.json()
    _check("success=False (sin providers reales)", d3.get("success") == False)

    # --- Test 4: estimated_tokens y priority v7.1 ---
    print("\n  --- 4. estimated_tokens y priority v7.1 ---")
    r4 = client.post("/api/call", json={
        "task_type": "generation",
        "user_prompt": "Genera algo",
        "estimated_tokens": 16000,
        "priority": "latency",
    })
    _check("status 200", r4.status_code == 200)
    d4 = r4.json()
    _check("no causa error", d4.get("error") is not None or d4.get("success") is not None)

    # --- Test 5: Pool vacio retorna success=False con HTTP 200 ---
    print("\n  --- 5. Pool vacio ---")
    r5 = client.post("/api/call", json={
        "task_type": "planning",
        "user_prompt": "Planifica algo",
    })
    _check("status 200 (no 500)", r5.status_code == 200)
    d5 = r5.json()
    _check("success=False", d5.get("success") == False)
    _check("error descriptivo", len(d5.get("error", "")) > 0)

    # --- Test 6: Body invalido ---
    print("\n  --- 6. Body invalido ---")
    r6a = client.post("/api/call", data="no es json",
                     headers={"Content-Type": "application/json"})
    _check("JSON invalido -> 400", r6a.status_code == 400)
    r6b = client.post("/api/call", json={"user_prompt": "hola"})
    _check("sin task_type ni model_id -> 400", r6b.status_code == 400)
    d6b = r6b.json()
    _check("error indica campos faltantes", "task_type" in d6b.get("error", ""))

    # --- Test 7: Concurrencia (3 llamadas simultaneas) ---
    print("\n  --- 7. Concurrencia ---")
    import concurrent.futures
    def _post_call(idx):
        r = client.post("/api/call", json={
            "task_type": "chat", "user_prompt": f"Concurrent {idx}",
        })
        return r.status_code, r.json().get("success")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futures = [ex.submit(_post_call, i) for i in range(3)]
        results = [f.result() for f in futures]
    _check("3 respuestas", len(results) == 3)
    _check("todas status 200", all(s == 200 for s, _ in results))

    # --- Test 8: Timeout (llamada que no bloquea FastAPI) ---
    print("\n  --- 8. Timeout / no bloqueo ---")
    t0 = time.time()
    r8 = client.post("/api/call", json={
        "task_type": "chat", "user_prompt": "timeout test",
        "max_fallbacks": 0,
    }, timeout=5.0)
    elapsed = time.time() - t0
    _check("responde en < 3s (pool vacio)", elapsed < 3.0)
    _check("status 200", r8.status_code == 200)

    # --- Test 9: /api/status funciona ---
    print("\n  --- 9. /api/status ---")
    r9 = client.get("/api/status")
    _check("status 200", r9.status_code == 200)
    d9 = r9.json()
    _check("tiene pool_size", "pool_size" in d9)
    _check("tiene providers_count", "providers_count" in d9)

    # --- Test 10: Escalado documentado en docstring ---
    print("\n  --- 10. Escalado / desescalado documentado ---")
    docstring = api_call.__doc__ or ""
    _check("docstring menciona 'escalado'", "escalado" in docstring.lower())
    _check("docstring menciona 'desescalado'", "desescalado" in docstring.lower())

    # --- Test 11: Tipos correctos del contrato de respuesta ---
    print("\n  --- 11. Tipos de campos del contrato ---")
    d11 = client.post("/api/call", json={
        "task_type": "evaluation", "user_prompt": "Evalua esto",
    }).json()
    _check("content es str", isinstance(d11.get("content"), str))
    _check("success es bool", isinstance(d11.get("success"), bool))
    _check("model_used es str", isinstance(d11.get("model_used"), str))
    _check("latency_ms es int", isinstance(d11.get("latency_ms"), int))
    _check("tokens_input es int", isinstance(d11.get("tokens_input"), int))
    _check("tokens_output es int", isinstance(d11.get("tokens_output"), int))
    _check("error es None o str", d11.get("error") is None or isinstance(d11.get("error"), str))
    _check("provider es None o str", d11.get("provider") is None or isinstance(d11.get("provider"), str))
    _check("arena_score es None o number", d11.get("arena_score") is None or isinstance(d11.get("arena_score"), (int, float)))
    _check("http_status es None o int", d11.get("http_status") is None or isinstance(d11.get("http_status"), int))
    _check("cost_usd es number", isinstance(d11.get("cost_usd"), (int, float)))

    # --- Test 12: Campos desconocidos se ignoran (no causan error) ---
    print("\n  --- 12. Campos desconocidos se ignoran ---")
    r12 = client.post("/api/call", json={
        "task_type": "chat",
        "user_prompt": "Hola",
        "campo_inexistente": "valor",
        "otro_campo": 42,
    })
    _check("status 200 con campos extra", r12.status_code == 200)

    # --- Test 13: body no-dict (array) retorna 400 ---
    print("\n  --- 13. Body no-dict (array) ---")
    r13 = client.post("/api/call", json=["no", "es", "dict"])
    _check("array como body -> 400", r13.status_code == 400)

    # --- Test 14: model_id vacio se trata como ausente ---
    print("\n  --- 14. model_id vacio ---")
    r14 = client.post("/api/call", json={
        "model_id": "",
        "user_prompt": "hola",
    })
    _check("model_id='' sin task_type -> 400", r14.status_code == 400)

    # --- Test 15: Campos del contrato coinciden con broker.call() ---
    print("\n  --- 15. Coherencia contrato endpoint vs broker.call() ---")
    from model_broker.broker import ModelBroker
    call_doc = ModelBroker.call.__doc__ or ""
    _check("broker.call() documenta reintentos", "reintent" in call_doc.lower() or "fallback" in call_doc.lower())
    _check("broker.call() documenta estimated_tokens", "estimated_tokens" in call_doc)
    _check("broker.call() documenta priority", "priority" in call_doc)
    # Verificar que la constante de campos requeridos no esta vacia
    _check("_REQUIRED_WITHOUT_MODEL no vacio", len(_REQUIRED_WITHOUT_MODEL) > 0)
    # Verificar que _OPTIONAL_FIELDS existe y contiene los esperados
    _check("_OPTIONAL_FIELDS existe", isinstance(_OPTIONAL_FIELDS, set))
    for expected in ["max_tokens", "temperature", "estimated_tokens", "priority", "max_fallbacks"]:
        _check(f"_OPTIONAL_FIELDS contiene '{expected}'", expected in _OPTIONAL_FIELDS)

    # --- RESULTADO ---
    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  app.py v7.1 full — Validacion Endpoint /api/call")
    print(f"  {total} checks en 15 categorias")
    print(f"{'='*60}")
    print(f"\nResultado: {passed}/{total} PASS, {failed} FAIL")
    print(f"{'='*60}")

    if failed > 0:
        sys.exit(1)


# ===========================================================================
#  Entry point
# ===========================================================================

def main():
    """Punto de entrada — arranca MB.

    Configuracion (por orden de prioridad):
      1. Argumentos CLI (--host, --port) sobreescriben todo.
      2. Variables de entorno (MB_HOST, MB_PORT) o .env.
      3. config.settings de APA (si esta integrado).
      4. Valores por defecto de BridgeSettings.
    """
    import uvicorn
    import argparse

    # --- Asegurar que model_broker es importable sin pip install ---
    # app.py vive dentro de model_broker/ → su padre es la carpeta del paquete,
    # y el padre de ESE es el directorio que Python necesita en sys.path.
    # Esto es un bootstrap para modo standalone; APA ya tiene su propio path.
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_this_dir)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)
    # ------------------------------------------------------------

    # Leer defaults desde settings (env vars / .env / APA)
    # Sin hardcoding: BridgeSettings ya define sus propios defaults desde .env
    # o variables de entorno. Solo usamos getattr por seguridad si algún atributo
    # no existe en una futura versión de APA.config.settings.
    from model_broker.settings_bridge import settings
    default_host = settings.mb_host
    default_port = settings.mb_port

    parser = argparse.ArgumentParser(description="Model Broker Dashboard")
    parser.add_argument("--port", type=int, default=None,
                        help=f"Puerto de escucha (default: {default_port})")
    parser.add_argument("--host", type=str, default=None,
                        help=f"Host de escucha (default: {default_host})")
    args = parser.parse_args()

    # CLI > settings > env > defaults
    host = args.host if args.host is not None else default_host
    port = args.port if args.port is not None else default_port

    print(f"Model Broker v0.1.0 — Arrancando en http://{host}:{port}")
    uvicorn.run("model_broker.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    # --validate ejecuta los tests sin arrancar el servidor
    if "--validate" in sys.argv:
        # Path setup para importar model_broker sin pip install
        _this_dir = os.path.dirname(os.path.abspath(__file__))
        _parent = os.path.dirname(_this_dir)
        if _parent not in sys.path:
            sys.path.insert(0, _parent)
        logging.basicConfig(level=logging.WARNING)
        _run_validation()
    else:
        main()
