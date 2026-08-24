# model_broker/__init__.py
# API publica del paquete model_broker.
#
# Uso desde cualquier aplicacion consumidora:
#   from model_broker import (
#       ModelBroker,          # Orquestador central (singleton)
#       settings,             # BridgeSettings (config desde .env / env vars)
#       normalize_model_id,   # Normalizacion de IDs de modelo
#       canonical_name,       # Nombre canonico para Arena lookup
#       FALSELY_FREE_MODELS,  # Set de modelos falsamente gratuitos
#       provider_manager,     # ProviderManager singleton
#       pool,                 # Pool singleton
#       get_arena_score,      # Score Arena por modelo
#       mark_available,       # model_health: marcar modelo OK
#       mark_failed,          # model_health: marcar modelo fallido
#       register_callback,    # notifications: registrar callback
#       notify,               # notifications: emitir evento
#   )

# --- settings bridge ---
from model_broker.settings_bridge import settings

# --- normalizer ---
from model_broker.normalizer import (
    normalize_model_id,
    canonical_name,
    FALSELY_FREE_MODELS,
)

# --- notifications (event bus) ---
from model_broker.notifications import (
    notify,
    register_callback,
    EVT_HEALTH_MODEL_VERIFIED,
    EVT_HEALTH_MODEL_FAILED,
    EVT_HEALTH_MODEL_RATE_LIMITED,
    EVT_HEALTH_MODEL_REMOVED,
    EVT_HEALTH_FLUSH_DISK,
    EVT_HEALTH_CACHE_LOADED,
    EVT_HEALTH_CYCLE_START,
    EVT_HEALTH_CYCLE_END,
    EVT_SYSTEM_SHUTDOWN,
    EVT_ARENA_CACHE_LOADED,
    EVT_ARENA_REFRESH_START,
    EVT_ARENA_REFRESH_COMPLETE,
    EVT_ARENA_REFRESH_FAILED,
)

# --- broker (orquestador) ---
from model_broker.broker import ModelBroker

# --- providers (lazy para evitar I/O al importar) ---
# provider_manager se inicializa al acceder por primera vez.
# from model_broker.providers import provider_manager  # lazy: usar ModelBroker().provider_manager

# --- pool ---
# from model_broker.pool import pool  # lazy: usar ModelBroker().pool

# --- arena_fetcher ---
# from model_broker.arena_fetcher import get_score_for_model  # lazy: usar ModelBroker().arena

# --- model_health ---
# from model_broker.model_health import (mark_available, mark_failed, ...)  # lazy: importar directamente

__version__ = "0.1.0"
__all__ = [
    "ModelBroker",
    "settings",
    "normalize_model_id",
    "canonical_name",
    "FALSELY_FREE_MODELS",
    "notify",
    "register_callback",
    # Eventos
    "EVT_HEALTH_MODEL_VERIFIED",
    "EVT_HEALTH_MODEL_FAILED",
    "EVT_HEALTH_MODEL_RATE_LIMITED",
    "EVT_HEALTH_MODEL_REMOVED",
    "EVT_HEALTH_FLUSH_DISK",
    "EVT_HEALTH_CACHE_LOADED",
    "EVT_HEALTH_CYCLE_START",
    "EVT_HEALTH_CYCLE_END",
    "EVT_SYSTEM_SHUTDOWN",
    "EVT_ARENA_CACHE_LOADED",
    "EVT_ARENA_REFRESH_START",
    "EVT_ARENA_REFRESH_COMPLETE",
    "EVT_ARENA_REFRESH_FAILED",
]


# --- Validacion atomica ---
if __name__ == "__main__":
    # Verificar que todos los simbolos de __all__ son importables
    import model_broker as mb
    missing = []
    for name in mb.__all__:
        if not hasattr(mb, name):
            missing.append(name)
    assert not missing, f"Simbolos faltantes en __all__: {missing}"
    # Verificar version
    assert mb.__version__ == "0.1.0", f"Version incorrecta: {mb.__version__}"
    # Verificar que ModelBroker es una clase
    assert isinstance(mb.ModelBroker, type), "ModelBroker no es una clase"
    print("ATOMO 3 __INIT__.PY: PASS")