# model_broker/settings_bridge.py
# Configuracion independiente de Model Broker.
# Lee todos los valores de su propio .env o de variables de entorno.
# No depende de ningun proyecto externo.

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class BridgeSettings:
    """Configuracion de Model Broker.

    Todos los valores se leen de variables de entorno (.env o sistema).
    Incluye las claves de todos los proveedores y la configuracion de MB.
    """

    # --- Valores por defecto para levantamiento del dashboard MB ---
    _DEFAULT_MB_HOST = "0.0.0.0"
    _DEFAULT_MB_PORT = 8100
    _DEFAULT_LOG_LEVEL = "INFO"

    def __init__(self):
        # API keys por proveedor
        self.openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
        self.anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")
        self.openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
        self.groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
        self.github_token: str = os.environ.get("GITHUB_TOKEN", "")
        self.together_api_key: str = os.environ.get("TOGETHER_API_KEY", "")
        self.fireworks_api_key: str = os.environ.get("FIREWORKS_API_KEY", "")
        self.cerebras_api_key: str = os.environ.get("CEREBRAS_API_KEY", "")
        self.siliconflow_api_key: str = os.environ.get("SILICONFLOW_API_KEY", "")
        self.sambanova_api_key: str = os.environ.get("SAMBANOVA_API_KEY", "")
        self.google_api_key: str = os.environ.get("GOOGLE_API_KEY", "")
        self.deepseek_api_key: str = os.environ.get("DEEPSEEK_API_KEY", "")
        self.mistral_api_key: str = os.environ.get("MISTRAL_API_KEY", "")
        self.novita_api_key: str = os.environ.get("NOVITA_API_KEY", "")
        self.cloudflare_api_token: str = os.environ.get("CLOUDFLARE_API_TOKEN", "")
        self.cf_account_id: str = os.environ.get("CF_ACCOUNT_ID", "")
        self.cohere_api_key: str = os.environ.get("COHERE_API_KEY", "")
        self.HF_TOKEN: str = os.environ.get("HF_TOKEN", "")

        # Arena
        self.use_arena_rankings: bool = True
        self.arena_cache_ttl_hours: int = 24
        self.arena_api_timeout_sec: float = 1.5
        self.arena_elite_threshold: int = 1250
        self.arena_task_mapping: dict = {
            "planning": "hard_prompts",
            "generation": "coding",
            "correction": "coding",
            "evaluation": "math",
        }

        # Ollama
        self.ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

        # Router
        self.default_quality_mode: str = "balanced"
        self.log_level: str = os.environ.get("LOG_LEVEL", self._DEFAULT_LOG_LEVEL)
        self.provider_priority: str = os.environ.get(
            "PROVIDER_PRIORITY",
            "cerebras,gemini,siliconflow,deepseek,mistral,sambanova,"
            "openrouter,together,fireworks,groq,github,anthropic,openai,"
            "ollama,huggingface,novita,cloudflare,cohere"
        )

        # Usage tracking
        self.usage_db_path: str = os.environ.get("USAGE_DB_PATH", "")

        # --- Levantamiento del dashboard MB ---
        self.mb_host: str = os.environ.get("MB_HOST", self._DEFAULT_MB_HOST)
        self.mb_port: int = int(os.environ.get("MB_PORT", str(self._DEFAULT_MB_PORT)))

        # Flag
        self.env_file_found: bool = False


def _find_env_file() -> Optional[str]:
    """Busca .env en ubicaciones logicas y carga sus variables al entorno.

    Prioridad:
      1. Raiz del paquete model_broker (el .env propio de MB)
      2. CWD
      3. Directorios padre ascendentes

    Usa try/open en vez de is_file() para mayor robustez en Windows
    (is_file() puede fallar por permisos, antivirus, o cache .pyc obsoleto).
    """
    candidates = []

    # PRIORIDAD 1: Raiz del paquete model_broker (el .env propio de MB)
    this_dir = Path(__file__).resolve().parent
    candidates.append(("MB_ROOT", this_dir / ".env"))

    # CWD
    candidates.append(("CWD", Path.cwd() / ".env"))

    # Padre de model_broker
    candidates.append(("MB_PARENT", this_dir.parent / ".env"))
    candidates.append(("MB_GRANDPARENT", this_dir.parent.parent / ".env"))

    # Subiendo desde CWD
    current = Path.cwd()
    for i in range(6):
        candidates.append((f"CWD_UP_{i}", current / ".env"))
        parent = current.parent
        if parent == current:
            break
        current = parent

    seen = set()
    for label, candidate in candidates:
        try:
            resolved = str(candidate.resolve())
        except Exception as e:
            logger.debug("settings_bridge: candidato %s: resolve() error: %s", label, e)
            continue
        if resolved in seen:
            continue
        seen.add(resolved)

        # Usar try/open en vez de is_file() — mas robusto en Windows
        try:
            with open(resolved, "r", encoding="utf-8-sig") as f:
                f.readline()
            # Archivo legible — cargar sus variables
            logger.debug("settings_bridge: .env encontrado en %s: %s", label, resolved)
            _load_dotenv(Path(resolved))
            return resolved
        except FileNotFoundError:
            continue
        except PermissionError:
            continue
        except Exception as e:
            logger.debug("settings_bridge: candidato %s: error: %s", label, e)
            continue

    logger.debug("settings_bridge: ningun .env encontrado en %d candidatos", len(seen))
    return None


def _load_dotenv(env_path: Path) -> int:
    """Carga un fichero .env simple (lineas KEY=VALUE, ignora # y vacias).

    Usa utf-8-sig para manejar BOM automaticamente.
    Retorna el numero de claves cargadas.
    """
    loaded = 0
    try:
        with open(env_path, "r", encoding="utf-8-sig") as f:
            for line_num, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("\"'")
                if not key:
                    continue
                # No sobreescribir variables ya definidas en el entorno
                if key not in os.environ:
                    os.environ[key] = value
                    loaded += 1
    except Exception as e:
        logger.warning("Error leyendo %s: %s", env_path, e)
    return loaded


def _create_settings() -> BridgeSettings:
    """Crea un BridgeSettings leyendo .env si existe."""
    env_path = _find_env_file()
    s = BridgeSettings()
    s.env_file_found = env_path is not None
    if env_path:
        logger.info("settings_bridge: .env cargado desde %s", env_path)
    else:
        logger.info("settings_bridge: sin .env, usando variables de entorno")
    # Reconstruir con los valores del entorno (ya actualizados por _load_dotenv)
    return _build_from_env(s)


def _build_from_env(s: BridgeSettings) -> BridgeSettings:
    """Actualiza un BridgeSettings leyendo del entorno actual.

    Solo actualiza atributos que tengan valor en el entorno (no sobreescribe
    con cadenas vacias).
    """
    mapping = {
        "openrouter_api_key": "OPENROUTER_API_KEY",
        "anthropic_api_key": "ANTHROPIC_API_KEY",
        "openai_api_key": "OPENAI_API_KEY",
        "groq_api_key": "GROQ_API_KEY",
        "github_token": "GITHUB_TOKEN",
        "together_api_key": "TOGETHER_API_KEY",
        "fireworks_api_key": "FIREWORKS_API_KEY",
        "cerebras_api_key": "CEREBRAS_API_KEY",
        "siliconflow_api_key": "SILICONFLOW_API_KEY",
        "sambanova_api_key": "SAMBANOVA_API_KEY",
        "google_api_key": "GOOGLE_API_KEY",
        "deepseek_api_key": "DEEPSEEK_API_KEY",
        "mistral_api_key": "MISTRAL_API_KEY",
        "novita_api_key": "NOVITA_API_KEY",
        "cloudflare_api_token": "CLOUDFLARE_API_TOKEN",
        "cf_account_id": "CF_ACCOUNT_ID",
        "cohere_api_key": "COHERE_API_KEY",
        "HF_TOKEN": "HF_TOKEN",
        "ollama_base_url": "OLLAMA_BASE_URL",
        "mb_host": "MB_HOST",
        "mb_port": "MB_PORT",
        "log_level": "LOG_LEVEL",
    }
    for attr, env_key in mapping.items():
        val = os.environ.get(env_key, "")
        if val:
            # mb_port es entero
            if attr == "mb_port":
                try:
                    setattr(s, attr, int(val))
                except (ValueError, TypeError):
                    pass
            else:
                setattr(s, attr, val)
    return s


# Singleton: configuracion propia de MB, leida de .env o entorno.
settings = _create_settings()
