# model_broker/provider_installer.py
# Sistema de instalacion automatica de proveedores para Model Broker.
#
# Proporciona:
#   - Catalogo exhaustivo de proveedores conocidos agrupados por tipo de API
#   - DynamicProvider: clase universal que se adapta a cualquier formato de API
#   - ProviderInstaller: validacion de keys, registro automatico, persistencia
#   - Carga automatica de proveedores dinamicos al arrancar
#
# Tipos de API soportados:
#   - openai_compat: GET /models + POST /chat/completions (90% de proveedores)
#   - anthropic: x-api-key, POST /messages, formato response diferente
#   - gemini: ?key= auth, POST /models/{id}:generateContent, conversion de mensajes
#   - ollama: Local, sin auth, /api/tags, /api/chat con stream:false
#   - cloudflare_static: Lista estatica de modelos, URL con account_id
#   - cohere: GET /models → "models" key, chat en dominio diferente

import json
import sys
import time
import logging
import os
import re
import requests
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

logger = logging.getLogger("model_broker.installer")


def _find_project_data_dir() -> Path:
    """Encuentra el directorio data/ del proyecto Model Broker."""
    this_dir = Path(__file__).resolve().parent
    return this_dir / "data"


# ============================================================================
# CATALOGO DE PROVEEDORES CONOCIDOS
# ============================================================================

PROVIDER_CATALOG = {
    "openai_compat": {
        "label": "OpenAI-Compatible",
        "description": "API estandar: GET /models + POST /chat/completions. Auth: Bearer token.",
        "providers": [
            # ---- Ya integrados ----
            {
                "name": "openrouter", "display_name": "OpenRouter",
                "base_url": "https://openrouter.ai/api/v1",
                "env_key": "OPENROUTER_API_KEY", "prefix": "OPR",
                "confidence": 70,
                "docs_url": "https://openrouter.ai/docs/quickstart",
                "signup_url": "https://openrouter.ai/settings/keys",
                "free_tier_info": "Modelos con sufijo :free (rotan). Otros requieren credito.",
                "notes": "Agregador multi-proveedor con routing inteligente. Precios en pricing.prompt/completion. Free models rotan y cache se vuelve stale rapidamente.",
            },
            {
                "name": "openai", "display_name": "OpenAI",
                "base_url": "https://api.openai.com/v1",
                "env_key": "OPENAI_API_KEY", "prefix": "OAI",
                "confidence": 90,
                "docs_url": "https://platform.openai.com/docs/api-reference/chat",
                "signup_url": "https://platform.openai.com/api-keys",
                "free_tier_info": "No tiene tier gratuito. API nativa del fabricante.",
                "notes": "GPT-4o, GPT-4o-mini, o1, o3, o4-mini. API nativa, maxima fiabilidad (confidence=90). Filtra modelos embedding/dall-e automaticamente.",
            },
            {
                "name": "groq", "display_name": "Groq",
                "base_url": "https://api.groq.com/openai/v1",
                "env_key": "GROQ_API_KEY", "prefix": "GRQ",
                "confidence": 70,
                "docs_url": "https://console.groq.com/docs/api-reference#chat",
                "signup_url": "https://console.groq.com/keys",
                "free_tier_info": "Tier gratuito generoso con rate limits. Todos los modelos son free.",
                "notes": "Inferencia ultra-rapida (LPU). Modelos: Llama 3.3 70B, Mixtral, Gemma2. Context field: context_window.",
                "context_field": "context_window",
            },
            {
                "name": "cerebras", "display_name": "Cerebras",
                "base_url": "https://api.cerebras.ai/v1",
                "env_key": "CEREBRAS_API_KEY", "prefix": "CBS",
                "confidence": 72,
                "docs_url": "https://inference.cerebras.ai/docs",
                "signup_url": "https://cloud.cerebras.ai/",
                "free_tier_info": "1M tokens/dia gratis. OpenAI-compatible.",
                "notes": "Inferencia ultra-rapida (2,600+ tokens/seg). Modelo principal: Llama 3.3 70B.",
            },
            {
                "name": "github", "display_name": "GitHub Models",
                "base_url": "https://models.inference.ai.azure.com",
                "env_key": "GITHUB_TOKEN", "prefix": "GTH",
                "confidence": 70,
                "docs_url": "https://docs.github.com/en/github-models",
                "signup_url": "https://github.com/settings/tokens",
                "free_tier_info": "Modelos Phi-3, Mistral, Llama gratuitos con GitHub token.",
                "notes": "Usa IDs tipo azureml:// que requieren traduccion. Token de GitHub personal.",
            },
            {
                "name": "together", "display_name": "Together AI",
                "base_url": "https://api.together.xyz/v1",
                "env_key": "TOGETHER_API_KEY", "prefix": "TGT",
                "confidence": 70,
                "docs_url": "https://docs.together.ai/reference/chat-completions-1",
                "signup_url": "https://api.together.xyz/settings/api-keys",
                "free_tier_info": "Tier gratuito eliminado (julio 2025). Requiere $5+ en creditos.",
                "notes": "Modelos open-source de alta calidad. El free tier fue removido recientemente.",
            },
            {
                "name": "fireworks", "display_name": "Fireworks AI",
                "base_url": "https://api.fireworks.ai/inference/v1",
                "env_key": "FIREWORKS_API_KEY", "prefix": "FWR",
                "confidence": 70,
                "docs_url": "https://docs.fireworks.ai/api-reference/post-chat-completions",
                "signup_url": "https://fireworks.ai/account/api-keys",
                "free_tier_info": "$1 credito gratuito al registro. Algunos modelos free.",
                "notes": "Modelos: Llama 3.1, Mixtral, Qwen2.5. Despliegue rapido.",
            },
            {
                "name": "huggingface", "display_name": "HuggingFace",
                "base_url": "https://router.huggingface.co/v1",
                "env_key": "HF_TOKEN", "prefix": "HFG",
                "confidence": 65,
                "docs_url": "https://huggingface.co/docs/api-inference/tasks/chat-completion",
                "signup_url": "https://huggingface.co/settings/tokens",
                "free_tier_info": "$0.10/mes en creditos. Serverless Inference API.",
                "notes": "Router HF con miles de modelos. Usa router.huggingface.co para chat completions.",
            },
            {
                "name": "deepseek", "display_name": "DeepSeek",
                "base_url": "https://api.deepseek.com",
                "env_key": "DEEPSEEK_API_KEY", "prefix": "DSK",
                "confidence": 90,
                "docs_url": "https://platform.deepseek.com/api-docs",
                "signup_url": "https://platform.deepseek.com/api_keys",
                "free_tier_info": "5M tokens gratis al registrarse. API nativa del fabricante.",
                "notes": "Modelos: deepseek-v3, deepseek-r1, deepseek-coder. API nativa (confidence=90). Sin sufijo /v1 en base_url.",
                "is_free_default": False,
            },
            {
                "name": "mistral", "display_name": "Mistral AI",
                "base_url": "https://api.mistral.ai/v1",
                "env_key": "MISTRAL_API_KEY", "prefix": "MIS",
                "confidence": 90,
                "docs_url": "https://docs.mistral.ai/api/#tag/chat",
                "signup_url": "https://console.mistral.ai/api-keys/",
                "free_tier_info": "Plan Experiment: 1B tokens/mes gratis. Requiere verificacion SMS. 2 RPM.",
                "notes": "API nativa del fabricante (confidence=90). Modelos: Mistral Large, Medium, Small, Codestral.",
            },
            {
                "name": "sambanova", "display_name": "SambaNova",
                "base_url": "https://api.sambanova.ai/v1",
                "env_key": "SAMBANOVA_API_KEY", "prefix": "SBN",
                "confidence": 70,
                "docs_url": "https://docs.sambanova.ai/cloud/",
                "signup_url": "https://cloud.sambanova.ai/",
                "free_tier_info": "$5 creditos al registro + acceso persistente gratuito.",
                "notes": "Modelos: Llama 3.3 70B, DeepSeek-V3.1, Llama 4 Maverick. Compilacion especializada.",
            },
            {
                "name": "siliconflow", "display_name": "SiliconFlow",
                "base_url": "https://api.siliconflow.com/v1",
                "env_key": "SILICONFLOW_API_KEY", "prefix": "SFL",
                "confidence": 68,
                "docs_url": "https://docs.siliconflow.cn/api-reference/chat-completions",
                "signup_url": "https://cloud.siliconflow.cn/account/ak",
                "free_tier_info": "200M tokens/mes gratis. Rate limits generosos.",
                "notes": "Modelos: Qwen2.5-72B, DeepSeek-V3. Proveedor chino con buena disponibilidad. Rate-limited gratis.",
            },
            {
                "name": "novita", "display_name": "Novita AI",
                "base_url": "https://api.novita.ai/openai",
                "env_key": "NOVITA_API_KEY", "prefix": "NVT",
                "confidence": 68,
                "docs_url": "https://docs.novita.ai/docs/model-api/chat-completion",
                "signup_url": "https://novita.ai/settings/manage-api-key",
                "free_tier_info": "$0.50-$1 creditos al registro. Modelos de bajo costo.",
                "notes": "ATENCION: El endpoint /models esta en /v1/models (no /models). Precios en formato input_token_price_per_m (no pricing.prompt). DeepSeek V3 Turbo, Qwen3-Coder, GLM-4.5/4.7.",
                "models_endpoint": "/v1/models",
                "chat_endpoint": "/v1/chat/completions",
            },
            {
                "name": "cohere", "display_name": "Cohere",
                "base_url": "https://api.cohere.com/v1",
                "env_key": "COHERE_API_KEY", "prefix": "COH",
                "confidence": 70,
                "docs_url": "https://docs.cohere.com/reference/chat",
                "signup_url": "https://dashboard.cohere.com/api-keys",
                "free_tier_info": "1,000 llamadas/mes en Trial. Command R+ y Command R disponibles.",
                "notes": "ATENCION: La clave de respuesta es 'models' (no 'data') y el ID del modelo esta en 'name' (no 'id'). El chat/completions usa dominio api.cohere.ai (diferente de api.cohere.com).",
                "api_type_override": "cohere",
            },
            {
                "name": "cloudflare", "display_name": "Cloudflare Workers AI",
                "base_url": "https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1",
                "env_key": "CLOUDFLARE_API_TOKEN", "prefix": "CFL",
                "confidence": 68,
                "docs_url": "https://developers.cloudflare.com/workers-ai/models/",
                "signup_url": "https://dash.cloudflare.com/profile/api-tokens",
                "free_tier_info": "10K neurons/dia gratis. 14 modelos oficiales.",
                "notes": "ATENCION: No soporta GET /models (405). Usa lista estatica de modelos. Requiere 2 credenciales: API Token + Account ID. La URL incluye el Account ID.",
                "api_type_override": "cloudflare_static",
                "extra_env_keys": ["CF_ACCOUNT_ID"],
            },
            # ---- NUEVOS: Disponibles para instalar ----
            {
                "name": "xai", "display_name": "xAI (Grok)",
                "base_url": "https://api.x.ai/v1",
                "env_key": "XAI_API_KEY", "prefix": "XAI",
                "confidence": 72,
                "docs_url": "https://docs.x.ai/docs",
                "signup_url": "https://console.x.ai/",
                "free_tier_info": "Sin tier gratuito. Requiere creditos prepagados ($15 minimo).",
                "notes": "Grok-2, Grok-3, Grok-3-mini-fast. API 100% OpenAI-compatible. Response incluye razonamiento thinking de Grok-3. Base de conocimiento en tiempo real via X/Twitter.",
                "is_free_default": False,
            },
            {
                "name": "perplexity", "display_name": "Perplexity",
                "base_url": "https://api.perplexity.ai",
                "env_key": "PERPLEXITY_API_KEY", "prefix": "PPX",
                "confidence": 72,
                "docs_url": "https://docs.perplexity.ai/api-reference/chat-completions",
                "signup_url": "https://www.perplexity.ai/settings/api",
                "free_tier_info": "Sin tier gratuito dedicado. $5 creditos al registro.",
                "notes": "Modelos Sonar (Large, Small, Pro). Busqueda web en tiempo real integrada. Citas automaticas. La API usa /chat/completions como OpenAI pero con parametros extra (search_recency_filter, return_citations, return_images).",
                "is_free_default": False,
            },
            {
                "name": "deepinfra", "display_name": "DeepInfra",
                "base_url": "https://api.deepinfra.com/v1/openai",
                "env_key": "DEEPINFRA_API_KEY", "prefix": "DIN",
                "confidence": 68,
                "docs_url": "https://deepinfra.com/docs",
                "signup_url": "https://deepinfra.com/dashboard/settings",
                "free_tier_info": "Algunos modelos gratuitos (Meta-Llama, Qwen). Rate limits en tier free.",
                "notes": "Modelos open-source: Llama 3.1 405B, Mixtral, Qwen2.5, DeepSeek. Servidorless con autoscaling. Endpoint usa /v1/openai como prefijo.",
            },
            {
                "name": "ai21", "display_name": "AI21 Labs",
                "base_url": "https://api.ai21.com/studio/v1",
                "env_key": "AI21_API_KEY", "prefix": "A21",
                "confidence": 68,
                "docs_url": "https://docs.ai21.com/reference/chat-completions",
                "signup_url": "https://studio.ai21.com/account/api-key",
                "free_tier_info": "Trial gratuito con creditos limitados.",
                "notes": "Modelos Jamba 1.5 (Large, Mini). Arquitectura Mamba-SSM. Endpoint en /studio/v1. Response usa formato estandar OpenAI.",
                "is_free_default": False,
            },
            {
                "name": "moonshot", "display_name": "Moonshot AI (Kimi)",
                "base_url": "https://api.moonshot.cn/v1",
                "env_key": "MOONSHOT_API_KEY", "prefix": "MSN",
                "confidence": 68,
                "docs_url": "https://platform.moonshot.cn/docs/api/chat",
                "signup_url": "https://platform.moonshot.cn/console/api-keys",
                "free_tier_info": "15M tokens gratis para nuevos usuarios. 3 RPM en tier free.",
                "notes": "Modelo principal: moonshot-v1-8k, moonshot-v1-32k, moonshot-v1-128k. Proveedor chino con contexto largo. 100% OpenAI-compatible.",
            },
            {
                "name": "zhipu", "display_name": "Zhipu AI (GLM)",
                "base_url": "https://open.bigmodel.cn/api/paas/v4",
                "env_key": "ZHIPU_API_KEY", "prefix": "ZHP",
                "confidence": 68,
                "docs_url": "https://bigmodel.cn/dev/api/normal-model/glm-4",
                "signup_url": "https://open.bigmodel.cn/usercenter/apikeys",
                "free_tier_info": "Tokens gratuitos al registro. Modelos base gratuitos.",
                "notes": "Modelos: glm-4-plus, glm-4-flash, glm-4-long. Proveedor chino (Z.ai). Response incluye usage con token counting. Auth: Bearer token estandar.",
            },
            {
                "name": "octoai", "display_name": "OctoAI",
                "base_url": "https://text.octoai.run/v1",
                "env_key": "OCTOAI_API_KEY", "prefix": "OCT",
                "confidence": 65,
                "docs_url": "https://docs.octoai.app/reference/chat-completions",
                "signup_url": "https://octoai.cloud/settings/api-keys",
                "free_tier_info": "Tier gratuito limitado. Algunos modelos free.",
                "notes": "Modelos: Llama 3.1, Qwen2.5, Mixtral. Optimizados para latencia baja. 100% OpenAI-compatible.",
            },
            {
                "name": "chutes", "display_name": "Chutes AI",
                "base_url": "https://api.chutes.ai/v1",
                "env_key": "CHUTES_API_KEY", "prefix": "CHT",
                "confidence": 60,
                "docs_url": "https://docs.chutes.ai",
                "signup_url": "https://app.chutes.ai/settings",
                "free_tier_info": "Tier gratuito con modelos basicos. Rate limits generosos.",
                "notes": "Modelos open-source gratuitos. Proveedor emergente. 100% OpenAI-compatible.",
            },
            # ---- Personalizado ----
            {
                "name": "_custom_openai", "display_name": "Personalizado (OpenAI-Compatible)",
                "base_url": "",
                "env_key": "", "prefix": "CST",
                "confidence": 65,
                "docs_url": "",
                "signup_url": "",
                "free_tier_info": "Depende del proveedor.",
                "notes": "Para cualquier endpoint que implemente la API OpenAI. Debes especificar: Nombre, Base URL, Prefijo (3 letras). La API Key se configura en el siguiente paso.",
                "is_custom": True,
            },
        ],
    },
    "anthropic": {
        "label": "Anthropic (Claude)",
        "description": "API nativa Anthropic: auth x-api-key + header anthropic-version. POST /messages con formato propio.",
        "providers": [
            {
                "name": "anthropic", "display_name": "Anthropic",
                "base_url": "https://api.anthropic.com/v1",
                "env_key": "ANTHROPIC_API_KEY", "prefix": "ANT",
                "confidence": 90,
                "docs_url": "https://docs.anthropic.com/en/api/messages",
                "signup_url": "https://console.anthropic.com/settings/keys",
                "free_tier_info": "No tiene tier gratuito. API nativa del fabricante.",
                "notes": "Claude Opus 4, Claude Sonnet 4, Claude Haiku. API nativa (confidence=90). Header especial: x-api-key + anthropic-version: 2023-06-01. System message va en campo 'system' separado. Response: content[0].text.",
            },
        ],
    },
    "gemini": {
        "label": "Google Gemini",
        "description": "API Google: auth via ?key= query param. GET /models + POST /models/{id}:generateContent.",
        "providers": [
            {
                "name": "gemini", "display_name": "Google Gemini",
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
                "env_key": "GOOGLE_API_KEY", "prefix": "GMI",
                "confidence": 75,
                "docs_url": "https://ai.google.dev/api/generate-content",
                "signup_url": "https://aistudio.google.com/apikey",
                "free_tier_info": "Tier gratuito recurrente con rate limits. 1M tokens de contexto.",
                "notes": "Gemini 2.5 Pro, Gemini 2.0 Flash. Auth via ?key= query param (no header). Response: candidates[0].content.parts[0].text. Requiere conversion de mensajes OpenAI→Gemini. Filtro: solo modelos con 'generateContent' en supportedGenerationMethods.",
            },
        ],
    },
    "ollama": {
        "label": "Ollama (Local)",
        "description": "Servidor local Ollama: sin autenticacion. GET /api/tags + POST /api/chat con stream:false.",
        "providers": [
            {
                "name": "ollama", "display_name": "Ollama Local",
                "base_url": "http://localhost:11434",
                "env_key": "OLLAMA_BASE_URL", "prefix": "OLL",
                "confidence": 60,
                "docs_url": "https://github.com/ollama/ollama/blob/main/docs/api.md",
                "signup_url": "https://ollama.com/download",
                "free_tier_info": "100% gratuito. Corre localmente en tu hardware.",
                "notes": "Servidor local. Sin API key (usa URL base). GET /api/tags para listar modelos. POST /api/chat con stream:false. Response: message.content. Incluye metadata de tamano y cuantizacion.",
            },
        ],
    },
}

# Build a flat index for quick lookup: name -> catalog entry + type
_CATALOG_INDEX: Dict[str, Tuple[dict, str]] = {}
for _api_type, _type_data in PROVIDER_CATALOG.items():
    for _prov in _type_data["providers"]:
        _CATALOG_INDEX[_prov["name"]] = (_prov, _api_type)


def get_catalog_entry(name: str) -> Optional[Tuple[dict, str]]:
    """Retorna (entry_dict, api_type) para un proveedor del catalogo."""
    return _CATALOG_INDEX.get(name)


def get_all_catalog_entries() -> List[Dict[str, Any]]:
    """Retorna todas las entradas del catalogo con info de tipo."""
    result = []
    for api_type, type_data in PROVIDER_CATALOG.items():
        for prov in type_data["providers"]:
            result.append({**prov, "api_type": api_type})
    return result


# ============================================================================
# PROVEEDOR DINAMICO UNIVERSAL
# ============================================================================

class DynamicProvider:
    """Proveedor dinamico que se adapta a cualquier formato de API.

    Soporta todos los tipos de API definidos en PROVIDER_CATALOG.
    Se instancia con un dict de configuracion y se comporta como
    un ModelProvider estandar del broker.
    """

    CACHE_DIR = _find_project_data_dir() / "providers"
    CACHE_TTL = 3600

    def __init__(self, config: dict):
        self._cfg = config
        self._api_key = config.get("api_key", "")
        self._base_url = config["base_url"].rstrip("/") if config.get("base_url") else ""
        self._name = config["name"]
        self._api_type = config.get("api_type", "openai_compat")
        self._DEFAULT_CONFIDENCE_SCORE = config.get("confidence", 70.0)
        self._avail_cache, self._avail_ts = None, None

        # Type-specific config
        self._models_endpoint = config.get("models_endpoint",
                                           "/v1/models" if self._api_type == "ollama" else "/models")
        self._models_response_key = config.get("models_response_key", "data")
        self._model_id_key = config.get("model_id_key", "id")
        self._context_field = config.get("context_field", "context_length")
        self._is_free_default = config.get("is_free_default", True)
        self._chat_endpoint = config.get("chat_endpoint", "/chat/completions")
        self._account_id = config.get("account_id", "")

        # Cloudflare static models (if provided in config)
        self._static_models = config.get("static_models", [])

    @property
    def name(self) -> str:
        return self._name

    @property
    def confidence_score(self) -> float:
        return self._DEFAULT_CONFIDENCE_SCORE

    # ---- Cache helpers (same as ModelProvider) ----

    def _get_cached_models(self) -> Optional[List[Dict[str, Any]]]:
        cache_file = self.CACHE_DIR / f"{self.name}.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text())
                if time.time() - data.get("timestamp", 0) < self.CACHE_TTL:
                    return data.get("models")
                return data.get("models")  # stale fallback
            except Exception:
                pass
        return None

    def _cache_models(self, models: List[Dict[str, Any]]) -> None:
        try:
            cache_file = self.CACHE_DIR / f"{self.name}.json"
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            data = {"timestamp": time.time(), "models": models}
            cache_file.write_text(json.dumps(data))
        except Exception:
            pass

    @staticmethod
    def _safe_extract_content(data: dict, default: str = "") -> str:
        try:
            choices = data.get("choices")
            if not choices or not isinstance(choices, list) or len(choices) == 0:
                return default
            first = choices[0]
            if first is None or not isinstance(first, dict):
                return default
            message = first.get("message")
            if message is None or not isinstance(message, dict):
                return default
            content = message.get("content")
            return content if content is not None else default
        except (TypeError, IndexError, AttributeError):
            return default

    @staticmethod
    def _extract_http_error(resp, model_id: str, provider_name: str) -> Dict[str, Any]:
        status_code = resp.status_code
        error_detail = f"HTTP {status_code}"
        try:
            body = resp.json()
            if isinstance(body, dict):
                err_obj = body.get("error")
                if isinstance(err_obj, dict):
                    code = err_obj.get("code", "")
                    message = err_obj.get("message", "")
                    if code and message:
                        error_detail = f"HTTP {status_code} (code={code}): {message}"
                    elif message:
                        error_detail = f"HTTP {status_code}: {message}"
                elif isinstance(err_obj, str):
                    error_detail = f"HTTP {status_code}: {err_obj}"
                detail = body.get("detail", "")
                if detail and not err_obj:
                    error_detail = f"HTTP {status_code}: {detail}"
                message = body.get("message", "")
                if message and not err_obj and not detail:
                    error_detail = f"HTTP {status_code}: {message}"
        except Exception:
            try:
                text = resp.text[:200]
                if text and text.strip():
                    error_detail = f"HTTP {status_code}: {text}"
            except Exception:
                pass
        return {"content": "", "model_used": model_id, "provider": provider_name,
                "success": False, "error": error_detail, "http_status": status_code}

    def _make_success_response(self, model_id: str, content: str) -> Dict[str, Any]:
        if content:
            return {"content": content, "model_used": model_id, "provider": self.name,
                    "success": True, "error": None, "http_status": 200}
        return {"content": "", "model_used": model_id, "provider": self.name,
                "success": False, "error": "empty response (HTTP 200, no content in choices)",
                "http_status": 200}

    # ---- Auth helpers per API type ----

    def _get_auth_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_type == "anthropic":
            headers["x-api-key"] = self._api_key
            headers["anthropic-version"] = "2023-06-01"
        elif self._api_type == "gemini":
            pass  # Auth via query param
        elif self._api_type == "ollama":
            pass  # No auth
        else:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    # ---- is_available ----

    def is_available(self) -> bool:
        if self._api_type == "cloudflare_static":
            return bool(self._api_key and self._api_key.strip() and
                        self._account_id and self._account_id.strip())
        if self._api_type == "ollama":
            return bool(self._base_url)

        if self._api_key and not self._api_key.strip():
            return False

        now = time.time()
        if self._avail_cache is not None and self._avail_ts is not None and now - self._avail_ts < 300:
            return self._avail_cache

        try:
            if self._api_type == "gemini":
                resp = requests.get(f"{self._base_url}/models",
                                    params={"key": self._api_key}, timeout=3)
            else:
                resp = requests.get(f"{self._base_url}{self._models_endpoint}",
                                    headers=self._get_auth_headers(), timeout=3)
            self._avail_cache, self._avail_ts = resp.status_code == 200, now
            return self._avail_cache
        except Exception:
            return False

    # ---- get_models ----

    def get_models(self) -> List[Dict[str, Any]]:
        cached = self._get_cached_models()
        if cached is not None:
            return cached

        if self._api_type == "cloudflare_static":
            return self._get_static_models()

        try:
            if not self.is_available():
                return []

            if self._api_type == "ollama":
                resp = requests.get(f"{self._base_url}/api/tags", timeout=5)
                if resp.status_code != 200:
                    return []
                models = []
                for m in resp.json().get("models", []):
                    mid = m.get("name", "")
                    if not mid:
                        continue
                    details = m.get("details", {}) or {}
                    ctx = details.get("context_length", 4096) or 4096
                    models.append({
                        "id": mid, "name": m.get("name", mid), "context_length": ctx,
                        "capabilities": _infer_capabilities(mid, ctx), "quality_score": 50,
                        "is_free_tier": True, "provider": self.name,
                    })
                self._cache_models(models)
                return models

            if self._api_type == "gemini":
                resp = requests.get(f"{self._base_url}/models",
                                    params={"key": self._api_key}, timeout=5)
                if resp.status_code != 200:
                    return []
                models = []
                for m in resp.json().get("models", []):
                    mid = m.get("name", "").replace("models/", "")
                    if not mid or not _is_chat_model(mid):
                        continue
                    methods = m.get("supportedGenerationMethods", [])
                    if "generateContent" not in methods:
                        continue
                    ctx = m.get("inputTokenLimit", 32768) or 32768
                    models.append({
                        "id": mid, "name": m.get("displayName", mid),
                        "context_length": ctx,
                        "capabilities": _infer_capabilities(mid, ctx),
                        "quality_score": 50, "is_free_tier": True,
                        "provider": self.name,
                    })
                self._cache_models(models)
                return models

            # Standard: OpenAI-compat, Anthropic, Cohere
            if self._api_type == "gemini":
                resp = requests.get(f"{self._base_url}/models",
                                    params={"key": self._api_key}, timeout=5)
            else:
                resp = requests.get(f"{self._base_url}{self._models_endpoint}",
                                    headers=self._get_auth_headers(), timeout=5)
            if resp.status_code != 200:
                return []

            data = resp.json()
            models = []
            raw_list = data.get(self._models_response_key, [])
            for m in raw_list:
                mid = m.get(self._model_id_key, "")
                if not mid:
                    continue
                if not _is_chat_model(mid):
                    continue
                ctx = m.get(self._context_field, 8192) or 8192
                models.append({
                    "id": mid, "name": m.get("name", mid),
                    "context_length": ctx,
                    "capabilities": _infer_capabilities(mid, ctx),
                    "quality_score": 50,
                    "is_free_tier": self._is_free_default,
                    "provider": self.name,
                })
            self._cache_models(models)
            return models
        except Exception as e:
            logger.error(f"DynamicProvider[{self.name}] get_models error: {e}")
            return []

    def _get_static_models(self) -> List[Dict[str, Any]]:
        """Retorna la lista estatica de modelos (Cloudflare-style)."""
        cached = self._get_cached_models()
        if cached is not None:
            return cached
        if not self.is_available():
            return []
        models = []
        for m in self._static_models:
            mid = m.get("id", "")
            if not mid or not _is_chat_model(mid):
                continue
            ctx = m.get("ctx", 8192)
            models.append({
                "id": mid, "name": mid, "context_length": ctx,
                "capabilities": _infer_capabilities(mid, ctx),
                "quality_score": 50, "is_free_tier": True,
                "provider": self.name,
            })
        self._cache_models(models)
        return models

    # ---- call ----

    def call(self, model_id: str, messages: List[Dict], max_tokens: int = 2000,
             temperature: float = 0.1) -> Dict[str, Any]:
        try:
            if self._api_type == "anthropic":
                return self._call_anthropic(model_id, messages, max_tokens, temperature)
            elif self._api_type == "gemini":
                return self._call_gemini(model_id, messages, max_tokens, temperature)
            elif self._api_type == "ollama":
                return self._call_ollama(model_id, messages, max_tokens, temperature)
            else:
                return self._call_openai_compat(model_id, messages, max_tokens, temperature)
        except Exception as e:
            return {"content": "", "model_used": model_id, "provider": self.name,
                    "success": False, "error": str(e), "http_status": None}

    def _call_openai_compat(self, model_id: str, messages: List[Dict],
                            max_tokens: int, temperature: float) -> Dict[str, Any]:
        resp = requests.post(
            f"{self._base_url}{self._chat_endpoint}",
            headers=self._get_auth_headers(),
            json={"model": model_id, "messages": messages,
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=30)
        if resp.status_code != 200:
            return self._extract_http_error(resp, model_id, self.name)
        content = self._safe_extract_content(resp.json())
        return self._make_success_response(model_id, content)

    def _call_anthropic(self, model_id: str, messages: List[Dict],
                        max_tokens: int, temperature: float) -> Dict[str, Any]:
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in messages if m["role"] != "system"]
        resp = requests.post(
            f"{self._base_url}/messages",
            headers=self._get_auth_headers(),
            json={"model": model_id, "messages": msgs, "system": sys_msg,
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=30)
        if resp.status_code != 200:
            return self._extract_http_error(resp, model_id, self.name)
        content = ""
        try:
            data = resp.json()
            content_block = data.get("content", [{}])
            if content_block and isinstance(content_block, list) and len(content_block) > 0:
                first = content_block[0]
                if isinstance(first, dict):
                    content = first.get("text", "")
        except (TypeError, IndexError, AttributeError):
            content = ""
        return self._make_success_response(model_id, content)

    def _call_gemini(self, model_id: str, messages: List[Dict],
                     max_tokens: int, temperature: float) -> Dict[str, Any]:
        contents = []
        system_instruction = None
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = {"parts": [{"text": msg["content"]}]}
            else:
                role = "user" if msg["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        payload = {"contents": contents}
        if system_instruction:
            payload["system_instruction"] = system_instruction
        payload["generationConfig"] = {"maxOutputTokens": max_tokens, "temperature": temperature}
        resp = requests.post(
            f"{self._base_url}/models/{model_id}:generateContent",
            params={"key": self._api_key}, json=payload, timeout=30)
        if resp.status_code != 200:
            return self._extract_http_error(resp, model_id, self.name)
        try:
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            text = ""
        return self._make_success_response(model_id, text)

    def _call_ollama(self, model_id: str, messages: List[Dict],
                     max_tokens: int, temperature: float) -> Dict[str, Any]:
        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json={"model": model_id, "messages": messages, "stream": False,
                      "options": {"num_predict": max_tokens, "temperature": temperature}},
                timeout=30)
            if resp.status_code != 200:
                return self._extract_http_error(resp, model_id, self.name)
            try:
                data = resp.json()
                content = data.get("message", {}).get("content", "") if isinstance(data, dict) else ""
            except json.JSONDecodeError:
                content = ""
            return self._make_success_response(model_id, content)
        except requests.exceptions.ConnectionError:
            return {"content": "", "model_used": model_id, "provider": self.name,
                    "success": False, "error": "Ollama no disponible", "http_status": None}


# ============================================================================
# INSTALADOR DE PROVEEDORES
# ============================================================================

class ProviderInstaller:
    """Gestiona la instalacion/desinstalacion de proveedores dinamicos."""

    _DYNAMIC_CONFIG_FILE = None

    @classmethod
    def _config_path(cls) -> Path:
        if cls._DYNAMIC_CONFIG_FILE is None:
            cls._DYNAMIC_CONFIG_FILE = _find_project_data_dir() / "dynamic_providers.json"
        return cls._DYNAMIC_CONFIG_FILE

    @classmethod
    def _load_dynamic_configs(cls) -> List[dict]:
        """Carga configuraciones de proveedores dinamicos desde JSON."""
        path = cls._config_path()
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text())
            return data.get("providers", [])
        except Exception:
            return []

    @classmethod
    def _save_dynamic_configs(cls, configs: List[dict]) -> None:
        """Guarda configuraciones de proveedores dinamicos a JSON."""
        path = cls._config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "providers": configs}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    @classmethod
    def get_installed_dynamic(cls) -> List[dict]:
        """Retorna la lista de proveedores dinamicos instalados."""
        return cls._load_dynamic_configs()

    @classmethod
    def get_all_provider_status(cls) -> List[Dict[str, Any]]:
        """Retorna estado de TODOS los proveedores (estaticos + dinamicos)."""
        from model_broker.providers import provider_manager

        result = []
        # Static providers from ProviderManager
        for pname, prov in provider_manager.providers.items():
            result.append({
                "name": prov.name,
                "source": "static",
                "confidence": prov.confidence_score,
                "available": prov.is_available(),
                "model_count": len(prov.get_models()) if prov.is_available() else 0,
            })

        # Dynamic providers
        for cfg in cls._load_dynamic_configs():
            if cfg["name"] in provider_manager.providers:
                prov = provider_manager.providers[cfg["name"]]
                result.append({
                    "name": prov.name,
                    "source": "dynamic",
                    "display_name": cfg.get("display_name", prov.name),
                    "confidence": prov.confidence_score,
                    "available": prov.is_available(),
                    "model_count": len(prov.get_models()) if prov.is_available() else 0,
                    "installed_at": cfg.get("installed_at", ""),
                })
            else:
                result.append({
                    "name": cfg["name"],
                    "source": "dynamic",
                    "display_name": cfg.get("display_name", cfg["name"]),
                    "confidence": cfg.get("confidence", 70),
                    "available": False,
                    "model_count": 0,
                    "installed_at": cfg.get("installed_at", ""),
                    "error": "No cargado (falta API key o error al instanciar)",
                })

        return result

    @classmethod
    def validate_key(cls, catalog_name: str, api_key: str,
                     custom_config: dict = None) -> Dict[str, Any]:
        """Valida una API key contra un proveedor del catalogo.

        Returns:
            {"valid": bool, "models_count": int, "models": list, "error": str|None}
        """
        if custom_config:
            entry = custom_config
            api_type = custom_config.get("api_type", "openai_compat")
        else:
            lookup = get_catalog_entry(catalog_name)
            if not lookup:
                return {"valid": False, "models_count": 0, "models": [],
                        "error": f"Proveedor '{catalog_name}' no encontrado en el catalogo"}
            entry, api_type = lookup
            # Handle api_type_override
            api_type = entry.get("api_type_override", api_type)

        base_url = entry["base_url"]
        if custom_config and custom_config.get("base_url"):
            base_url = custom_config["base_url"]

        # Build a temporary config for DynamicProvider
        temp_config = {
            "name": entry.get("name", catalog_name),
            "api_key": api_key,
            "base_url": base_url,
            "api_type": api_type,
            "confidence": entry.get("confidence", 70),
            "models_endpoint": entry.get("models_endpoint", "/models"),
            "models_response_key": entry.get("models_response_key",
                                              "models" if api_type == "cohere" else "data"),
            "model_id_key": entry.get("model_id_key", "name" if api_type == "cohere" else "id"),
            "context_field": entry.get("context_field", "context_length"),
            "is_free_default": entry.get("is_free_default", True),
            "chat_endpoint": entry.get("chat_endpoint", "/chat/completions"),
            "account_id": entry.get("account_id", ""),
            "static_models": entry.get("static_models", []),
        }

        # Handle extra env keys (e.g., Cloudflare account_id)
        if "extra_env_keys" in entry:
            for env_key in entry["extra_env_keys"]:
                val = os.environ.get(env_key, "")
                if env_key == "CF_ACCOUNT_ID":
                    temp_config["account_id"] = val
                # Could be extended for other extra keys

        # Handle Cloudflare URL template
        if api_type == "cloudflare_static" and "{ACCOUNT_ID}" in base_url:
            account_id = temp_config.get("account_id", "")
            if not account_id:
                return {"valid": False, "models_count": 0, "models": [],
                        "error": "Cloudflare requiere Account ID. Configura CF_ACCOUNT_ID en .env"}
            temp_config["base_url"] = base_url.replace("{ACCOUNT_ID}", account_id)

        provider = DynamicProvider(temp_config)

        try:
            avail = provider.is_available()
            if not avail:
                return {"valid": False, "models_count": 0, "models": [],
                        "error": "Proveedor no disponible. Verifica la API key."}

            models = provider.get_models()
            model_ids = [m["id"] for m in models]

            return {
                "valid": True,
                "models_count": len(models),
                "models": model_ids,
                "error": None,
                "resolved_base_url": temp_config["base_url"],
                "resolved_api_type": api_type,
            }
        except Exception as e:
            return {"valid": False, "models_count": 0, "models": [],
                    "error": f"Error de validacion: {str(e)}"}

    @classmethod
    def install(cls, catalog_name: str, api_key: str,
                custom_config: dict = None) -> Dict[str, Any]:
        """Instala un proveedor dinamicamente.

        1. Valida la API key
        2. Registra con ProviderManager
        3. Persiste configuracion
        4. Actualiza .env

        Returns:
            {"success": bool, "message": str, "provider_name": str, "models_count": int}
        """
        from model_broker.providers import provider_manager

        # Step 1: Validate
        validation = cls.validate_key(catalog_name, api_key, custom_config)
        if not validation["valid"]:
            return {"success": False, "message": validation["error"],
                    "provider_name": catalog_name, "models_count": 0}

        # Get catalog entry
        if custom_config:
            entry = custom_config
            api_type = custom_config.get("api_type", "openai_compat")
        else:
            lookup = get_catalog_entry(catalog_name)
            if not lookup:
                return {"success": False, "message": "Proveedor no encontrado",
                        "provider_name": catalog_name, "models_count": 0}
            entry, api_type = lookup
            api_type = entry.get("api_type_override", api_type)

        provider_name = entry.get("name", catalog_name)
        base_url = entry["base_url"]
        if custom_config and custom_config.get("base_url"):
            base_url = custom_config["base_url"]

        # Step 2: Build dynamic config
        dynamic_config = {
            "name": provider_name,
            "display_name": entry.get("display_name", provider_name),
            "catalog_entry": catalog_name,
            "api_type": api_type,
            "base_url": validation.get("resolved_base_url", base_url),
            "confidence": entry.get("confidence", 70),
            "models_endpoint": entry.get("models_endpoint", "/models"),
            "models_response_key": entry.get("models_response_key",
                                              "models" if api_type == "cohere" else "data"),
            "model_id_key": entry.get("model_id_key", "name" if api_type == "cohere" else "id"),
            "context_field": entry.get("context_field", "context_length"),
            "is_free_default": entry.get("is_free_default", True),
            "chat_endpoint": entry.get("chat_endpoint", "/chat/completions"),
            "env_key": entry.get("env_key", ""),
            "prefix": entry.get("prefix", "DYN"),
            "installed_at": datetime.utcnow().isoformat(),
            "static_models": entry.get("static_models", []),
        }

        # Handle Cloudflare account_id
        if api_type == "cloudflare_static":
            dynamic_config["account_id"] = validation.get("account_id",
                                                          os.environ.get("CF_ACCOUNT_ID", ""))

        # Step 3: Register with ProviderManager
        try:
            dynamic_config["api_key"] = api_key
            instance = DynamicProvider(dynamic_config)

            # Register
            if provider_name in provider_manager.providers:
                logger.info(f"Reemplazando proveedor existente: {provider_name}")
            provider_manager.providers[provider_name] = instance

            # Register prefix
            prefix = entry.get("prefix", provider_name[:3].upper())
            # Ensure uniqueness
            existing_prefixes = set(provider_manager.PROVIDER_PREFIXES.values())
            if prefix in existing_prefixes and prefix not in provider_manager.PROVIDER_PREFIXES.get(provider_name, ""):
                # Auto-generate unique prefix
                for i in range(10):
                    candidate = f"{prefix[:2]}{i}"
                    if candidate not in existing_prefixes:
                        prefix = candidate
                        break
            provider_manager.PROVIDER_PREFIXES[provider_name] = prefix
            provider_manager.PREFIX_TO_PROVIDER[prefix] = provider_name

            # Register in native/aggregator sets
            if api_type in ("anthropic",):
                provider_manager._NATIVE_PROVIDERS.add(provider_name)
            elif api_type not in ("ollama",):
                provider_manager._AGGREGATOR_PROVIDERS.add(provider_name)

            # Also add to _PROVIDER_CLASS_NAMES equivalent (for F14 cache lookup)
            # This is informational; dynamic providers are already in self.providers

            logger.info(f"Proveedor dinamico instalado: {provider_name} (prefix: {prefix})")

        except Exception as e:
            return {"success": False, "message": f"Error registrando proveedor: {e}",
                    "provider_name": provider_name, "models_count": 0}

        # Step 4: Persist config (without API key for security)
        save_config = {k: v for k, v in dynamic_config.items() if k != "api_key"}
        existing = cls._load_dynamic_configs()
        # Remove old entry if reinstalling
        existing = [c for c in existing if c["name"] != provider_name]
        existing.append(save_config)
        cls._save_dynamic_configs(existing)

        # Step 5: Update .env
        env_key = entry.get("env_key", "")
        if env_key:
            cls._update_env_file(env_key, api_key)

        return {
            "success": True,
            "message": f"Proveedor '{provider_name}' instalado correctamente",
            "provider_name": provider_name,
            "prefix": prefix,
            "models_count": validation["models_count"],
            "models_sample": validation["models"][:10],
        }

    @classmethod
    def uninstall(cls, provider_name: str) -> Dict[str, Any]:
        """Desinstala un proveedor dinamico."""
        from model_broker.providers import provider_manager

        # Check it's a dynamic provider
        existing = cls._load_dynamic_configs()
        found = next((c for c in existing if c["name"] == provider_name), None)
        if not found:
            return {"success": False, "message": f"'{provider_name}' no es un proveedor dinamico instalado"}

        # Remove from ProviderManager
        if provider_name in provider_manager.providers:
            del provider_manager.providers[provider_name]

        # Remove prefix
        if provider_name in provider_manager.PROVIDER_PREFIXES:
            prefix = provider_manager.PROVIDER_PREFIXES.pop(provider_name)
            provider_manager.PREFIX_TO_PROVIDER.pop(prefix, None)

        # Remove from sets
        provider_manager._NATIVE_PROVIDERS.discard(provider_name)
        provider_manager._AGGREGATOR_PROVIDERS.discard(provider_name)

        # Remove from config
        existing = [c for c in existing if c["name"] != provider_name]
        cls._save_dynamic_configs(existing)

        # Remove from .env (comment out)
        env_key = found.get("env_key", "")
        if env_key:
            cls._remove_env_key(env_key)

        return {
            "success": True,
            "message": f"Proveedor '{provider_name}' desinstalado",
            "provider_name": provider_name,
        }

    @classmethod
    def load_all_dynamic(cls) -> int:
        """Carga todos los proveedores dinamicos al arrancar.

        Returns: numero de proveedores cargados.
        """
        from model_broker.providers import provider_manager

        configs = cls._load_dynamic_configs()
        loaded = 0
        for cfg in configs:
            provider_name = cfg["name"]
            env_key = cfg.get("env_key", "")
            api_key = ""

            # Get API key from environment
            if env_key:
                api_key = os.environ.get(env_key, "")

            if not api_key:
                logger.info(f"Proveedor dinamico {provider_name}: sin API key ({env_key}), saltando")
                continue

            try:
                cfg["api_key"] = api_key
                instance = DynamicProvider(cfg)
                provider_manager.providers[provider_name] = instance

                # Register prefix
                prefix = cfg.get("prefix", provider_name[:3].upper())
                provider_manager.PROVIDER_PREFIXES[provider_name] = prefix
                provider_manager.PREFIX_TO_PROVIDER[prefix] = provider_name

                # Register in native/aggregator sets
                api_type = cfg.get("api_type", "openai_compat")
                if api_type in ("anthropic",):
                    provider_manager._NATIVE_PROVIDERS.add(provider_name)
                elif api_type not in ("ollama",):
                    provider_manager._AGGREGATOR_PROVIDERS.add(provider_name)

                loaded += 1
                logger.info(f"Proveedor dinamico cargado: {provider_name}")
            except Exception as e:
                logger.error(f"Error cargando proveedor dinamico {provider_name}: {e}")

        return loaded

    @classmethod
    def _update_env_file(cls, env_key: str, value: str) -> None:
        """Anade o actualiza una clave en el archivo .env."""
        from model_broker.settings_bridge import _find_env_file

        env_path = _find_env_file()
        if not env_path:
            # Create .env in MB root
            env_path = Path(__file__).resolve().parent / ".env"

        path = Path(env_path)
        lines = []
        found = False

        if path.exists():
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    for line in f:
                        stripped = line.strip()
                        if stripped.startswith(f"{env_key}="):
                            lines.append(f"{env_key}={value}\n")
                            found = True
                        elif stripped == env_key:
                            lines.append(f"{env_key}={value}\n")
                            found = True
                        else:
                            lines.append(line)
            except Exception:
                pass

        if not found:
            lines.append(f"\n{env_key}={value}\n")

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(lines)
            # Also update os.environ immediately
            os.environ[env_key] = value
            logger.info(f".env actualizado: {env_key}={'*' * 8}")
        except Exception as e:
            logger.error(f"Error escribiendo .env: {e}")

    @classmethod
    def _remove_env_key(cls, env_key: str) -> None:
        """Comenta una clave en el archivo .env."""
        from model_broker.settings_bridge import _find_env_file

        env_path = _find_env_file()
        if not env_path:
            return

        path = Path(env_path)
        if not path.exists():
            return

        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(f"{env_key}=") or stripped == env_key:
                    new_lines.append(f"# {line}")  # Comment out
                else:
                    new_lines.append(line)

            with open(path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)

            os.environ.pop(env_key, None)
            logger.info(f".env: {env_key} comentada")
        except Exception as e:
            logger.error(f"Error modificando .env: {e}")


# ============================================================================
# FUNCIONES DE IMPORTACION PRIVADAS (desde providers.py)
# ============================================================================

def _is_chat_model(model_id: str) -> bool:
    """Filtra modelos que no son de chat (embeddings, TTS, guard, etc.)."""
    if not model_id:
        return False
    mid = model_id.lower()
    _NON_CHAT_PATTERNS = [
        "embed", "tts", "whisper", "guard", "safeguard", "classifier",
        "rerank", "transcri", "speech", "audio", "moderation",
        "similarity", "clip", "stable-diffusion", "dall-e", "image",
        "sdxl", "flux", "midjourney", "orchestration", "orpheus",
        "bark", "tortoise", "valle", "videogpt", "animate",
    ]
    for pat in _NON_CHAT_PATTERNS:
        if pat in mid:
            return False
    return True


def _infer_capabilities(model_id: str, ctx: int) -> List[str]:
    """Infiere capacidades del modelo basado en su ID y contexto."""
    mid = model_id.lower()
    caps = []
    if any(k in mid for k in ("vision", "vlm", "pixtral", "llava", "qwen-vl", "gemini")):
        caps.append("vision")
    if "code" in mid or "coder" in mid or "codestral" in mid or "deepseek-coder" in mid:
        caps.append("coding")
    if "instruct" in mid or "instruction" in mid:
        caps.append("instruction")
    if ctx >= 32000:
        caps.append("long_context")
    if "reason" in mid or "thinking" in mid or "/r1" in mid or "-r1" in mid or "deepseek-r" in mid:
        caps.append("reasoning")
    return caps or ["general"]


# ============================================================================
# RESEARCH & DISCOVER — Usa los propios modelos de MB para investigar proveedores
# ============================================================================

import re as _re

# Cache de research: provider_name -> {timestamp, data}
_RESEARCH_CACHE: Dict[str, dict] = {}
_RESEARCH_CACHE_TTL = 7200  # 2 horas

# Cache de descubrimientos (se limpia al iniciar nueva búsqueda)
_DISCOVERED_PROVIDERS: List[dict] = []
_DISCOVERED_HAS_DATA: bool = False

# A-04: Idioma de la aplicación (preparado para LP-01 multi-idioma)
_APP_LANGUAGE = "es"

# A-03: Caché de modelo de sesión (formato "provider/model_id" o None)
_SESSION_MODEL_CACHE: Optional[str] = None

# R-15: Persistencia de descubrimientos
_DISCOVERED_FILE = _find_project_data_dir() / "discovered_providers.json"


def save_discovered_providers() -> None:
    """Guarda los proveedores descubiertos y el modelo de sesión en archivo."""
    try:
        data = {
            "discovered": _DISCOVERED_PROVIDERS,
            "session_model": _SESSION_MODEL_CACHE,
            "app_language": _APP_LANGUAGE,
        }
        _DISCOVERED_FILE.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
    except Exception as e:
        logger.warning(f"No se pudo guardar descubrimientos: {e}")


def load_discovered_providers() -> Dict[str, Any]:
    """Carga proveedores descubiertos desde archivo.

    Retorna dict con 'discovered' (lista), 'session_model' (str o None)
    y 'app_language' (str). Si el archivo no existe, retorna datos vacíos.
    """
    if not _DISCOVERED_FILE.exists():
        return {"discovered": [], "session_model": None, "app_language": _APP_LANGUAGE}
    try:
        data = json.loads(_DISCOVERED_FILE.read_text(encoding="utf-8"))
        return {
            "discovered": data.get("discovered", []),
            "session_model": data.get("session_model"),
            "app_language": data.get("app_language", _APP_LANGUAGE),
        }
    except Exception as e:
        logger.warning(f"No se pudo cargar descubrimientos: {e}")
        return {"discovered": [], "session_model": None, "app_language": _APP_LANGUAGE}


def _flatten_value(val) -> str:
    """Convierte cualquier valor a texto plano legible.
    Evita [object Object] en la UI.
    """
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        parts = []
        for item in val:
            if isinstance(item, dict):
                name = item.get("name") or item.get("id") or item.get("model") or str(item)
                ctx = item.get("context_length", "")
                price = item.get("price", "")
                extra = []
                if ctx:
                    extra.append(f"ctx:{ctx}")
                if price:
                    extra.append(f"${price}")
                suffix = f" ({', '.join(extra)})" if extra else ""
                parts.append(str(name) + suffix)
            elif isinstance(item, (list, tuple)):
                parts.append(_flatten_value(item))
            else:
                parts.append(str(item))
        return ", ".join(parts)
    if isinstance(val, dict):
        parts = []
        for k, v in val.items():
            v_str = _flatten_value(v)
            parts.append(f"{k}: {v_str}")
        return "; ".join(parts)
    return str(val)


# ===========================================================================
# A-01/A-02/A-03/A-04: ProviderResearcher — Unificación OOP
# ===========================================================================

class ProviderResearcher:
    """Investigación unificada de proveedores (OOP).

    Unifica los dos caminos de investigación (discover por candidato y
    «Investigar con IA» individual) en un solo método research().
    Usa la misma estructura de datos que el catálogo de proveedores (A-02).
    Emplea el idioma de la aplicación en los prompts (A-04).
    Gestiona el caché de modelo de sesión (A-03).
    """

    LANG_NAMES = {"es": "español", "en": "english", "pt": "português", "fr": "français"}

    def __init__(self, app_language: str = "es"):
        self._lang = app_language
        self._lang_name = self.LANG_NAMES.get(app_language, app_language)

    # ---- A-01: único camino de investigación ----

    def research(self, name: str, display_name: str = "", base_url: str = "",
                 website: str = "", api_type: str = "openai_compat",
                 force: bool = False, broker=None,
                 on_model_selected=None) -> Dict[str, Any]:
        """Investiga un proveedor y retorna resultado estructurado.

        Este es el único método de investigación. Tanto el flujo de
        descubrimiento (por cada candidato) como el botón «Investigar con IA»
        pasan por aquí.

        Retorna dict con:
          success, provider_name, research (dict en formato catálogo),
          model_used, provider, error, from_cache, model_count
        """
        global _RESEARCH_CACHE, _SESSION_MODEL_CACHE

        cache_key = name
        if not force and cache_key in _RESEARCH_CACHE:
            cached = _RESEARCH_CACHE[cache_key]
            if time.time() - cached["timestamp"] < _RESEARCH_CACHE_TTL:
                data = cached["data"].copy()
                data["from_cache"] = True
                # A-03: notificar modelo de la sesión aunque sea caché
                if _SESSION_MODEL_CACHE and on_model_selected:
                    _safe_notify_session_model(_SESSION_MODEL_CACHE, on_model_selected)
                return data

        display = display_name or name
        website = website or base_url

        # A-04: prompt en el idioma de la aplicación
        prompt = self._build_prompt(display, base_url, website, api_type)
        system_msg = self._build_system_msg()

        if broker is None:
            from model_broker.broker import ModelBroker
            broker = ModelBroker()

        # A-03: reutilizar modelo de sesión si existe
        call_kwargs: Dict[str, Any] = {
            "task_type": "analysis",
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            "preferred_capabilities": ["web_search", "search", "browse", "grounding"],
            "max_tokens": 4000,
            "temperature": 0.3,
            "max_fallbacks": 3,
            "on_model_selected": on_model_selected,
        }
        if _SESSION_MODEL_CACHE:
            call_kwargs["model_id"] = _SESSION_MODEL_CACHE

        try:
            result = broker.call(**call_kwargs)

            if result.get("success") and result.get("content"):
                content = result["content"].strip()
                model_used = result.get("model_used", "")
                provider_used = result.get("provider", "")

                # A-03: guardar modelo de sesión en formato completo
                if model_used:
                    if provider_used:
                        _SESSION_MODEL_CACHE = provider_used + "/" + model_used
                    else:
                        _SESSION_MODEL_CACHE = model_used

                # Parsear con el método unificado
                research_data = self._parse(content, base_url)

                # A-02: convertir a formato catálogo
                provider_fmt = self._to_provider_format(
                    name, display, research_data, base_url, api_type
                )

                response = {
                    "success": True,
                    "provider_name": name,
                    "research": research_data,
                    "provider_info": provider_fmt,
                    "model_used": model_used,
                    "provider": provider_used,
                    "error": None,
                    "from_cache": False,
                    "model_count": _count_models(research_data.get("models_available", "")),
                }

                _RESEARCH_CACHE[cache_key] = {
                    "timestamp": time.time(),
                    "data": response,
                }
                return response
            else:
                error = result.get("error", "Respuesta vacía")
                model_used = result.get("model_used", "")
                return {"success": False, "provider_name": name,
                        "research": None, "provider_info": None,
                        "model_used": model_used, "provider": None,
                        "error": error, "from_cache": False, "model_count": 0}

        except Exception as e:
            logger.error(f"ProviderResearcher.research({name}): error: {e}")
            return {"success": False, "provider_name": name,
                    "research": None, "provider_info": None,
                    "model_used": None, "provider": None,
                    "error": str(e), "from_cache": False, "model_count": 0}

    # ---- A-04: prompts en idioma de la aplicación ----

    def _build_system_msg(self) -> str:
        return (f"Eres un asistente técnico especializado en APIs de IA. "
                f"Respondes SIEMPRE en {self._lang_name}. "
                f"Devuelves SOLO texto plano con los campos indicados.")

    def _build_prompt(self, display_name: str, base_url: str,
                       website: str, api_type: str) -> str:
        return f"""Investiga el proveedor de IA \"{display_name}\" para integrarlo en Model Broker.

DATOS QUE TENEMOS:
- Nombre: {display_name}
- Tipo de API: {api_type}
- Base URL conocida: {base_url}
- Sitio web: {website}

BUSCA EN LA WEB la información más actualizada (2025-2026) y responde
EXACTAMENTE con este formato (cada campo en texto plano, SIN objetos JSON,
SIN arrays de objetos, solo texto separado por comas o viñetas):

OBTENER_KEY: URL exacta y actualizada para crear cuenta u obtener API key
PASOS: Pasos numerados 1-2-3 para registrar y obtener la API key, en {self._lang_name}
ENV_KEY: Variable de entorno exacta que se debe configurar (ej: ANTHROPIC_API_KEY)
BASE_URL: Base URL exacta del endpoint API (sin trailing slash)
TIER_FREE: Información del tier gratuito: si existe, límites, modelos incluidos, duración
MODELOS: Lista de modelos principales disponibles, en texto plano separados por comas.
  Ejemplo: gpt-4o, gpt-4o-mini, o1-preview.
  NUNCA devuelvas objetos ni JSON aquí.
PRECIOS: Estructura de precios en texto plano.
  Ejemplo: GPT-4o: $2.50/1M input, $10/1M output.
  NUNCA devuelvas objetos.
TIPS: Consejos para la integración: rate limits, regiones, requerimientos especiales, en {self._lang_name}
PROBLEMAS: Problemas comunes: geo-bloqueos, cambios recientes, limitaciones, en {self._lang_name}

REGLAS IMPORTANTES:
1. Busca la información más reciente posible (2025-2026).
2. Los links deben ser URLs exactas y funcionales.
3. MODELOS y PRECIOS deben ser TEXTO PLANO separados por comas,
   NUNCA objetos JSON ni arrays de objetos.
4. Todo debe estar en {self._lang_name}.
5. Si hay geo-bloqueo, menciónalo en PROBLEMAS.
6. Responde SOLO con los campos indicados, sin texto adicional."""

    # ---- Parsing unificado ----

    @staticmethod
    def _parse(text: str, fallback_base_url: str = "") -> Dict[str, str]:
        """Parsea la respuesta de investigación en campos estructurados.

        Busca cada campo de forma independiente.
        Fallback: intentar como JSON.
        Siempre retorna todos los campos (vacíos si no se encuentran).
        """
        fields = {}

        field_names = [
            "OBTENER_KEY", "PASOS", "ENV_KEY", "BASE_URL",
            "TIER_FREE", "MODELOS", "PRECIOS", "TIPS", "PROBLEMAS",
        ]
        all_alt = "|".join(_re.escape(n) for n in field_names)
        for name in field_names:
            pat = rf"(?i){_re.escape(name)}\s*:\s*(.+?)(?=\n(?:{all_alt})\s*:|$)"
            m = _re.search(pat, text, _re.DOTALL)
            if m:
                value = m.group(1).strip()
                value = _re.sub(r'```[\s\S]*?```', '', value).strip()
                value = value.replace('```', '').strip()
                fields[name] = value
        # Fallback: si no se parseó nada, intentar como JSON
        if not fields:
            json_str = text
            if "```" in json_str:
                m = _re.search(r'```(?:json)?\s*([\s\S]*?)```', json_str)
                if m:
                    json_str = m.group(1).strip()
            try:
                data = json.loads(json_str)
                if isinstance(data, dict):
                    key_map = {
                        "signup_url": "OBTENER_KEY",
                        "signup_steps": "PASOS",
                        "config_env_key": "ENV_KEY",
                        "config_base_url": "BASE_URL",
                        "free_tier": "TIER_FREE",
                        "models_available": "MODELOS",
                        "pricing": "PRECIOS",
                        "tips": "TIPS",
                        "known_issues": "PROBLEMAS",
                    }
                    for eng, esp in key_map.items():
                        if eng in data:
                            fields[esp] = _flatten_value(data[eng])
            except (json.JSONDecodeError, ValueError):
                pass

        mapped = {
            "signup_url": fields.get("OBTENER_KEY", ""),
            "signup_steps": fields.get("PASOS", ""),
            "config_env_key": fields.get("ENV_KEY", ""),
            "config_base_url": fields.get("BASE_URL", fallback_base_url),
            "free_tier": fields.get("TIER_FREE", ""),
            "models_available": fields.get("MODELOS", ""),
            "pricing": fields.get("PRECIOS", ""),
            "tips": fields.get("TIPS", ""),
            "known_issues": fields.get("PROBLEMAS", ""),
        }
        return mapped

    # ---- A-02: convertir a formato catálogo ----

    @staticmethod
    def _to_provider_format(name: str, display_name: str,
                              research: Dict[str, str],
                              base_url: str = "",
                              api_type: str = "openai_compat") -> dict:
        """Convierte resultado de investigación a la estructura del catálogo.

        La estructura resultante es compatible con los proveedores instalados
        y disponibles: name, display_name, base_url, env_key, prefix, etc.
        """
        env_key = research.get("config_env_key", "")
        prefix = (env_key.replace("_API_KEY", "").replace("_KEY", "")
                  if env_key else name[:3].upper())
        return {
            "name": name,
            "display_name": display_name,
            "base_url": research.get("config_base_url", base_url),
            "env_key": env_key,
            "prefix": prefix[:3].upper(),
            "confidence": 68,
            "docs_url": "",  # B-02: se genera desde la investigación
            "signup_url": research.get("signup_url", ""),
            "free_tier_info": research.get("free_tier", "—"),
            "notes": research.get("tips", ""),
            "api_type": api_type,
            "status": "available",
            "is_custom": False,
            "is_discovered": True,
            "models_available": research.get("models_available", ""),
            "pricing": research.get("pricing", ""),
            "known_issues": research.get("known_issues", ""),
            "signup_steps": research.get("signup_steps", ""),
        }


# Instancia global del investigador
_researcher = ProviderResearcher(app_language=_APP_LANGUAGE)


def _safe_notify_session_model(model_str: str, callback) -> None:
    """Notifica el modelo de sesión via callback, extrayendo provider/model_id."""
    if not callback or not model_str:
        return
    if "/" in model_str:
        provider, model_id = model_str.split("/", 1)
    else:
        provider, model_id = "", model_str
    try:
        callback(provider, model_id)
    except Exception:
        pass


def _count_models(models_str: str) -> int:
    """Cuenta modelos a partir de texto separado por comas."""
    if not models_str:
        return 0
    parts = [m.strip() for m in models_str.split(",") if m.strip()]
    return len(parts)


def set_session_model(model_str: str) -> None:
    """Establece el modelo de sesión (formato provider/model_id)."""
    global _SESSION_MODEL_CACHE
    _SESSION_MODEL_CACHE = model_str


def restore_session_model(model_str: str) -> None:
    """Restaura el modelo de sesión desde caché persistente."""
    global _SESSION_MODEL_CACHE
    _SESSION_MODEL_CACHE = model_str


def get_session_model() -> Optional[str]:
    """Retorna el modelo de sesión actual o None."""
    return _SESSION_MODEL_CACHE



def research_provider(catalog_name: str, force: bool = False,
                     provider_info: dict = None,
                     on_model_selected=None) -> Dict[str, Any]:
    """Investiga un proveedor usando ProviderResearcher (A-01).

    Envoltorio fino que extrae los datos del proveedor del catálogo
    o del provider_info pasado y delega a _researcher.research().
    """
    if provider_info:
        display_name = provider_info.get("display_name", catalog_name)
        base_url = provider_info.get("base_url", "")
        website = provider_info.get("website", "")
        api_type = provider_info.get("api_type", "openai_compat")
    else:
        lookup = get_catalog_entry(catalog_name)
        if not lookup:
            return {"success": False, "provider_name": catalog_name,
                    "error": f"Proveedor '{catalog_name}' no encontrado",
                    "research": None, "provider_info": None,
                    "model_used": None, "provider": None,
                    "from_cache": False, "model_count": 0}
        entry, api_type = lookup
        display_name = entry.get("display_name", catalog_name)
        base_url = entry.get("base_url", "")
        website = entry.get("docs_url", "")

    return _researcher.research(
        name=catalog_name,
        display_name=display_name,
        base_url=base_url,
        website=website,
        api_type=api_type,
        force=force,
        on_model_selected=on_model_selected,
    )


def discover_providers(progress_callback=None, on_model_selected=None) -> Dict[str, Any]:
    """Descubre proveedores de IA usando el broker y los investiga con ProviderResearcher.

    C-01: Limpia la caché de candidatos al iniciar nueva búsqueda.
    A-01: Usa _researcher.research() para cada candidato (mismo código que "Investigar con IA").
    A-03: Reutiliza modelo de sesión.
    A-04: Prompt en el idioma de la aplicación.
    """
    global _DISCOVERED_PROVIDERS, _DISCOVERED_HAS_DATA, _SESSION_MODEL_CACHE

    # C-01: limpiar caché de candidatos al iniciar nueva búsqueda
    _DISCOVERED_PROVIDERS = []
    _DISCOVERED_HAS_DATA = False

    # A-03: notificar modelo de sesión inmediato si existe
    if _SESSION_MODEL_CACHE and on_model_selected:
        _safe_notify_session_model(_SESSION_MODEL_CACHE, on_model_selected)

    logger.info("discover_providers(): iniciando búsqueda")

    # Obtener SLDs instalados para excluir duplicados
    try:
        from model_broker.providers import provider_manager
        installed_slds = set()
        for p in provider_manager.providers.values():
            url = getattr(p, "_base_url", "")
            if url:
                from urllib.parse import urlparse
                parsed = urlparse(url)
                if parsed.hostname:
                    parts = parsed.hostname.split('.')
                    if len(parts) >= 2:
                        installed_slds.add(parts[-2].lower())
    except Exception:
        installed_slds = set()

    # A-04: prompt en el idioma de la aplicación
    lang_name = _researcher._lang_name
    prompt = f"""Busca en la web proveedores de IA que ofrezcan APIs de LLM (chat/completions) accesibles en 2025-2026.

Necesito que encuentres proveedores que NO sean los siguientes (ya los tengo):
EXCLUIDOS: OpenAI, Anthropic, Google Gemini, DeepSeek, Mistral, Cohere, Cloudflare, SambaNova, HuggingFace, Groq, Together AI, OpenRouter, Fireworks AI, Perplexity, xAI (Grok), Cerebras, SiliconFlow, Novita AI, GitHub Models, AI21 Labs, DeepInfra, Moonshot AI (Kimi), Zhipu AI (GLM), OctoAI, Chutes AI.

Para CADA proveedor nuevo que encuentres, proporciona EXACTAMENTE en este formato (texto plano, uno por línea, separados por ---):

NOMBRE: nombre corto del proveedor (sin espacios, para usar como ID)
DISPLAY_NAME: nombre comercial completo
BASE_URL: URL base del endpoint API (ej: https://api.ejemplo.com/v1)
WEBSITE: URL del sitio web principal del proveedor (ej: https://www.ejemplo.com)
TIPO_API: openai_compat, anthropic, ollama, gemini o cohere
DESCRIPCION: Una frase describiendo qué ofrece
TIER_FREE: Si tiene tier gratuito, describirlo brevemente. Si no, escribir "No tiene"

---
NOMBRE: ...
DISPLAY_NAME: ...
BASE_URL: ...
WEBSITE: ...
TIPO_API: ...
DESCRIPCION: ...
TIER_FREE: ...

REGLAS:
1. Encuentra al menos 10-15 proveedores nuevos que no estén en la lista de excluidos.
2. Los proveedores deben tener API accesible y documentación pública.
3. Toda la información debe estar en {lang_name}.
4. Prioriza proveedores con tier gratuito.
5. Incluye URLs base reales y verificables.
6. El TIPO_API debe ser openai_compat para la mayoría (es el estándar).
7. Incluye SIEMPRE el campo WEBSITE con la URL del sitio principal.
8. Responde SOLO con los proveedores en el formato indicado, sin texto adicional."""

    try:
        from model_broker.broker import ModelBroker
        broker = ModelBroker()

        # A-03: reutilizar modelo de sesión
        call_kwargs = {
            "task_type": "analysis",
            "messages": [
                {"role": "system", "content": f"Eres un asistente que busca información en la web sobre proveedores de APIs de IA. Respondes SIEMPRE en {lang_name}. Sigues exactamente el formato solicitado."},
                {"role": "user", "content": prompt},
            ],
            "preferred_capabilities": ["web_search", "search", "browse", "grounding"],
            "max_tokens": 10000,
            "temperature": 0.3,
            "max_fallbacks": 3,
            "on_model_selected": on_model_selected,
        }
        if _SESSION_MODEL_CACHE:
            call_kwargs["model_id"] = _SESSION_MODEL_CACHE

        result = broker.call(**call_kwargs)

        if result.get("success") and result.get("content"):
            content = result["content"].strip()
            model_used = result.get("model_used", "")
            provider_used = result.get("provider", "")

            # A-03: guardar modelo de sesión
            if model_used:
                if provider_used:
                    _SESSION_MODEL_CACHE = provider_used + "/" + model_used
                else:
                    _SESSION_MODEL_CACHE = model_used

            providers = _parse_discover_text(content)

            # Filtrar instalados por SLD
            filtered_names = []
            kept = []
            for p in providers:
                is_dup = False
                for url_field in ("base_url", "website"):
                    p_url = p.get(url_field, "")
                    if not p_url:
                        continue
                    try:
                        from urllib.parse import urlparse
                        parsed = urlparse(p_url)
                        if parsed.hostname:
                            parts = parsed.hostname.split('.')
                            if len(parts) >= 2:
                                sld = parts[-2].lower()
                                if sld in installed_slds:
                                    filtered_names.append(p.get("display_name", p["name"]) + " (" + parsed.hostname + ")")
                                    is_dup = True
                                    break
                    except Exception:
                        pass
                if not is_dup:
                    kept.append(p)
            providers = kept

            # A-01: investigación de cada candidato con _researcher.research()
            # R-09: notificar proveedor investigando y modelos al terminar
            researched_count = 0
            for p in providers:
                display = p.get("display_name", p["name"])
                if progress_callback:
                    progress_callback("researching", {"provider": display})
                res = _researcher.research(
                    name=p["name"],
                    display_name=display,
                    base_url=p.get("base_url", ""),
                    website=p.get("website", ""),
                    api_type=p.get("api_type", "openai_compat"),
                    broker=broker,
                    on_model_selected=on_model_selected,
                )
                if res.get("success") and res.get("research"):
                    p["research_data"] = res["research"]
                    # A-02: usar provider_info en formato catálogo
                    if res.get("provider_info"):
                        p.update(res["provider_info"])
                    researched_count += 1
                    if progress_callback:
                        progress_callback("researched", {
                            "provider": display,
                            "model_count": res.get("model_count", 0),
                        })

            logger.info(f"discover_providers(): {len(providers)} descubiertos, {researched_count} investigados, {len(filtered_names)} filtrados")

            _DISCOVERED_PROVIDERS = providers
            _DISCOVERED_HAS_DATA = True
            save_discovered_providers()  # R-15: persistir al archivo

            return {
                "success": True,
                "providers": providers,
                "from_cache": False,
                "model_used": _SESSION_MODEL_CACHE or model_used,
                "researched_count": researched_count,
                "filtered_by_url": filtered_names,
            }
        else:
            error = result.get("error", "Respuesta vacía")
            return {"success": False, "providers": [], "error": error,
                    "model_used": model_used}

    except Exception as e:
        logger.error(f"discover_providers(): error: {e}")
        return {"success": False, "providers": [], "error": str(e)}


def _parse_discover_text(text: str) -> List[dict]:
    """Parsea la respuesta de discover_providers en lista de dicts."""
    providers = []
    # Separar por ---
    blocks = _re.split(r"---+", text)

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        entry = {}
        for line in block.split("\n"):
            line = line.strip()
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip().upper()
            value = value.strip()
            if key == "NOMBRE" and value:
                entry["name"] = _re.sub(r"[^a-zA-Z0-9_-]", "", value).lower()
            elif key == "DISPLAY_NAME":
                entry["display_name"] = value
            elif key == "BASE_URL":
                entry["base_url"] = value
            elif key == "WEBSITE":
                entry["website"] = value
            elif key == "TIPO_API":
                entry["api_type"] = value
            elif key == "DESCRIPCION":
                entry["description"] = value
            elif key == "TIER_FREE":
                entry["free_tier_info"] = value

        if "name" in entry and "base_url" in entry:
            # Defaults para campos faltantes
            entry.setdefault("display_name", entry["name"])
            entry.setdefault("api_type", "openai_compat")
            entry.setdefault("description", "")
            entry.setdefault("free_tier_info", "")
            entry.setdefault("confidence", 65)
            entry.setdefault("prefix", entry["name"][:3].upper())
            providers.append(entry)

    return providers


def get_provider_listbox_data() -> Dict[str, Any]:
    """Combina proveedores instalados (rojo) + descubiertos (blanco)."""
    # Instalados (rojo)
    installed = []
    try:
        from model_broker.providers import provider_manager
        for pname, prov in provider_manager.providers.items():
            installed.append({
                "name": prov.name,
                "display_name": getattr(prov, '_display_name', prov.name) or prov.name,
                "source": "static",
                "model_count": len(prov.get_models()) if prov.is_available() else 0,
                "available": prov.is_available(),
                "confidence": int(getattr(prov, 'confidence_score', 70)),
            })
        # Dinámicos instalados
        for cfg in ProviderInstaller._load_dynamic_configs():
            if cfg["name"] in provider_manager.providers:
                continue  # Ya está en static
            installed.append({
                "name": cfg["name"],
                "display_name": cfg.get("display_name", cfg["name"]),
                "source": "dynamic",
                "model_count": 0,
                "available": False,
                "confidence": int(cfg.get("confidence", 65)),
            })
    except Exception as e:
        logger.warning("get_provider_listbox_data installed error: %s", e)

    # Descubiertos (blanco) — excluir los ya instalados
    installed_names = {p["name"] for p in installed}
    discovered = []
    for p in _DISCOVERED_PROVIDERS:
        if p.get("name") not in installed_names:
            # Limpiar campos internos (empezan con _)
            cleaned = {k: v for k, v in p.items() if not k.startswith("_")}
            discovered.append(cleaned)

    return {"installed": installed, "discovered": discovered}


# ===========================================================================
#  VALIDACION AUTOCONTENIDA — Tests de provider_installer.py
# ===========================================================================
def _run_validation() -> None:
    """Validacion autocontenida de provider_installer.py.

    Ejecutar con:
        python provider_installer.py --validate
    """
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

    # ----------------------------------------------------------------
    # 1. _find_project_data_dir()
    # ----------------------------------------------------------------
    print("\n  --- 1. _find_project_data_dir ---")
    d = _find_project_data_dir()
    _check("returns Path", isinstance(d, Path))
    _check("ends in 'data'", str(d).endswith("data"))

    # ----------------------------------------------------------------
    # 2. get_catalog_entry(name)
    # ----------------------------------------------------------------
    print("\n  --- 2. get_catalog_entry ---")
    e_openai = get_catalog_entry("openai")
    _check("openai found", e_openai is not None)
    _check("openai is tuple(len=2)", e_openai is not None and len(e_openai) == 2)
    _check("openai api_type=openai_compat", e_openai is not None and e_openai[1] == "openai_compat")
    _check("openai has base_url", e_openai is not None and "base_url" in e_openai[0])
    _check("openai has display_name", e_openai is not None and "display_name" in e_openai[0])

    e_anth = get_catalog_entry("anthropic")
    _check("anthropic api_type=anthropic", e_anth is not None and e_anth[1] == "anthropic")

    e_gem = get_catalog_entry("gemini")
    _check("gemini api_type=gemini", e_gem is not None and e_gem[1] == "gemini")

    e_oll = get_catalog_entry("ollama")
    _check("ollama api_type=ollama", e_oll is not None and e_oll[1] == "ollama")

    e_coh = get_catalog_entry("cohere")
    _check("cohere has api_type_override='cohere'",
           e_coh is not None and e_coh[0].get("api_type_override") == "cohere")

    _check("nonexistent returns None", get_catalog_entry("nonexistent_xyz") is None)

    # ----------------------------------------------------------------
    # 3. get_all_catalog_entries()
    # ----------------------------------------------------------------
    print("\n  --- 3. get_all_catalog_entries ---")
    all_ents = get_all_catalog_entries()
    _check("returns list", isinstance(all_ents, list))
    _check("has >= 15 entries", len(all_ents) >= 15)
    _check("each has api_type", all("api_type" in e for e in all_ents))
    _check("each has name", all("name" in e for e in all_ents))
    _check("includes openai", any(e["name"] == "openai" for e in all_ents))

    # ----------------------------------------------------------------
    # 4. PROVIDER_CATALOG structure
    # ----------------------------------------------------------------
    print("\n  --- 4. PROVIDER_CATALOG ---")
    _check("has openai_compat", "openai_compat" in PROVIDER_CATALOG)
    _check("has anthropic", "anthropic" in PROVIDER_CATALOG)
    _check("has gemini", "gemini" in PROVIDER_CATALOG)
    _check("has ollama", "ollama" in PROVIDER_CATALOG)
    _check("openai_compat has providers list",
           isinstance(PROVIDER_CATALOG["openai_compat"].get("providers"), list))
    _check("openai_compat has >10 providers",
           len(PROVIDER_CATALOG["openai_compat"]["providers"]) > 10)

    # ----------------------------------------------------------------
    # 5. _CATALOG_INDEX
    # ----------------------------------------------------------------
    print("\n  --- 5. _CATALOG_INDEX ---")
    _check("is dict", isinstance(_CATALOG_INDEX, dict))
    for expected in ("openai", "groq", "anthropic", "gemini", "ollama"):
        _check(f"has '{expected}'", expected in _CATALOG_INDEX)
    _check("openai entry is tuple", isinstance(_CATALOG_INDEX["openai"], tuple))

    # ----------------------------------------------------------------
    # 6. DynamicProvider class
    # ----------------------------------------------------------------
    print("\n  --- 6. DynamicProvider ---")
    cfg_oai = {
        "name": "test_oai", "api_key": "sk-test",
        "base_url": "https://api.openai.com/v1/", "api_type": "openai_compat",
        "confidence": 80,
    }
    dp = DynamicProvider(cfg_oai)
    _check("instantiates", dp is not None)
    _check("name = test_oai", dp.name == "test_oai")
    _check("strips trailing slash", dp._base_url == "https://api.openai.com/v1")
    _check("confidence_score = 80", dp.confidence_score == 80)

    dp_def = DynamicProvider({"name": "x", "base_url": "http://x", "api_type": "ollama"})
    _check("default confidence = 70", dp_def.confidence_score == 70)

    dp_empty = DynamicProvider({"name": "e", "base_url": "", "api_type": "ollama"})
    _check("empty base_url stays empty", dp_empty._base_url == "")

    # Auth headers
    dp_ant = DynamicProvider({"name": "ta", "api_key": "ant-key", "base_url": "https://api.anthropic.com", "api_type": "anthropic"})
    h_ant = dp_ant._get_auth_headers()
    _check("anthropic: x-api-key set", h_ant.get("x-api-key") == "ant-key")
    _check("anthropic: has anthropic-version", h_ant.get("anthropic-version") == "2023-06-01")
    _check("anthropic: no Bearer", "Authorization" not in h_ant)

    dp_gem = DynamicProvider({"name": "tg", "api_key": "gem-key", "base_url": "https://genai", "api_type": "gemini"})
    h_gem = dp_gem._get_auth_headers()
    _check("gemini: no x-api-key", "x-api-key" not in h_gem)
    _check("gemini: no Bearer", "Authorization" not in h_gem)

    dp_ol = DynamicProvider({"name": "to", "base_url": "http://localhost:11434", "api_type": "ollama"})
    h_ol = dp_ol._get_auth_headers()
    _check("ollama: no Bearer", "Authorization" not in h_ol)

    # Custom config fields
    dp_c = DynamicProvider({
        "name": "tc", "api_key": "k", "base_url": "https://api.ex.com/v1/",
        "api_type": "openai_compat", "models_endpoint": "/v1/models",
        "models_response_key": "models", "model_id_key": "name",
        "context_field": "context_window", "is_free_default": False,
        "chat_endpoint": "/v1/chat/completions",
    })
    _check("custom models_endpoint", dp_c._models_endpoint == "/v1/models")
    _check("custom models_response_key", dp_c._models_response_key == "models")
    _check("custom model_id_key", dp_c._model_id_key == "name")
    _check("custom context_field", dp_c._context_field == "context_window")
    _check("custom is_free_default=False", dp_c._is_free_default is False)
    _check("custom chat_endpoint", dp_c._chat_endpoint == "/v1/chat/completions")

    # _safe_extract_content
    _check("extract content normal", DynamicProvider._safe_extract_content({"choices": [{"message": {"content": "Hi"}}]}) == "Hi")
    _check("extract content empty choices", DynamicProvider._safe_extract_content({"choices": []}) == "")
    _check("extract content no key", DynamicProvider._safe_extract_content({}) == "")
    _check("extract content None msg", DynamicProvider._safe_extract_content({"choices": [{"message": None}]}) == "")
    _check("extract content custom default", DynamicProvider._safe_extract_content({}, "fb") == "fb")

    # ----------------------------------------------------------------
    # 7. ProviderInstaller
    # ----------------------------------------------------------------
    print("\n  --- 7. ProviderInstaller ---")
    _check("_load_dynamic_configs returns list", isinstance(ProviderInstaller._load_dynamic_configs(), list))
    _check("_config_path returns Path", isinstance(ProviderInstaller._config_path(), Path))

    # validate_key: unknown provider (no API call)
    vr = ProviderInstaller.validate_key("nonexistent_xyz_prov", "fake-key")
    _check("validate_key unknown -> valid=False", vr.get("valid") is False)
    _check("validate_key unknown -> has error", "no encontrado" in vr.get("error", ""))

    # validate_key: cloudflare sin account_id
    vcf = ProviderInstaller.validate_key("cloudflare", "fake-token")
    _check("validate_key cloudflare no acct -> valid=False", vcf.get("valid") is False)
    _check("validate_key cloudflare -> error mentions Account ID", "Account ID" in vcf.get("error", ""))

    # validate_key: ollama custom sin servidor (no lanza error, retorna 0 modelos)
    vol = ProviderInstaller.validate_key("ollama", "", custom_config={
        "name": "test_oll", "base_url": "http://localhost:19999", "api_type": "ollama"
    })
    _check("validate_key ollama no server -> models_count=0", vol.get("models_count") == 0)

    # ----------------------------------------------------------------
    # 8. _parse_discover_text()
    # ----------------------------------------------------------------
    print("\n  --- 8. _parse_discover_text ---")
    disc_txt = """NOMBRE: test_prov_1
DISPLAY_NAME: Test Provider One
BASE_URL: https://api.testone.com/v1
WEBSITE: https://www.testone.com
TIPO_API: openai_compat
DESCRIPCION: Un proveedor de prueba
TIER_FREE: 10 peticiones gratis al dia
---
NOMBRE: test_prov_2
DISPLAY_NAME: Test Provider Two
BASE_URL: https://api.testtwo.com/v1
WEBSITE: https://www.testtwo.com
TIPO_API: anthropic
DESCRIPCION: Otro proveedor
TIER_FREE: No tiene
"""
    parsed = _parse_discover_text(disc_txt)
    _check("returns list", isinstance(parsed, list))
    _check("parses 2 providers", len(parsed) == 2)
    _check("first name sanitized", parsed[0]["name"] == "test_prov_1")
    _check("first display_name", parsed[0]["display_name"] == "Test Provider One")
    _check("first base_url", parsed[0]["base_url"] == "https://api.testone.com/v1")
    _check("first website", parsed[0]["website"] == "https://www.testone.com")
    _check("second api_type", parsed[1]["api_type"] == "anthropic")
    _check("entry has confidence=65", parsed[0].get("confidence") == 65)
    _check("entry has prefix=TES", parsed[0].get("prefix") == "TES")
    _check("empty returns []", _parse_discover_text("") == [])
    _check("no name/base_url returns []", _parse_discover_text("DISPLAY_NAME: Foo\nDESCRIPCION: Bar") == [])

    # ----------------------------------------------------------------
    # 9. ProviderResearcher._parse() (unified parser, A-01)
    # ----------------------------------------------------------------
    print("\n  --- 9. ProviderResearcher._parse ---")
    pr_kv = ProviderResearcher._parse(
        "OBTENER_KEY: https://example.com/signup\n"
        "PASOS: 1. Crear cuenta\n"
        "ENV_KEY: EXAMPLE_API_KEY\n"
        "BASE_URL: https://api.example.com/v1\n"
        "TIER_FREE: 100 peticiones\n"
        "MODELOS: modelo-a, modelo-b\n"
        "PRECIOS: $0.001/req\n"
        "TIPS: Usar proxy\n"
        "PROBLEMAS: Geo-bloqueo"
    )
    _check("returns dict", isinstance(pr_kv, dict))
    _check("parses OBTENER_KEY", pr_kv.get("signup_url") == "https://example.com/signup")
    _check("parses ENV_KEY", pr_kv.get("config_env_key") == "EXAMPLE_API_KEY")

    pr_empty = ProviderResearcher._parse("")
    _check("empty string -> all empty values", all(v == "" for v in pr_empty.values()))

    # ----------------------------------------------------------------
    # 9b. ProviderResearcher._to_provider_format() (A-02)
    # ----------------------------------------------------------------
    print("\n  --- 9b. ProviderResearcher._to_provider_format ---")
    research_sample = {
        "config_env_key": "TEST_API_KEY",
        "config_base_url": "https://api.test.com/v1",
        "free_tier": "100 peticiones/mes",
        "signup_url": "https://test.com/signup",
    }
    fmt = ProviderResearcher._to_provider_format("test", "Test Provider", research_sample)
    _check("has name", fmt["name"] == "test")
    _check("has display_name", fmt["display_name"] == "Test Provider")
    _check("has env_key", fmt["env_key"] == "TEST_API_KEY")
    _check("has base_url from research", fmt["base_url"] == "https://api.test.com/v1")
    _check("has free_tier_info", fmt["free_tier_info"] == "100 peticiones/mes")
    _check("has signup_url", fmt["signup_url"] == "https://test.com/signup")
    _check("prefix derived from env_key", fmt["prefix"] == "TES")
    _check("status available", fmt["status"] == "available")

    # A-02: evidencia — las claves del resultado coinciden con la estructura del catálogo
    catalog_keys = {"name", "display_name", "base_url", "env_key", "prefix",
                    "confidence", "docs_url", "signup_url", "free_tier_info",
                    "notes", "api_type", "status", "is_custom", "is_discovered",
                    "models_available", "pricing", "known_issues", "signup_steps"}
    _check("A-02: todas las claves del catálogo estan presentes",
           catalog_keys.issubset(set(fmt.keys())))

    # R-20/A-01: evidencia — ambos caminos usan la misma instancia ProviderResearcher
    _check("R-20/A-01: _researcher es instancia de ProviderResearcher",
           isinstance(_researcher, ProviderResearcher))
    _check("R-20/A-01: _researcher tiene metodo research",
           hasattr(_researcher, 'research') and callable(_researcher.research))

    # ----------------------------------------------------------------
    # 9c. _count_models() (A-03 helper)
    # ----------------------------------------------------------------
    print("\n  --- 9c. _count_models ---")
    _check("3 models", _count_models("a, b, c") == 3)
    _check("empty string", _count_models("") == 0)
    _check("single model", _count_models("gpt-4o") == 1)

    # ----------------------------------------------------------------
    # 9d. _APP_LANGUAGE and _SESSION_MODEL_CACHE (A-03/A-04)
    # ----------------------------------------------------------------
    print("\n  --- 9d. A-03/A-04 module variables ---")
    _check("_APP_LANGUAGE is 'es'", _APP_LANGUAGE == "es")
    _check("get_session_model() is None initially", get_session_model() is None)
    set_session_model("google/gemini-2.5-flash")
    _check("set_session_model works", get_session_model() == "google/gemini-2.5-flash")
    _check("get_session_model returns it", get_session_model() == "google/gemini-2.5-flash")
    restore_session_model("openai/gpt-4o")
    _check("restore_session_model works", get_session_model() == "openai/gpt-4o")
    set_session_model(None)  # reset

    # ----------------------------------------------------------------
    # 10. _is_chat_model()
    # ----------------------------------------------------------------
    print("\n  --- 10. _is_chat_model ---")
    _check("gpt-4o is chat", _is_chat_model("gpt-4o") is True)
    _check("text-embedding-3-small not chat", _is_chat_model("text-embedding-3-small") is False)
    _check("whisper-1 not chat", _is_chat_model("whisper-1") is False)
    _check("tts-1 not chat", _is_chat_model("tts-1") is False)
    _check("dall-e-3 not chat", _is_chat_model("dall-e-3") is False)
    _check("empty not chat", _is_chat_model("") is False)
    _check("guard-rails not chat", _is_chat_model("guard-rails") is False)

    # ----------------------------------------------------------------
    # 11. _infer_capabilities()
    # ----------------------------------------------------------------
    print("\n  --- 11. _infer_capabilities ---")
    c1 = _infer_capabilities("gpt-4o", 128000)
    _check("gpt-4o has long_context", "long_context" in c1)
    _check("gpt-4o caps is non-empty list", isinstance(c1, list) and len(c1) > 0)

    c2 = _infer_capabilities("pixtral-large", 32000)
    _check("pixtral has vision", "vision" in c2)

    c3 = _infer_capabilities("deepseek-coder-v2", 8192)
    _check("deepseek-coder has coding", "coding" in c3)

    c4 = _infer_capabilities("deepseek-r1", 8192)
    _check("deepseek-r1 has reasoning", "reasoning" in c4)

    c5 = _infer_capabilities("llama-3-8b", 8192)
    _check("basic model has general", "general" in c5)

    # ----------------------------------------------------------------
    # 12. _flatten_value()
    # ----------------------------------------------------------------
    print("\n  --- 12. _flatten_value ---")
    _check("None -> ''", _flatten_value(None) == "")
    _check("str -> str", _flatten_value("hello") == "hello")
    _check("int -> str", _flatten_value(42) == "42")
    _check("list joins comma", "model-a" in _flatten_value(["model-a", "model-b"]))
    _check("dict list includes name", "m1" in _flatten_value([{"name": "m1", "context_length": 4096}]))
    _check("dict joins semicolons", "key1: val1" in _flatten_value({"key1": "val1"}))

    # ----------------------------------------------------------------
    # 13. get_provider_listbox_data()
    # ----------------------------------------------------------------
    print("\n  --- 13. get_provider_listbox_data ---")
    lb = get_provider_listbox_data()
    _check("returns dict", isinstance(lb, dict))
    _check("has 'installed' key", "installed" in lb)
    _check("has 'discovered' key", "discovered" in lb)
    _check("'installed' is list", isinstance(lb["installed"], list))
    _check("'discovered' is list", isinstance(lb["discovered"], list))

    # ----------------------------------------------------------------
    # 14. SLD comparison (logica de Tarea 6)
    # ----------------------------------------------------------------
    print("\n  --- 14. SLD comparison (Tarea 6 logic) ---")
    from urllib.parse import urlparse
    def _sld(url):
        h = urlparse(url).hostname
        return h.split('.')[-2].lower() if h and '.' in h else h
    _check("same domain same SLD", _sld('https://api.openai.com/v1') == _sld('https://api.openai.com/v1/models'))
    _check("diff domain diff SLD", _sld('https://api.openai.com/v1') != _sld('https://api.groq.com/v1'))
    _check("cerebras.ai vs cerebras.net same SLD", _sld('https://api.cerebras.ai/v1') == _sld('https://api.cerebras.net'))
    _check("urlparse hostname works", urlparse('https://www.example.com:8080/path').hostname == 'www.example.com')

    # ----------------------------------------------------------------
    # RESULTADO
    # ----------------------------------------------------------------
    total = passed + failed
    print(f"\n{'='*60}")
    print(f"  provider_installer.py — Validacion autocontenida")
    print(f"  {total} checks en 14 categorias")
    print(f"{'='*60}")
    print(f"\nResultado: {passed}/{total} PASS")
    print(f"{'='*60}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    _run_validation()
