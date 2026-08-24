# model_broker/full_scan.py — Herramienta de diagnóstico escalonado
# Phase 2: Two-phase probing — in-memory, flush solo en phase change o exit.
#
# Uso:
#   python -m model_broker.full_scan              # Escaneo completo
#   python -m model_broker.full_scan --phase 1    # Solo fase 1 (catálogo)
#   python -m model_broker.full_scan --phase 2    # Solo fase 2 (probing)
#   python -m model_broker.full_scan --json       # Output JSON
#
# Restricciones de diseño:
#   - NO deduplicación: mismo modelo de 2 providers = 2 entries
#   - Mínimo I/O disco: todo in-memory durante probes
#   - Flush a disco SOLO al cambiar de fase o al salir (atexit)
#   - Staggered: probes con delay entre llamadas para no saturar rate limits

import sys
import os
import json
import time
import logging
import argparse
import asyncio
import atexit
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field, asdict

logger = logging.getLogger("model_broker.full_scan")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ScanResult:
    """Resultado de un solo probe."""
    model_id: str
    provider: str
    phase: int  # 1=catálogo, 2=probing real
    status: str  # available, failed, rate_limited, payment_required, etc.
    latency_ms: int = 0
    error: str = ""
    arena_score: Optional[float] = None
    context_length: int = 0
    is_free: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class PhaseSummary:
    """Resumen de una fase completa."""
    phase: int
    phase_name: str
    total_models: int = 0
    available: int = 0
    failed: int = 0
    rate_limited: int = 0
    payment_required: int = 0
    unknown: int = 0
    model_removed: int = 0
    temporarily_unavailable: int = 0
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# FullScanner
# ---------------------------------------------------------------------------

class FullScanner:
    """Escaneo completo de modelos en dos fases.

    Fase 1 (Catálogo): Lee todos los modelos de providers sin hacer llamadas.
        - Obtiene pricing, context_length, capabilities desde catálogos JSON.
        - Aplica arena scores desde cache local.
        - Aplica health status desde cache local.
        - NO hace probes de red.

    Fase 2 (Probing): Para modelos con status=unknown de la Fase 1:
        - Hace probes reales con un mensaje mínimo.
        - Staggered: delay configurable entre probes.
        - In-memory: los resultados se acumulan en self.results.
        - Flush a disco al terminar la fase o al salir (atexit).
    """

    # Delay entre probes (segundos) para no saturar rate limits
    DEFAULT_PROBE_DELAY = 0.5
    # Timeout por probe (segundos)
    PROBE_TIMEOUT = 15
    # Max concurrent probes
    MAX_CONCURRENT_PROBES = 3
    # Mensaje de probe mínimo
    PROBE_MESSAGE = [{"role": "user", "content": "Hi"}]
    PROBE_MAX_TOKENS = 5

    def __init__(self, probe_delay: float = None, probe_timeout: int = None):
        self.probe_delay = probe_delay or self.DEFAULT_PROBE_DELAY
        self.probe_timeout = probe_timeout or self.PROBE_TIMEOUT
        self.results: List[ScanResult] = []
        self.phase1_summary: Optional[PhaseSummary] = None
        self.phase2_summary: Optional[PhaseSummary] = None
        self._current_phase = 0
        self._flush_registered = False

    # ------------------------------------------------------------------
    # Fase 1: Catálogo
    # ------------------------------------------------------------------

    def run_phase1(self) -> PhaseSummary:
        """Escaneo de catálogo: sin llamadas de red, solo datos locales."""
        self._current_phase = 1
        logger.info("=" * 60)
        logger.info("FASE 1: Escaneo de catálogo (sin llamadas de red)")
        logger.info("=" * 60)

        from model_broker.providers import provider_manager
        from model_broker import arena_fetcher
        from model_broker import model_health

        t0 = time.time()
        summary = PhaseSummary(phase=1, phase_name="catalogo")

        all_models = provider_manager.get_all_models_with_provider()
        logger.info("Fase 1: %d modelos de %d providers",
                    len(all_models), len(provider_manager.providers))

        for m in all_models:
            prefixed_id = m.get("prefixed_id", "")
            base_id = m.get("base_id", m.get("id", ""))
            provider_name = m.get("provider", "")
            if not base_id:
                continue

            # Health desde cache
            health_status = model_health.get_status(base_id)

            # Arena score desde cache
            arena_score = arena_fetcher.get_score_for_model(base_id, None)

            result = ScanResult(
                model_id=base_id,
                provider=provider_name,
                phase=1,
                status=health_status or "unknown",
                arena_score=arena_score,
                context_length=m.get("context_length", 0) or 0,
                is_free=bool(m.get("is_free", False) or m.get("is_free_tier", False)),
            )
            self.results.append(result)
            summary.total_models += 1
            self._increment_status(summary, health_status or "unknown")

        summary.elapsed_seconds = round(time.time() - t0, 2)
        self.phase1_summary = summary

        logger.info("Fase 1 completada en %.1fs: %d modelos", summary.elapsed_seconds, summary.total_models)
        logger.info("  available=%d  failed=%d  rate_limited=%d  payment_required=%d  unknown=%d",
                    summary.available, summary.failed, summary.rate_limited,
                    summary.payment_required, summary.unknown)

        # Flush al cambiar de fase
        self._flush_results()

        return summary

    # ------------------------------------------------------------------
    # Fase 2: Probing real
    # ------------------------------------------------------------------

    def run_phase2(self) -> PhaseSummary:
        """Probing real de modelos con status=unknown de la Fase 1."""
        self._current_phase = 2
        logger.info("=" * 60)
        logger.info("FASE 2: Probing real (modelos con status=unknown)")
        logger.info("=" * 60)

        from model_broker.providers import provider_manager
        from model_broker import model_health

        t0 = time.time()
        summary = PhaseSummary(phase=2, phase_name="probing")

        # Filtrar candidatos: solo unknown/failed/payment_required
        candidates = [
            r for r in self.results
            if r.phase == 1 and r.status in ("unknown", "failed", "payment_required")
        ]
        # No deduplicar: cada (provider, model) es independiente
        logger.info("Fase 2: %d candidatos para probing (de %d totales)",
                    len(candidates), len(self.results))

        if not candidates:
            logger.info("Fase 2: no hay candidatos, saltando")
            summary.elapsed_seconds = 0.0
            self.phase2_summary = summary
            return summary

        # Registrar atexit para flush si hay interrupción
        self._ensure_flush_on_exit()

        # Probing secuencial con stagger (thread-safe para callbacks)
        probed = 0
        for candidate in candidates:
            t_probe = time.time()
            try:
                result = self._probe_single(candidate)
                self.results.append(result)
                summary.total_models += 1
                self._increment_status(summary, result.status)
                probed += 1

                if result.status == "available":
                    logger.info("  [%d/%d] %s via %s -> %s (%dms)",
                                probed, len(candidates),
                                result.model_id, result.provider,
                                result.status, result.latency_ms)
                else:
                    logger.debug("  [%d/%d] %s via %s -> %s: %s",
                                 probed, len(candidates),
                                 result.model_id, result.provider,
                                 result.status, result.error[:80])

            except Exception as e:
                logger.debug("  [%d/%d] %s via %s -> ERROR: %s",
                             probed, len(candidates),
                             candidate.model_id, candidate.provider, e)
                summary.total_models += 1
                summary.failed += 1

            # Stagger delay
            if probed < len(candidates):
                time.sleep(self.probe_delay)

        summary.elapsed_seconds = round(time.time() - t0, 2)
        self.phase2_summary = summary

        logger.info("Fase 2 completada en %.1fs: %d modelos probados", summary.elapsed_seconds, summary.total_models)
        logger.info("  available=%d  failed=%d  rate_limited=%d  payment_required=%d  unknown=%d",
                    summary.available, summary.failed, summary.rate_limited,
                    summary.payment_required, summary.unknown)

        # Flush final
        self._flush_results()

        return summary

    def _probe_single(self, candidate: ScanResult) -> ScanResult:
        """Probe un solo modelo. In-memory, sin flush."""
        from model_broker.providers import provider_manager
        from model_broker import model_health

        t0 = time.time()
        model_id = candidate.model_id
        provider_name = candidate.provider

        try:
            # Buscar el provider
            if provider_name not in provider_manager.providers:
                return ScanResult(
                    model_id=model_id, provider=provider_name, phase=2,
                    status="failed", error=f"Provider '{provider_name}' no encontrado",
                    arena_score=candidate.arena_score,
                    context_length=candidate.context_length,
                    is_free=candidate.is_free,
                )

            provider = provider_manager.providers[provider_name]
            translated_id = provider_manager.translate_model_id(model_id, provider_name)

            result = provider.call(
                translated_id, self.PROBE_MESSAGE, self.PROBE_MAX_TOKENS, 0.0
            )

            latency_ms = int((time.time() - t0) * 1000)

            if result.get("success"):
                health_status = "available"
                model_health.mark_available(model_id, provider_name)
                logger.debug("  Probe OK: %s via %s (%dms)", model_id, provider_name, latency_ms)
            else:
                error_str = str(result.get("error", "unknown"))
                http_code = result.get("http_status") or 0

                # Clasificar error usando model_health
                if http_code == 429:
                    health_status = "rate_limited"
                    model_health.mark_rate_limited(model_id, provider_name)
                elif http_code == 402:
                    health_status = "payment_required"
                    model_health.mark_payment_required(model_id, provider_name)
                elif http_code == 404 or http_code == 401:
                    health_status = "model_removed"
                    model_health.mark_model_removed(model_id)
                else:
                    health_status = "failed"
                    model_health.mark_failed(model_id, provider_name, error_str)

                logger.debug("  Probe FAIL: %s via %s -> %s (%dms): %s",
                             model_id, provider_name, health_status, latency_ms, error_str[:60])

            return ScanResult(
                model_id=model_id, provider=provider_name, phase=2,
                status=health_status, latency_ms=latency_ms,
                error="" if health_status == "available" else str(result.get("error", "")),
                arena_score=candidate.arena_score,
                context_length=candidate.context_length,
                is_free=candidate.is_free,
            )

        except Exception as e:
            latency_ms = int((time.time() - t0) * 1000)
            error_str = str(e)
            try:
                model_health.mark_failed(model_id, provider_name, error_str)
            except Exception:
                pass
            return ScanResult(
                model_id=model_id, provider=provider_name, phase=2,
                status="failed", latency_ms=latency_ms, error=error_str,
                arena_score=candidate.arena_score,
                context_length=candidate.context_length,
                is_free=candidate.is_free,
            )

    # ------------------------------------------------------------------
    # Flush
    # ------------------------------------------------------------------

    def _ensure_flush_on_exit(self):
        """Registra atexit para flush si no está ya registrado."""
        if not self._flush_registered:
            atexit.register(self._flush_results)
            self._flush_registered = True

    def _flush_results(self):
        """Flush de resultados y health cache a disco."""
        try:
            from model_broker import model_health
            # Flush health cache (model_health maneja su propio archivo)
            model_health.flush_to_disk()
            logger.debug("full_scan: health cache flusheado a disco")
        except Exception as e:
            logger.warning("full_scan: error flusheando health cache: %s", e)

        # Guardar resultados del scan
        try:
            scan_data = {
                "timestamp": time.time(),
                "phase1_summary": asdict(self.phase1_summary) if self.phase1_summary else None,
                "phase2_summary": asdict(self.phase2_summary) if self.phase2_summary else None,
                "results": [asdict(r) for r in self.results],
            }
            cache_dir = Path(__file__).parent / "data"
            cache_dir.mkdir(parents=True, exist_ok=True)
            scan_path = cache_dir / "full_scan_results.json"
            scan_path.write_text(json.dumps(scan_data, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.debug("full_scan: resultados guardados en %s", scan_path)
        except Exception as e:
            logger.warning("full_scan: error guardando resultados: %s", e)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def get_report(self) -> Dict[str, Any]:
        """Genera un reporte completo del scan."""
        return {
            "phase1": asdict(self.phase1_summary) if self.phase1_summary else None,
            "phase2": asdict(self.phase2_summary) if self.phase2_summary else None,
            "total_results": len(self.results),
            "results": [asdict(r) for r in self.results],
        }

    def print_report(self, json_output: bool = False):
        """Imprime el reporte por stdout."""
        report = self.get_report()

        if json_output:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return

        # Formato legible
        print("\n" + "=" * 70)
        print("FULL SCAN REPORT")
        print("=" * 70)

        if self.phase1_summary:
            s = self.phase1_summary
            print(f"\n--- FASE 1: {s.phase_name} ({s.elapsed_seconds}s) ---")
            print(f"  Total: {s.total_models}")
            print(f"  Available: {s.available}  |  Failed: {s.failed}")
            print(f"  Rate limited: {s.rate_limited}  |  Payment required: {s.payment_required}")
            print(f"  Unknown: {s.unknown}  |  Temporarily unavailable: {s.temporarily_unavailable}")

        if self.phase2_summary:
            s = self.phase2_summary
            print(f"\n--- FASE 2: {s.phase_name} ({s.elapsed_seconds}s) ---")
            print(f"  Probados: {s.total_models}")
            print(f"  Available: {s.available}  |  Failed: {s.failed}")
            print(f"  Rate limited: {s.rate_limited}  |  Payment required: {s.payment_required}")

        # Top modelos por arena score
        scored = [r for r in self.results if r.arena_score is not None]
        scored.sort(key=lambda r: r.arena_score, reverse=True)
        if scored:
            print(f"\n--- TOP 20 POR ARENA SCORE ---")
            for i, r in enumerate(scored[:20]):
                print(f"  {i+1:2d}. {r.arena_score:5.1f}  {r.status:<24s}  {r.model_id} via {r.provider}")

        # Modelos fallen
        failed = [r for r in self.results if r.status == "failed" and r.phase == 2]
        if failed:
            print(f"\n--- MODELOS FALLIDOS ({len(failed)}) ---")
            for r in failed[:20]:
                print(f"  - {r.model_id} via {r.provider}: {r.error[:60]}")

        print(f"\nTotal resultados: {len(self.results)}")
        print("=" * 70)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _increment_status(summary: PhaseSummary, status: str):
        if status == "available":
            summary.available += 1
        elif status == "failed":
            summary.failed += 1
        elif status == "rate_limited":
            summary.rate_limited += 1
        elif status == "payment_required":
            summary.payment_required += 1
        elif status == "model_removed":
            summary.model_removed += 1
        elif status == "temporarily_unavailable":
            summary.temporarily_unavailable += 1
        else:
            summary.unknown += 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="model_broker full_scan — Diagnóstico escalonado de modelos"
    )
    parser.add_argument("--phase", type=int, choices=[1, 2], default=0,
                        help="Ejecutar solo una fase (0=ambas)")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output en formato JSON")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay entre probes en segundos (default: 0.5)")
    parser.add_argument("--timeout", type=int, default=15,
                        help="Timeout por probe en segundos (default: 15)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    scanner = FullScanner(probe_delay=args.delay, probe_timeout=args.timeout)

    if args.phase in (0, 1):
        scanner.run_phase1()

    if args.phase in (0, 2):
        scanner.run_phase2()

    scanner.print_report(json_output=args.json_output)


if __name__ == "__main__":
    main()