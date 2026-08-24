# model_broker/data/reset_caches.py
# Genera pool_cache.json y health_cache.json vacios.
# Ubicacion destino: colocar ESTE fichero en model_broker/data/
#                 y ejecutar: python reset_caches.py
# Los JSON se crean junto a este script (model_broker/data/).

import json
import os
from pathlib import Path


def main():
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    pool_path = data_dir / "pool_cache.json"
    health_path = data_dir / "health_cache.json"

    pool_empty = {"version": 1, "timestamp": 0, "entries": []}
    health_empty = {"version": 1, "timestamp": 0, "models": {}}

    # Escritura atomica (tmp + rename) para evitar corrupcion
    for path, data in [(pool_path, pool_empty), (health_path, health_empty)]:
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        tmp.replace(path)
        print(f"  Creado: {path} ({os.path.getsize(path)} bytes)")

    print("Caches vaciados correctamente.")


if __name__ == "__main__":
    main()
