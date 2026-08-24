# model_broker/__main__.py
# Punto de entrada para: python -m model_broker
#
# Validacion: este archivo se valida ejecutando test___main__.py
# que verifica: la funcion main() es importable y existe.

from model_broker.app import main


def validate():
    """Validacion atomica: verificar que main() existe y es callable."""
    assert callable(main), "main() no es callable"
    return True


if __name__ == "__main__":
    validate()
    main()