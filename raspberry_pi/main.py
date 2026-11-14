"""Ponto de entrada do monitor de sonolencia no Raspberry Pi.

Mesma logica do PC; a captura usa libcamera (IMX219) via camera.py.
"""

import os

os.environ.setdefault("GST_DEBUG", "0")

from config import build_config_from_args
from monitor import DrowsinessMonitor


def main() -> None:
    """Executa o fluxo principal da aplicacao."""
    config = build_config_from_args()
    monitor = DrowsinessMonitor(config=config)
    monitor.run()


if __name__ == "__main__":
    main()
