"""Ponto de entrada do monitor de sonolencia no notebook.

A captura usa a webcam integrada pelo indice do sistema.
Rode nesta pasta: python main.py
"""

from config import build_config_from_args
from monitor import DrowsinessMonitor


def main() -> None:
    """Executa o fluxo principal da aplicacao."""
    config = build_config_from_args()
    monitor = DrowsinessMonitor(config=config)
    monitor.run()


if __name__ == "__main__":
    main()
