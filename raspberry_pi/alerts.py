"""Gerenciamento de alertas sonoros de forma assincrona.

O objetivo aqui e nao travar o processamento de video ao tocar alertas.
"""

import os
import shutil
import subprocess
import threading


class AlertManager:
    """Dispara alertas sem travar o loop principal de video."""

    def __init__(self) -> None:
        # Lock para garantir que um alerta por vez seja reproduzido.
        self._lock = threading.Lock()
        self._speaking = False

    def _speak(self, message: str) -> None:
        # Evita sobreposicao de alertas em execucao concorrente.
        with self._lock:
            if self._speaking:
                return
            self._speaking = True

        try:
            print(f"[ALERTA] {message}")
            if os.name == "nt":
                # No Windows, prefere beep nativo (mais simples de portar).
                self._beep_windows()
            else:
                self._speak_linux(message)
        finally:
            with self._lock:
                self._speaking = False

    @staticmethod
    def _beep_windows() -> None:
        """Emite dois bipes curtos para chamar atencao."""
        try:
            import winsound

            winsound.Beep(1200, 350)
            winsound.Beep(950, 350)
        except Exception:
            # Em alguns ambientes o winsound pode nao estar disponivel.
            pass

    @staticmethod
    def _speak_linux(message: str) -> None:
        """Tenta espeak; fallback para beep do terminal se ausente."""
        espeak_path = shutil.which("espeak")
        if espeak_path:
            subprocess.run(
                [espeak_path, message],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        print("\a", end="", flush=True)

    def trigger_async(self, message: str) -> None:
        """Dispara o alerta em uma thread daemon."""
        # Thread daemon permite que o programa finalize sem ficar preso aqui.
        thread = threading.Thread(target=self._speak, args=(message,), daemon=True)
        thread.start()
