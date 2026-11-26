"""
Lectura de teclas de la consola sin frenar el entrenamiento.

Windows: detecta la tecla al instante (la consola tiene que tener el foco, no la ventana del juego).
Linux: escribir la letra y apretar Enter.
"""
import sys


class Teclado:
    def __init__(self):
        self.activo = sys.stdin is not None and sys.stdin.isatty()
        self._windows = sys.platform.startswith("win")
        if self._windows:
            import msvcrt
            self._msvcrt = msvcrt

    def teclas(self):
        """Devuelve (en minusculas) las teclas apretadas desde la ultima llamada."""
        if not self.activo:
            return ""
        out = ""
        try:
            if self._windows:
                while self._msvcrt.kbhit():
                    out += self._msvcrt.getwch().lower()
            else:
                import select
                while select.select([sys.stdin], [], [], 0)[0]:
                    linea = sys.stdin.readline()
                    if not linea:
                        break
                    out += linea.strip().lower()
        except Exception:
            self.activo = False   # consola sin soporte: dejamos de leer
        return out
