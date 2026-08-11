"""Convenience launcher for the Cell Imaging Analysis Tool."""
import sys

# On Windows, initialize PyTorch before Qt. This avoids a known DLL
# initialization conflict in some PyTorch 2.9.x + PyQt environments.
if sys.platform == "win32":
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print("PyTorch could not initialize.")
        print("See docs/WINDOWS_SETUP.md for the repair steps.")
        print(f"Original error: {exc}")
        raise

from PyQt5.QtWidgets import QApplication
from ui_main import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
