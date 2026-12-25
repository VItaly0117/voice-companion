# PyInstaller: собирает папку dist/Voice Companion. Запускает её scripts/build_win.py

from pathlib import Path

import ctranslate2
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).parents[1]
SITE = Path(ctranslate2.__file__).parent.parent

datas = [
    (str(ROOT / "ui"), "ui"),
    (str(ROOT / "data"), "data"),
    (str(ROOT / ".env.example"), "."),
    *collect_data_files("faster_whisper", includes=["assets/*.onnx"]),
    *collect_data_files("onnx_asr"),  # расчёт спектрограммы лежит в .onnx
    # Эти библиотеки узнают свою версию из метаданных
    *copy_metadata("fastembed"),
    *copy_metadata("onnx-asr"),
]
binaries = [
    *collect_dynamic_libs("ctranslate2"),
    # Есть только после uv sync --extra cuda; в сборке лежат по тому же пути, что и в .venv
    *((str(dll), str(dll.parent.relative_to(SITE))) for dll in SITE.glob("nvidia/*/bin/*.dll")),
]

analysis = Analysis(
    [str(ROOT / "companion" / "__main__.py")],
    pathex=[str(ROOT)],
    datas=datas,
    binaries=binaries,
    excludes=["torch", "tkinter"],
)
exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="VoiceCompanion",
    icon=str(ROOT / "build" / "icon.ico"),
    console=False,
    upx=False,
)
COLLECT(exe, analysis.binaries, analysis.datas, name="Voice Companion", upx=False)
