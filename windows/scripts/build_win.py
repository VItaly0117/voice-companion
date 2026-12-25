"""Собирает программу для Windows и установщик dist/VoiceCompanionSetup.exe.

    uv sync --group build
    uv run --group build python scripts/build_win.py [--no-installer]

PyInstaller не умеет собирать под чужую систему, поэтому запускать нужно на Windows.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging" / "windows"
BUILD = ROOT / "build"
DIST = ROOT / "dist"


def draw_icon(size: int = 1024) -> Image.Image:
    """Та же волна на синей плитке, что у программы для macOS."""
    top, bottom = (64, 173, 255), (0, 92, 237)
    gradient = Image.new("RGB", (1, size))
    for y in range(size):
        part = y / (size - 1)
        color = tuple(round(a + (b - a) * part) for a, b in zip(top, bottom, strict=True))
        gradient.putpixel((0, y), color)
    unit = size / 1024
    mask = Image.new("L", (size, size))
    ImageDraw.Draw(mask).rounded_rectangle(
        [40 * unit, 40 * unit, 984 * unit, 984 * unit], 200 * unit, fill=255
    )
    icon = Image.new("RGBA", (size, size))
    icon.paste(gradient.resize((size, size)), mask=mask)
    draw = ImageDraw.Draw(icon)
    for index, height in enumerate((60, 130, 90, 250, 170, 420, 300)):
        left, half = 182 + index * 100, height * 0.575
        draw.rounded_rectangle(
            [left * unit, (512 - half) * unit, (left + 60) * unit, (512 + half) * unit],
            30 * unit,
            fill="white",
        )
    return icon


def find_iscc() -> Path | None:
    if found := shutil.which("ISCC"):
        return Path(found)
    folders = [os.environ.get(name) for name in ("ProgramFiles", "ProgramFiles(x86)")]
    if local := os.environ.get("LOCALAPPDATA"):
        folders.append(str(Path(local) / "Programs"))
    found = [
        exe for folder in folders if folder for exe in Path(folder).glob("Inno Setup */ISCC.exe")
    ]
    return max(found, key=lambda exe: exe.parent.name, default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка Voice Companion для Windows")
    parser.add_argument("--no-installer", action="store_true", help="только папка с программой")
    args = parser.parse_args()
    if sys.platform != "win32":
        sys.exit("Сборка .exe работает только на Windows")
    iscc = find_iscc()
    if iscc is None and not args.no_installer:
        sys.exit("Не найден Inno Setup: winget install --id JRSoftware.InnoSetup.7 -e")

    BUILD.mkdir(exist_ok=True)
    sizes = [(size, size) for size in (16, 24, 32, 48, 64, 128, 256)]
    draw_icon().save(BUILD / "icon.ico", sizes=sizes)
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
            "--distpath", DIST, "--workpath", BUILD / "pyinstaller",
            PACKAGING / "companion.spec",
        ],
        check=True,
    )  # fmt: skip
    if args.no_installer:
        print(f"Готово: {DIST / 'Voice Companion' / 'VoiceCompanion.exe'}")
        return
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    subprocess.run(
        [iscc, f"/DAppVersion={version['version']}", PACKAGING / "installer.iss"], check=True
    )
    print(f"Готово: {DIST / 'VoiceCompanionSetup.exe'}")


if __name__ == "__main__":
    main()
