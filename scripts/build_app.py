"""Собирает «Voice Companion.app» — маленький запускатель этого проекта.

    uv run python scripts/build_app.py

Зачем он нужен: стеклянный тулбар Liquid Glass система включает только программам, собранным
под SDK 26 и новее, а Python из uv собран под более старый. Ещё у .app своё имя, иконка и
собственное разрешение на микрофон. Код и настройки программа берёт из папки проекта, поэтому
после её переноса .app надо собрать заново.
"""

import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import AppKit

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "Voice Companion.app"

LAUNCHER = """
#include <Python.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (chdir(PROJECT) != 0) return 1;
    /* Из Finder ошибки иначе уходят в никуда */
    if (!isatty(STDERR_FILENO)) {
        mkdir(PROJECT "/.local", 0755);
        freopen(PROJECT "/.local/app.log", "w", stderr);
        dup2(STDERR_FILENO, STDOUT_FILENO);
    }
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    /* По этому пути Python находит pyvenv.cfg, а с ним и библиотеки проекта */
    PyConfig_SetBytesString(&config, &config.program_name, PROJECT "/.venv/bin/python");
    PyConfig_SetBytesString(&config, &config.run_module, "companion");
    config.parse_argv = 0;
    PyStatus status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
    return Py_RunMain();
}
"""


def draw_icon(size: int) -> bytes:
    bitmap = AppKit.NSBitmapImageRep.alloc()
    bitmap = bitmap.initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
        None, size, size, 8, 4, True, False, AppKit.NSCalibratedRGBColorSpace, 0, 0
    )
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(
        AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(bitmap)
    )
    unit = size / 1024
    color = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_
    plate = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        AppKit.NSMakeRect(100 * unit, 100 * unit, 824 * unit, 824 * unit), 185 * unit, 185 * unit
    )
    AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(
        color(0.0, 0.36, 0.93, 1), color(0.25, 0.68, 1.0, 1)
    ).drawInBezierPath_angle_(plate, 90)
    AppKit.NSColor.whiteColor().setFill()
    # Волна, затухающая влево: та же, что в нижней панели окна
    for index, height in enumerate((60, 130, 90, 250, 170, 420, 300)):
        rect = AppKit.NSMakeRect(
            (227 + index * 87) * unit, (512 - height / 2) * unit, 48 * unit, height * unit
        )
        AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            rect, 24 * unit, 24 * unit
        ).fill()
    AppKit.NSGraphicsContext.restoreGraphicsState()
    return bytes(bitmap.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, None))


def build_icon(target: Path) -> None:
    with tempfile.TemporaryDirectory() as folder:
        iconset = Path(folder) / "icon.iconset"
        iconset.mkdir()
        for points in (16, 32, 128, 256, 512):
            (iconset / f"icon_{points}x{points}.png").write_bytes(draw_icon(points))
            (iconset / f"icon_{points}x{points}@2x.png").write_bytes(draw_icon(points * 2))
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", target], check=True)


def build_launcher(target: Path) -> None:
    prefix = Path(sys.base_prefix)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "launcher.c"
        source.write_text("#include <sys/stat.h>\n" + LAUNCHER)
        subprocess.run(
            [
                "xcrun", "clang", "-O2", source, "-o", target,
                f'-DPROJECT="{ROOT}"',
                f"-I{sysconfig.get_path('include')}",
                f"-L{prefix / 'lib'}", f"-lpython{version}",
                f"-Wl,-rpath,{prefix / 'lib'}",
                "-mmacosx-version-min=14.0",
            ],
            check=True,
        )  # fmt: skip


def main() -> None:
    if sys.platform != "darwin":
        sys.exit("Приложение .app собирается только на macOS")
    if subprocess.run(["xcrun", "--find", "clang"], capture_output=True).returncode:
        sys.exit("Нужны инструменты Apple: выполни xcode-select --install")
    if APP.exists():
        shutil.rmtree(APP)
    contents = APP / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    build_launcher(contents / "MacOS" / "companion")
    build_icon(contents / "Resources" / "icon.icns")
    (contents / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleName": "Voice Companion",
                "CFBundleDisplayName": "Voice Companion",
                "CFBundleIdentifier": "local.voice-companion",
                "CFBundleExecutable": "companion",
                "CFBundleIconFile": "icon",
                "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": "1.0",
                "CFBundleVersion": "1",
                "LSMinimumSystemVersion": "14.0",
                "NSHighResolutionCapable": True,
                "NSMicrophoneUsageDescription": "Щоб чути питання й знаходити на них відповіді.",
                # Интерфейс отдаёт сервер на 127.0.0.1 по http
                "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
            }
        )
    )
    subprocess.run(["codesign", "--force", "--sign", "-", APP], check=True)
    print(f"Готово: {APP}")


if __name__ == "__main__":
    main()
