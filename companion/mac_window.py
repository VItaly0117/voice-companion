"""Нативная часть окна macOS: системный тулбар, полупрозрачный фон, акцентный цвет.

Liquid Glass система включает только программам, собранным под SDK 26 и новее, поэтому полный
вид даёт .app из scripts/build_app.py. При запуске через `uv run` тулбар будет обычным.
"""

import AppKit
import objc
from PyObjCTools import AppHelper

HISTORY, BACK, FORWARD, PIN, SETTINGS = "history", "back", "forward", "pin", "settings"
BACKDROP = "backdrop"
ITEMS = {
    HISTORY: ("sidebar.leading", "Історія питань", "toggleHistory:"),
    BACK: ("chevron.backward", "Попередня відповідь", "goBack:"),
    FORWARD: ("chevron.forward", "Наступна відповідь", "goForward:"),
    PIN: ("pin.fill", "Поверх інших вікон", "togglePin:"),
    SETTINGS: ("gearshape", "Налаштування", "openSettings:"),
}


def _symbol(name: str, label: str):
    return AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, label)


class ToolbarDelegate(AppKit.NSObject):
    @objc.python_method
    def configure(self, window):
        self.window = window
        self.items = {}
        self.pinned = True
        return self

    def toolbarDefaultItemIdentifiers_(self, _toolbar):
        flexible = AppKit.NSToolbarFlexibleSpaceItemIdentifier
        return [
            HISTORY,
            AppKit.NSToolbarSpaceItemIdentifier,
            BACK,
            FORWARD,
            flexible,
            PIN,
            SETTINGS,
        ]

    def toolbarAllowedItemIdentifiers_(self, toolbar):
        return self.toolbarDefaultItemIdentifiers_(toolbar)

    def toolbar_itemForItemIdentifier_willBeInsertedIntoToolbar_(self, _toolbar, name, _inserted):
        symbol, label, action = ITEMS[name]
        item = AppKit.NSToolbarItem.alloc().initWithItemIdentifier_(name)
        item.setImage_(_symbol(symbol, label))
        item.setLabel_(label)
        item.setToolTip_(label)
        item.setTarget_(self)
        item.setAction_(action)
        item.setBordered_(True)
        item.setNavigational_(name in (HISTORY, BACK, FORWARD))
        if name in (BACK, FORWARD):
            # Иначе AppKit сам включит кнопку, раз у неё есть действие
            item.setAutovalidates_(False)
            item.setEnabled_(False)
        self.items[name] = item
        return item

    @objc.python_method
    def call(self, script: str):
        # Не window.evaluate_js: он ждёт результат и на главном потоке повис бы навсегда
        view = self.window.contentView()
        if view.respondsToSelector_("evaluateJavaScript:completionHandler:"):
            view.evaluateJavaScript_completionHandler_(f"window.companion?.{script}; null", None)

    def goBack_(self, _sender):
        self.call("step(1)")

    def goForward_(self, _sender):
        self.call("step(-1)")

    def toggleHistory_(self, _sender):
        self.call("toggleHistory()")

    def openSettings_(self, _sender):
        self.call("openSettings()")

    def togglePin_(self, _sender):
        self.set_pinned(not self.pinned)

    @objc.python_method
    def set_pinned(self, on: bool):
        self.pinned = on
        level = AppKit.NSFloatingWindowLevel if on else AppKit.NSNormalWindowLevel
        self.window.setLevel_(level)
        # Закреплённое окно остаётся и на других рабочих столах, и над полноэкранными программами
        behavior = AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        if on:
            behavior |= AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        self.window.setCollectionBehavior_(behavior)
        if PIN in self.items:
            self.items[PIN].setImage_(_symbol("pin.fill" if on else "pin", ITEMS[PIN][1]))


def _accept_first_click() -> None:
    """Окно висит поверх чужих программ и обычно неактивно. Без этого первый клик по нему
    лишь активирует его, и перетащить окно или нажать кнопку удаётся со второго раза."""
    from webview.platforms.cocoa import BrowserView

    def acceptsFirstMouse_(_self, _event):
        return True

    method = objc.selector(acceptsFirstMouse_, selector=b"acceptsFirstMouse:", signature=b"Z@:@")
    objc.classAddMethods(BrowserView.WebKitHost, [method])


class NativeWindow:
    """Методы без подчёркивания доступны странице как window.pywebview.api."""

    def __init__(self):
        self._delegate = None

    def _attach(self, window) -> None:
        native = window.native
        delegate = ToolbarDelegate.alloc().init().configure(native)
        self._delegate = delegate  # NSToolbar держит делегата слабой ссылкой
        toolbar = AppKit.NSToolbar.alloc().initWithIdentifier_("companion")
        toolbar.setDelegate_(delegate)
        toolbar.setDisplayMode_(AppKit.NSToolbarDisplayModeIconOnly)
        toolbar.setAllowsUserCustomization_(False)

        native.setStyleMask_(native.styleMask() | AppKit.NSWindowStyleMaskFullSizeContentView)
        native.setTitlebarAppearsTransparent_(True)
        native.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        native.setTitlebarSeparatorStyle_(AppKit.NSTitlebarSeparatorStyleNone)
        native.setToolbar_(toolbar)
        native.setToolbarStyle_(AppKit.NSWindowToolbarStyleUnified)
        native.setHasShadow_(True)
        # Исключаем окно из захвата экрана / демонстрации экрана (Zoom, Discord, Meet, QuickTime)
        # native.setSharingType_(AppKit.NSWindowSharingNone)
        # pywebview красит полосу заголовка сплошным цветом, под прозрачным окном это заплатка
        for view in native.contentView().superview().subviews():
            if view.className() == "NSTitlebarContainerView":
                view.setBackgroundColor_(AppKit.NSColor.clearColor())
        delegate.set_pinned(True)

    def _add_glass(self, window) -> None:
        """Подложка под прозрачной страницей: сквозь неё виден размытый рабочий стол."""

        def apply():
            # window.native.setSharingType_(AppKit.NSWindowSharingNone)
            page = window.native.contentView()
            if any(view.identifier() == BACKDROP for view in page.subviews()):
                return
            if hasattr(AppKit, "NSGlassEffectView"):
                backdrop = AppKit.NSGlassEffectView.alloc().initWithFrame_(page.bounds())
                backdrop.setStyle_(AppKit.NSGlassEffectViewStyleRegular)
                backdrop.setCornerRadius_(26)  # радиус окон с тулбаром начиная с macOS 26
            else:
                backdrop = AppKit.NSVisualEffectView.alloc().initWithFrame_(page.bounds())
                backdrop.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
                backdrop.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
                backdrop.setState_(AppKit.NSVisualEffectStateActive)
            backdrop.setIdentifier_(BACKDROP)
            backdrop.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
            page.addSubview_positioned_relativeTo_(backdrop, AppKit.NSWindowBelow, None)

        AppHelper.callAfter(apply)

    def accent(self) -> str:
        color = AppKit.NSColor.controlAccentColor().colorUsingColorSpace_(
            AppKit.NSColorSpace.sRGBColorSpace()
        )
        parts = (color.redComponent(), color.greenComponent(), color.blueComponent())
        return "#" + "".join(f"{round(part * 255):02x}" for part in parts)

    def drag(self, x: float, y: float) -> None:
        """Страница зовёт это, когда мышь потянула за пустое место: дальше окно ведёт система.

        x, y — точка нажатия на странице: от неё, а не от уже уехавшего курсора, система
        считает сдвиг, иначе при резком движении окно отстаёт.
        """

        def apply():
            # Вызов идёт через фоновый поток: кнопку за это время могли уже отпустить
            if not AppKit.NSEvent.pressedMouseButtons() & 1:
                return
            window = self._delegate.window
            make = AppKit.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_  # noqa: E501
            event = make(
                AppKit.NSEventTypeLeftMouseDown,
                AppKit.NSMakePoint(x, window.contentView().frame().size.height - y),
                0,
                AppKit.NSProcessInfo.processInfo().systemUptime(),
                window.windowNumber(),
                None,
                0,
                1,
                1.0,
            )
            window.performWindowDragWithEvent_(event)

        AppHelper.callAfter(apply)

    def set_navigation(self, older: bool, newer: bool) -> None:
        def apply():
            for name, enabled in ((BACK, older), (FORWARD, newer)):
                if name in self._delegate.items:
                    self._delegate.items[name].setEnabled_(bool(enabled))

        AppHelper.callAfter(apply)


def open_window(url: str) -> None:
    import webview

    _accept_first_click()
    api = NativeWindow()
    window = webview.create_window(
        "Voice Companion",
        f"{url}/?native=1",
        js_api=api,
        width=480,
        height=780,
        min_size=(400, 520),
        transparent=True,
        text_select=True,
    )
    window.events.before_show += lambda: api._attach(window)
    window.events.loaded += lambda: api._add_glass(window)
    webview.start()
