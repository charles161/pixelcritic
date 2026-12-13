# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Multi-worker persistent Chromium pool with strict offline isolation."""

from __future__ import annotations

import atexit
import io
import queue
import threading
import time
import weakref
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

from PIL import Image
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Page,
    Playwright,
    Route,
    sync_playwright,
)

T = TypeVar("T")

VIEWPORT_SPECS: dict[str, dict[str, Any]] = {
    "desktop": {
        "width": 1440,
        "height": 900,
        "model_width": 896,
        "model_height": 560,
        "is_mobile": False,
        "has_touch": False,
    },
    "mobile": {
        "width": 390,
        "height": 844,
        "model_width": 392,
        "model_height": 840,
        "is_mobile": True,
        "has_touch": True,
    },
}

_DEFAULT_LAUNCH_ARGS: tuple[str, ...] = (
    "--disable-dev-shm-usage",
    "--disable-gpu",
    "--no-first-run",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-sync",
    "--metrics-recording-only",
    "--mute-audio",
    "--hide-scrollbars",
)

_BLOCKED_SCHEMES: tuple[str, ...] = ("http://", "https://", "ws://", "wss://", "ftp://")

_SETTLE_JS = r"""
async () => {
  if (!document.querySelector('style[data-pixelcritic-internal="freeze"]')) {
    const s = document.createElement('style');
    s.setAttribute('data-pixelcritic-internal', 'freeze');
    s.textContent =
      '*, *::before, *::after { transition-duration: 0s !important; ' +
      'animation-duration: 0s !important; animation-delay: 0s !important; ' +
      'scroll-behavior: auto !important; }';
    (document.head || document.documentElement).appendChild(s);
  }
  if (document.fonts && document.fonts.ready) {
    await Promise.race([
      document.fonts.ready.catch(() => undefined),
      new Promise(resolve => setTimeout(resolve, 120)),
    ]);
  }
  window.scrollTo(0, 0);
  await new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(resolve))
  );
}
"""

try:
    _LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover - Pillow < 9.1 fallback
    _LANCZOS = Image.LANCZOS  # type: ignore[attr-defined]


@dataclass(frozen=True)
class CaptureResult:
    """Rendered viewport capture containing model-sized JPEG and optional full PNG."""

    viewport: str
    width: int
    height: int
    model_width: int
    model_height: int
    full_png_bytes: bytes | None
    model_jpeg_bytes: bytes
    render_ms: float


def _validate_viewport(viewport: str) -> dict[str, Any]:
    spec = VIEWPORT_SPECS.get(viewport)
    if spec is None:
        valid = ", ".join(sorted(VIEWPORT_SPECS))
        raise ValueError(f"Unknown viewport {viewport!r}; expected one of: {valid}")
    return spec


def resize_for_model(
    image_bytes: bytes,
    viewport: str,
    jpeg_quality: int = 82,
) -> bytes:
    """Deterministically resize a screenshot to the canonical model JPEG resolution."""
    spec = _validate_viewport(viewport)
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        target_size = (int(spec["model_width"]), int(spec["model_height"]))
        if rgb.size != target_size:
            rgb = rgb.resize(target_size, _LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return buf.getvalue()


def load_html(
    page: Page,
    html: str,
    wait_ms: int = 40,
    timeout_ms: int = 5000,
) -> None:
    """Load standalone HTML cleanly onto a warm Playwright page with state isolation."""
    # Reset global JS state, scroll position, and prior style tags on warm pages.
    page.goto("about:blank", wait_until="commit", timeout=timeout_ms)
    page.set_content(html, wait_until="domcontentloaded", timeout=timeout_ms)
    page.evaluate(_SETTLE_JS)
    if wait_ms > 0:
        page.wait_for_timeout(wait_ms)


def capture_viewport(
    page: Page,
    viewport: str = "desktop",
    capture_full_png: bool = False,
    jpeg_quality: int = 82,
) -> CaptureResult:
    """Capture above-the-fold screenshot and resize cleanly for model input."""
    spec = _validate_viewport(viewport)
    t0 = time.perf_counter()
    png_bytes = page.screenshot(type="png", full_page=False)
    model_jpeg = resize_for_model(png_bytes, viewport=viewport, jpeg_quality=jpeg_quality)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CaptureResult(
        viewport=viewport,
        width=int(spec["width"]),
        height=int(spec["height"]),
        model_width=int(spec["model_width"]),
        model_height=int(spec["model_height"]),
        full_png_bytes=png_bytes if capture_full_png else None,
        model_jpeg_bytes=model_jpeg,
        render_ms=elapsed_ms,
    )


def _offline_route_guard(route: Route) -> None:
    """Abort external network requests immediately while allowing inline local schemes."""
    url = route.request.url.lower()
    try:
        if url.startswith(_BLOCKED_SCHEMES):
            route.abort("blockedbyclient")
        else:
            route.continue_()
    except Exception:
        # Context/page may have already closed mid-flight during teardown or respawn.
        pass


@dataclass
class _WorkItem:
    viewport: str
    fn: Callable[[Page], Any]
    future: Future[Any]


class _WorkerRuntime:
    """Owns one Playwright instance, one Chromium browser, and warm viewport pages."""

    def __init__(
        self,
        worker_id: int,
        timeout_ms: int,
        headless: bool,
        launch_args: tuple[str, ...],
    ) -> None:
        self.worker_id = worker_id
        self.timeout_ms = timeout_ms
        self.headless = headless
        self.launch_args = launch_args

        self.pw: Playwright | None = None
        self.browser: Browser | None = None
        self.contexts: dict[str, BrowserContext] = {}
        self.pages: dict[str, Page] = {}

    def start(self) -> None:
        self.pw = sync_playwright().start()
        self._launch_browser()

    def _launch_browser(self) -> None:
        assert self.pw is not None
        self._close_browser_only()
        self.browser = self.pw.chromium.launch(
            headless=self.headless,
            args=list(self.launch_args),
        )
        for vp in VIEWPORT_SPECS:
            self._create_viewport(vp)

    def _create_viewport(self, viewport: str) -> None:
        assert self.browser is not None
        self._close_viewport(viewport)
        spec = VIEWPORT_SPECS[viewport]
        ctx = self.browser.new_context(
            viewport={"width": int(spec["width"]), "height": int(spec["height"])},
            device_scale_factor=1,
            is_mobile=bool(spec["is_mobile"]),
            has_touch=bool(spec["has_touch"]),
            reduced_motion="reduce",
        )
        ctx.route("**/*", _offline_route_guard)
        page = ctx.new_page()
        page.set_default_timeout(self.timeout_ms)
        page.set_default_navigation_timeout(self.timeout_ms)
        self.contexts[viewport] = ctx
        self.pages[viewport] = page

    def _close_viewport(self, viewport: str) -> None:
        page = self.pages.pop(viewport, None)
        if page is not None:
            try:
                if not page.is_closed():
                    page.close()
            except Exception:
                pass
        ctx = self.contexts.pop(viewport, None)
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass

    def _close_browser_only(self) -> None:
        for vp in list(self.pages.keys()):
            self._close_viewport(vp)
        for vp in list(self.contexts.keys()):
            self._close_viewport(vp)
        if self.browser is not None:
            try:
                self.browser.close()
            except Exception:
                pass
            self.browser = None

    def ensure_healthy(self, viewport: str) -> Page:
        if self.browser is None or not self.browser.is_connected():
            self._launch_browser()
        page = self.pages.get(viewport)
        if page is None or page.is_closed():
            try:
                self._create_viewport(viewport)
            except Exception:
                self._launch_browser()
        return self.pages[viewport]

    def recover_after_error(self, viewport: str) -> None:
        """Recycle broken viewport page or full browser after a Playwright error."""
        if self.browser is None or not self.browser.is_connected():
            self._launch_browser()
            return
        try:
            self._create_viewport(viewport)
        except Exception:
            self._launch_browser()

    def close(self) -> None:
        self._close_browser_only()
        if self.pw is not None:
            try:
                self.pw.stop()
            except Exception:
                pass
            self.pw = None


class BrowserPool:
    """Thread-backed pool of persistent, offline-guarded Playwright Chromium workers."""

    def __init__(
        self,
        num_workers: int = 4,
        timeout_ms: int = 5000,
        jpeg_quality: int = 82,
        headless: bool = True,
        launch_args: Sequence[str] | None = None,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be > 0, got {timeout_ms}")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")

        self.num_workers = int(num_workers)
        self.timeout_ms = int(timeout_ms)
        self.jpeg_quality = int(jpeg_quality)
        self.headless = bool(headless)
        self._launch_args = (
            tuple(launch_args) if launch_args is not None else _DEFAULT_LAUNCH_ARGS
        )

        self._queue: queue.Queue[_WorkItem | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._threads: list[threading.Thread] = []

        ready_events: list[threading.Event] = []
        startup_errors: list[BaseException] = []
        err_lock = threading.Lock()

        for worker_id in range(self.num_workers):
            ready = threading.Event()
            ready_events.append(ready)
            thread = threading.Thread(
                target=self._worker_loop,
                args=(worker_id, ready, startup_errors, err_lock),
                name=f"pixelcritic-browser-{worker_id}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()

        for ready in ready_events:
            ready.wait()

        if startup_errors:
            self.close()
            raise RuntimeError(
                f"Failed to start BrowserPool worker: {startup_errors[0]}"
            ) from startup_errors[0]

        pool_ref = weakref.ref(self)

        def _cleanup_at_exit() -> None:
            pool = pool_ref()
            if pool is not None:
                pool.close()

        self._atexit_cb = _cleanup_at_exit
        atexit.register(self._atexit_cb)

    def _worker_loop(
        self,
        worker_id: int,
        ready: threading.Event,
        startup_errors: list[BaseException],
        err_lock: threading.Lock,
    ) -> None:
        runtime = _WorkerRuntime(
            worker_id=worker_id,
            timeout_ms=self.timeout_ms,
            headless=self.headless,
            launch_args=self._launch_args,
        )
        try:
            runtime.start()
        except BaseException as exc:  # pragma: no cover - startup failure guard
            with err_lock:
                startup_errors.append(exc)
            runtime.close()
            ready.set()
            return

        ready.set()

        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break

                if item.future.cancelled():
                    self._queue.task_done()
                    continue

                try:
                    page = runtime.ensure_healthy(item.viewport)
                    result = item.fn(page)
                except PlaywrightError as exc:
                    runtime.recover_after_error(item.viewport)
                    if not item.future.done():
                        item.future.set_exception(exc)
                except BaseException as exc:
                    if not item.future.done():
                        item.future.set_exception(exc)
                    # Still ensure worker pages stay healthy if caller closed a page then raised.
                    try:
                        runtime.ensure_healthy(item.viewport)
                    except Exception:
                        pass
                else:
                    # If the task closed the page/browser without raising, respawn immediately.
                    if (
                        runtime.browser is None
                        or not runtime.browser.is_connected()
                        or runtime.pages.get(item.viewport) is None
                        or runtime.pages[item.viewport].is_closed()
                    ):
                        runtime.recover_after_error(item.viewport)
                    if not item.future.done():
                        item.future.set_result(result)
                finally:
                    self._queue.task_done()
        finally:
            runtime.close()

    def submit(self, fn: Callable[[Page], T], viewport: str = "desktop") -> Future[T]:
        """Queue ``fn(page)`` on a warm worker page for ``viewport``."""
        _validate_viewport(viewport)
        with self._lock:
            if self._closed:
                raise RuntimeError("BrowserPool is closed")
            future: Future[T] = Future()
            self._queue.put(_WorkItem(viewport=viewport, fn=fn, future=future))
            return future

    def run(self, fn: Callable[[Page], T], viewport: str = "desktop") -> T:
        """Synchronously execute ``fn(page)`` on a warm worker page."""
        return self.submit(fn, viewport=viewport).result()

    def map_tasks(self, tasks: Sequence[tuple[str, Callable[[Page], T]]]) -> list[T]:
        """Fan out ``(viewport, fn)`` tasks across all workers and return ordered results."""
        for viewport, _ in tasks:
            _validate_viewport(viewport)
        futures = [self.submit(fn, viewport=viewport) for viewport, fn in tasks]
        return [f.result() for f in futures]

    def load_html(self, page: Page, html: str, wait_ms: int = 40) -> None:
        """Load standalone HTML onto a worker page using the pool timeout."""
        load_html(page, html, wait_ms=wait_ms, timeout_ms=self.timeout_ms)

    def capture_viewport(
        self,
        page: Page,
        viewport: str = "desktop",
        capture_full_png: bool = False,
    ) -> CaptureResult:
        """Capture above-the-fold screenshot using the pool JPEG quality setting."""
        return capture_viewport(
            page,
            viewport=viewport,
            capture_full_png=capture_full_png,
            jpeg_quality=self.jpeg_quality,
        )

    def render_html(
        self,
        html: str,
        viewport: str = "desktop",
        capture_full_png: bool = False,
        wait_ms: int = 40,
    ) -> CaptureResult:
        """Load HTML and capture an above-the-fold model screenshot via the pool."""
        _validate_viewport(viewport)

        def _render(page: Page) -> CaptureResult:
            t0 = time.perf_counter()
            self.load_html(page, html, wait_ms=wait_ms)
            cap = self.capture_viewport(
                page,
                viewport=viewport,
                capture_full_png=capture_full_png,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            return CaptureResult(
                viewport=cap.viewport,
                width=cap.width,
                height=cap.height,
                model_width=cap.model_width,
                model_height=cap.model_height,
                full_png_bytes=cap.full_png_bytes,
                model_jpeg_bytes=cap.model_jpeg_bytes,
                render_ms=total_ms,
            )

        return self.run(_render, viewport=viewport)

    @staticmethod
    def resize_for_model(
        image_bytes: bytes,
        viewport: str,
        jpeg_quality: int = 82,
    ) -> bytes:
        """Standalone deterministic helper to resize a screenshot for model input."""
        return resize_for_model(image_bytes, viewport=viewport, jpeg_quality=jpeg_quality)

    def close(self) -> None:
        """Deterministically shut down all pool workers and their Chromium browsers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        atexit.unregister(self._atexit_cb)

        for _ in self._threads:
            self._queue.put(None)

        for thread in self._threads:
            thread.join(timeout=15.0)
        self._threads.clear()

    def __enter__(self) -> BrowserPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
