# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic, stack-agnostic autonomous UI fuzzing & bug-exploit orchestrator."""

from __future__ import annotations

import dataclasses
import time
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from pixelcritic.fuzzer.adversary import (
    DIRTY_DATA_MODES,
    apply_dirty_data_stress,
    clear_network_chaos,
    generate_input_steps,
    install_network_chaos,
    revert_dirty_data_stress,
    run_keyboard_a11y_probe,
)
from pixelcritic.fuzzer.explorer import (
    compute_state_hash,
    discover_entry_points,
    execute_action_step,
)
from pixelcritic.fuzzer.oracle import (
    ExploitRegistry,
    PageTelemetryRecorder,
    capture_click_probe_state,
    capture_exploit_screenshot,
    capture_visual_baseline,
    detect_differential_visual_exploits,
    evaluate_action_exploits,
    evaluate_click_effect,
    evaluate_keyboard_a11y_probe,
    read_click_probe_state,
)
from pixelcritic.fuzzer.repro import minimize_exploit_steps, write_fuzz_artifacts
from pixelcritic.fuzzer.types import (
    ALL_VECTORS,
    VIEWPORT_PRESETS,
    ActionStep,
    EntryPoint,
    ExploitFinding,
    FuzzConfig,
    FuzzSummary,
    NetworkChaosProfile,
)
from pixelcritic.oracle.browser_pool import _SETTLE_JS
from pixelcritic.runtime.baseline import BaselineSnapshot
from pixelcritic.runtime.grounding import map_selectors_to_source

_CLICKABLE_ROLES = frozenset({"button", "tab", "switch", "menuitem", "link"})
_CLICKABLE_TAGS = frozenset({"button", "summary", "a"})
_FORM_INPUT_TAGS = frozenset({"input", "textarea", "select"})


def _resolve_fuzz_target(target: str | Path) -> tuple[str, bool, str | None]:
    """Return ``(goto_url, is_http, origin_or_none)`` for any URL or local HTML path."""
    raw = str(target).strip()
    lower = raw.lower()
    if lower.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        return raw, True, origin
    if lower.startswith("file://"):
        return raw, False, None
    path = Path(raw).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Fuzz target not found: {target}")
    return path.as_uri(), False, None


def _normalize_fuzz_viewports(viewports: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in viewports:
        key = raw.strip().lower()
        if key == "all":
            for k in ("desktop", "tablet", "mobile", "se"):
                if k not in out:
                    out.append(k)
        elif key == "both":
            for k in ("desktop", "mobile"):
                if k not in out:
                    out.append(k)
        elif key in VIEWPORT_PRESETS:
            if key not in out:
                out.append(key)
        else:
            raise ValueError(
                f"Unsupported viewport {raw!r}; expected desktop, mobile, tablet, se, both, or all"
            )
    return tuple(out or ("desktop", "mobile"))


def _normalize_fuzz_vectors(vectors: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in vectors:
        key = raw.strip().lower().replace("-", "_")
        if key == "all":
            return ALL_VECTORS
        if key in ALL_VECTORS:
            if key not in out:
                out.append(key)
        else:
            raise ValueError(
                f"Unsupported vector {raw!r}; expected all or subset of {', '.join(ALL_VECTORS)}"
            )
    return tuple(out or ALL_VECTORS)


def _new_context_and_page(
    browser: Browser,
    *,
    viewport_key: str,
    timeout_ms: int,
    allow_network: bool,
    color_scheme: str = "light",
) -> tuple[BrowserContext, Page]:
    w, h, is_mobile = VIEWPORT_PRESETS.get(viewport_key, (1440, 900, False))
    ctx = browser.new_context(
        viewport={"width": int(w), "height": int(h)},
        device_scale_factor=1,
        is_mobile=bool(is_mobile),
        has_touch=bool(is_mobile),
        color_scheme=color_scheme,  # type: ignore[arg-type]
        reduced_motion="reduce",
    )
    page = ctx.new_page()
    page.set_default_timeout(timeout_ms)
    page.set_default_navigation_timeout(timeout_ms)

    if not allow_network:
        def _offline_guard(route: Any) -> None:
            url = route.request.url
            if url.startswith(("file://", "data:", "blob:", "about:")):
                route.continue_()
            else:
                route.abort()

        page.route("**/*", _offline_guard)

    return ctx, page


def _load_target_clean(
    page: Page,
    goto_url: str,
    *,
    timeout_ms: int,
    wait_ms: int = 80,
) -> None:
    page.goto(goto_url, wait_until="load", timeout=timeout_ms)
    try:
        page.evaluate(_SETTLE_JS)
    except Exception:  # noqa: BLE001
        pass
    if wait_ms > 0:
        page.wait_for_timeout(wait_ms)


def _group_input_batches(steps: Sequence[ActionStep]) -> list[list[ActionStep]]:
    """Split flat generated input steps into clean per-payload ``[fill, optional submit/click]`` batches."""
    batches: list[list[ActionStep]] = []
    cur: list[ActionStep] = []
    for step in steps:
        if step.kind in ("fill", "select"):
            if cur:
                batches.append(cur)
            cur = [step]
        elif step.kind in ("submit", "press", "click", "double_click"):
            if cur:
                cur.append(step)
                # Keep at most fill + submit (+ optional double_click) cleanly grouped
                if step.kind in ("submit", "double_click"):
                    batches.append(cur)
                    cur = []
            else:
                batches.append([step])
        else:
            if cur:
                batches.append(cur)
                cur = []
            batches.append([step])
    if cur:
        batches.append(cur)
    return batches


def _find_open_modal_count(page: Page) -> int:
    try:
        return int(
            page.evaluate(
                """() => {
                    let count = 0;
                    const visit = (root) => {
                        const nodes = root.querySelectorAll('dialog[open], [role="dialog"], [aria-modal="true"]');
                        for (const el of nodes) {
                            const st = window.getComputedStyle(el);
                            const r = el.getBoundingClientRect();
                            if (st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity || '1') > 0.05 && r.width > 10 && r.height > 10) {
                                count += 1;
                            }
                        }
                        for (const el of root.querySelectorAll('*')) {
                            if (el.shadowRoot) visit(el.shadowRoot);
                        }
                    };
                    visit(document);
                    return count;
                }"""
            )
            or 0
        )
    except Exception:  # noqa: BLE001
        return 0


def _is_in_sticky_header(page: Page, selector: str) -> bool:
    if ">>" in selector:
        return False
    try:
        return bool(
            page.evaluate(
                """(sel) => {
                    const el = document.querySelector(sel);
                    if (!el) return false;
                    let cur = el;
                    while (cur && cur.nodeType === 1) {
                        const st = window.getComputedStyle(cur);
                        if (st.position === 'sticky' || st.position === 'fixed' || cur.tagName === 'HEADER' || cur.tagName === 'NAV') {
                            return true;
                        }
                        cur = cur.parentElement;
                    }
                    return false;
                }""",
                selector,
            )
        )
    except Exception:  # noqa: BLE001
        return False


def _replay_trace_checks_bug(
    browser: Browser,
    *,
    goto_url: str,
    viewport_key: str,
    steps: Sequence[ActionStep],
    target_finding: ExploitFinding,
    timeout_ms: int,
    allow_network: bool,
    target_origin: str | None,
    baseline_snapshot: BaselineSnapshot | None,
    include_taste: bool,
) -> bool:
    """Replay a candidate step sequence in a clean context and check if ``target_finding`` reproduces."""
    ctx, page = _new_context_and_page(
        browser,
        viewport_key=viewport_key,
        timeout_ms=timeout_ms,
        allow_network=allow_network,
        color_scheme="light",
    )
    recorder = PageTelemetryRecorder(page).start()
    active_chaos = NetworkChaosProfile()
    try:
        loaded = False
        click_probe: dict[str, Any] | None = None
        a11y_probe: dict[str, Any] | None = None
        last_selector = target_finding.selector
        for step in steps:
            if step.kind == "goto":
                _load_target_clean(page, step.value or goto_url, timeout_ms=timeout_ms)
                loaded = True
                continue
            if not loaded:
                _load_target_clean(page, goto_url, timeout_ms=timeout_ms)
                loaded = True
            if step.kind == "network_chaos":
                chaos_kind = str(step.value or "none")
                active_chaos = NetworkChaosProfile(
                    kind=chaos_kind,  # type: ignore[arg-type]
                    url_pattern=str(step.meta.get("url_pattern", "**/*")),
                    label=chaos_kind,
                )
                install_network_chaos(
                    page, active_chaos, target_origin=target_origin or ""
                )
                _load_target_clean(page, goto_url, timeout_ms=timeout_ms)
                continue
            if step.kind == "click" and target_finding.category == "dead_click_no_effect":
                before_p = capture_click_probe_state(page, step.selector)
                recorder.drain()
                execute_action_step(page, step, timeout_ms=min(timeout_ms, 4000))
                page.wait_for_timeout(80)
                after_p = read_click_probe_state(page, step.selector)
                tel_c = recorder.peek()
                click_probe = evaluate_click_effect(
                    before_p,
                    after_p,
                    selector=step.selector,
                    requests_started=tel_c.requests_started,
                    dialogs_seen=tel_c.dialogs_seen,
                    popups_seen=tel_c.popups_seen,
                    page_errors=len(tel_c.page_errors),
                )
                last_selector = step.selector
                continue
            if step.kind == "keyboard_tab_probe":
                a11y_probe = run_keyboard_a11y_probe(page, max_tabs=18)
                continue
            if step.kind == "inject_dirty_data":
                apply_dirty_data_stress(page, step.value or "long_copy")
                continue
            execute_action_step(page, step, timeout_ms=min(timeout_ms, 4000))
            if step.selector:
                last_selector = step.selector

        if not loaded:
            _load_target_clean(page, goto_url, timeout_ms=timeout_ms)

        if target_finding.category in ("keyboard_focus_trap", "modal_unclosable") and a11y_probe is None:
            a11y_probe = run_keyboard_a11y_probe(page, max_tabs=18)

        page.wait_for_timeout(80)
        tel = recorder.drain()
        findings = evaluate_action_exploits(
            page=page,
            telemetry=tel,
            viewport=viewport_key,
            url=page.url or goto_url,
            vector=target_finding.vector,
            selector=last_selector,
            steps=steps,
            chaos_profile=active_chaos,
            check_xss_canary=(target_finding.category == "xss_raw_html_reflection"),
            check_broken_assets=(target_finding.category == "broken_asset_404"),
            check_visual_regression=(target_finding.category == "visual_regression"),
            baseline_snapshot=baseline_snapshot,
            include_taste=include_taste,
            click_probe=click_probe,
            a11y_probe=a11y_probe,
        )
        for cand in findings:
            if cand.fingerprint == target_finding.fingerprint:
                return True
            if (
                cand.category == target_finding.category
                and cand.visual_category == target_finding.visual_category
                and (not target_finding.selector or cand.selector == target_finding.selector)
            ):
                return True
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        recorder.stop()
        clear_network_chaos(page)
        try:
            ctx.close()
        except Exception:  # noqa: BLE001
            pass


def fuzz_target(
    target_or_config: str | Path | FuzzConfig,
    *,
    seed: int = 42,
    viewports: Sequence[str] = ("desktop", "mobile"),
    vectors: Sequence[str] = ALL_VECTORS,
    max_states: int = 16,
    max_actions: int = 60,
    max_inputs_per_field: int = 4,
    time_budget_s: float = 45.0,
    timeout_ms: int = 12000,
    safe_mode: bool = True,
    allow_mutations: bool = False,
    allow_network: bool = False,
    minimize_repros: bool = True,
    out_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    include_taste: bool = False,
) -> FuzzSummary:
    """Autonomously explore, fuzz, and exploit visual + runtime bugs on any web app deterministically."""
    if isinstance(target_or_config, FuzzConfig):
        cfg = target_or_config
    else:
        cfg = FuzzConfig(
            target=str(target_or_config),
            seed=int(seed),
            viewports=_normalize_fuzz_viewports(viewports),
            vectors=_normalize_fuzz_vectors(vectors),
            max_states=int(max_states),
            max_actions=int(max_actions),
            max_inputs_per_field=int(max_inputs_per_field),
            time_budget_s=float(time_budget_s),
            timeout_ms=int(timeout_ms),
            safe_mode=bool(safe_mode),
            allow_mutations=bool(allow_mutations),
            allow_network=bool(allow_network),
            minimize_repros=bool(minimize_repros),
            out_dir=str(out_dir) if out_dir is not None else None,
            repo_root=str(repo_root) if repo_root is not None else None,
            include_taste=bool(include_taste),
        )

    resolved_viewports = _normalize_fuzz_viewports(cfg.viewports)
    resolved_vectors = _normalize_fuzz_vectors(cfg.vectors)
    goto_url, is_http, target_origin = _resolve_fuzz_target(cfg.target)
    effective_allow_network = bool(cfg.allow_network or is_http)

    out_path: Path | None = Path(cfg.out_dir) if cfg.out_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    def _budget_remaining() -> bool:
        return (time.perf_counter() - t_start) < cfg.time_budget_s

    registry = ExploitRegistry()
    visited_states: set[str] = set()
    discovered_keys: set[tuple[str, str]] = set()
    actions_executed = 0
    baselines_by_vp: dict[str, BaselineSnapshot] = {}
    primary_desktop_defect_keys: set[tuple[str, str]] = set()
    screenshot_by_fp: dict[str, str] = {}

    def _record_findings(
        page: Page,
        candidates: Sequence[ExploitFinding],
    ) -> list[ExploitFinding]:
        added_new: list[ExploitFinding] = []
        for cand in candidates:
            existing_before = cand.fingerprint in registry._by_fingerprint  # noqa: SLF001
            stored = registry.add(cand)
            if not existing_before:
                if out_path is not None and stored.fingerprint not in screenshot_by_fp:
                    shot = capture_exploit_screenshot(page, stored, out_path)
                    if shot is not None:
                        screenshot_by_fp[stored.fingerprint] = shot
                        updated = registry.update_artifacts(
                            stored.fingerprint, screenshot_path=shot
                        )
                        if updated is not None:
                            stored = updated
                added_new.append(stored)
        return added_new

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"],
        )
        try:
            for vp_idx, vp_key in enumerate(resolved_viewports):
                if not _budget_remaining():
                    break

                ctx, page = _new_context_and_page(
                    browser,
                    viewport_key=vp_key,
                    timeout_ms=cfg.timeout_ms,
                    allow_network=effective_allow_network,
                    color_scheme="light",
                )
                recorder = PageTelemetryRecorder(page).start()
                try:
                    # 0. Clean initial load & baseline capture
                    init_step = ActionStep(kind="goto", value=goto_url, vector="states")
                    _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms)
                    init_tel = recorder.drain()
                    _record_findings(
                        page,
                        evaluate_action_exploits(
                            page=page,
                            telemetry=init_tel,
                            viewport=vp_key,
                            url=page.url or goto_url,
                            vector="states",
                            steps=(init_step,),
                            check_broken_assets=True,
                        ),
                    )

                    vp_baseline = capture_visual_baseline(
                        page, viewport=vp_key, url=page.url or goto_url
                    )
                    baselines_by_vp[vp_key] = vp_baseline

                    if vp_idx == 0 and vp_key == "desktop":
                        primary_desktop_defect_keys = {
                            (e.category, e.selector) for e in vp_baseline.entries
                        }
                    elif vp_key in ("mobile", "se", "tablet") and "viewports" in resolved_vectors:
                        # Catch responsive-breakpoint regressions (e.g. mobile horizontal overflow
                        # or occlusion that was NOT present on desktop!).
                        resp_findings = detect_differential_visual_exploits(
                            page,
                            viewport=vp_key,
                            baseline_snapshot=BaselineSnapshot(
                                schema_version="1.0",
                                created_at="",
                                url=page.url or goto_url,
                                viewport=vp_key,
                                entries=tuple(
                                    dataclasses.replace(e, viewport=vp_key)
                                    for e in (
                                        baselines_by_vp["desktop"].entries
                                        if "desktop" in baselines_by_vp
                                        else ()
                                    )
                                ),
                            ),
                            include_taste=cfg.include_taste,
                            vector="viewports",
                            url=page.url or goto_url,
                            steps=(
                                ActionStep(kind="set_viewport", value=vp_key, vector="viewports"),
                                init_step,
                            ),
                        )
                        # Only keep hard responsive layout breaks not already on desktop
                        filtered_resp = [
                            rf
                            for rf in resp_findings
                            if rf.visual_category in (
                                "horizontal_overflow",
                                "z_index_occlusion",
                                "element_overlap_collision",
                                "text_clipping_truncation",
                            )
                            and (rf.visual_category, rf.selector) not in primary_desktop_defect_keys
                        ]
                        _record_findings(page, filtered_resp)

                    init_hash = compute_state_hash(page)
                    visited_states.add(f"{vp_key}:{init_hash}")

                    entries = discover_entry_points(
                        page,
                        safe_mode=cfg.safe_mode,
                        allow_mutations=cfg.allow_mutations,
                        same_origin=target_origin,
                    )
                    for ep in entries:
                        discovered_keys.add((ep.role, ep.selector))

                    safe_entries = [
                        ep for ep in entries if not (cfg.safe_mode and ep.is_destructive)
                    ]

                    # ---------------------------------------------------------------
                    # Vector 1: Coverage-Guided Entry-Point Exploration (states + a11y)
                    # ---------------------------------------------------------------
                    if "states" in resolved_vectors and _budget_remaining():
                        click_candidates = [
                            ep
                            for ep in safe_entries
                            if (
                                ep.tag in _CLICKABLE_TAGS
                                or ep.role in _CLICKABLE_ROLES
                            )
                            and ep.tag not in _FORM_INPUT_TAGS
                        ]
                        per_vp_action_limit = max(8, cfg.max_actions // max(1, len(resolved_viewports)))
                        vp_actions = 0

                        for ep in click_candidates:
                            if not _budget_remaining():
                                break
                            if vp_actions >= per_vp_action_limit or len(visited_states) >= cfg.max_states * 2:
                                break
                            # Restore clean baseline state before each top-level entry point
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=40)
                            recorder.drain()

                            step = ActionStep(
                                kind="click",
                                selector=ep.selector,
                                value=ep.label[:40],
                                vector="states",
                            )
                            trace = (init_step, step)

                            before_probe = capture_click_probe_state(page, ep.selector)
                            exec_res = execute_action_step(
                                page, step, timeout_ms=min(cfg.timeout_ms, 4000)
                            )
                            actions_executed += 1
                            vp_actions += 1
                            page.wait_for_timeout(90)
                            after_probe = read_click_probe_state(page, ep.selector)
                            tel = recorder.drain()

                            click_eval: dict[str, Any] | None = None
                            if exec_res.get("ok"):
                                click_eval = evaluate_click_effect(
                                    before_probe,
                                    after_probe,
                                    selector=ep.selector,
                                    requests_started=tel.requests_started,
                                    dialogs_seen=tel.dialogs_seen,
                                    popups_seen=tel.popups_seen,
                                    page_errors=len(tel.page_errors),
                                )
                                # Verify once more if flagged dead so zero false positives occur
                                if click_eval.get("is_dead_click"):
                                    b2 = capture_click_probe_state(page, ep.selector)
                                    execute_action_step(
                                        page, step, timeout_ms=min(cfg.timeout_ms, 4000)
                                    )
                                    page.wait_for_timeout(90)
                                    a2 = read_click_probe_state(page, ep.selector)
                                    tel2 = recorder.drain()
                                    click_eval = evaluate_click_effect(
                                        b2,
                                        a2,
                                        selector=ep.selector,
                                        requests_started=tel2.requests_started,
                                        dialogs_seen=tel2.dialogs_seen,
                                        popups_seen=tel2.popups_seen,
                                        page_errors=len(tel2.page_errors),
                                    )

                            a11y_res: dict[str, Any] | None = None
                            if (
                                "a11y" in resolved_vectors
                                and (exec_res.get("dialog_opened") or _find_open_modal_count(page) > 0)
                            ):
                                a11y_res = run_keyboard_a11y_probe(page, max_tabs=16)

                            state_h = compute_state_hash(page)
                            state_key = f"{vp_key}:{state_h}"
                            is_new_state = state_key not in visited_states
                            if is_new_state:
                                visited_states.add(state_key)
                                for sub_ep in discover_entry_points(
                                    page,
                                    safe_mode=cfg.safe_mode,
                                    allow_mutations=cfg.allow_mutations,
                                    same_origin=target_origin,
                                ):
                                    discovered_keys.add((sub_ep.role, sub_ep.selector))

                            _record_findings(
                                page,
                                evaluate_action_exploits(
                                    page=page,
                                    telemetry=tel,
                                    viewport=vp_key,
                                    url=page.url or goto_url,
                                    vector="states",
                                    selector=ep.selector,
                                    steps=trace,
                                    check_broken_assets=is_new_state,
                                    check_visual_regression=is_new_state,
                                    baseline_snapshot=vp_baseline,
                                    include_taste=cfg.include_taste,
                                    click_probe=click_eval,
                                    a11y_probe=a11y_res,
                                ),
                            )

                    # ---------------------------------------------------------------
                    # Vector 2: Deterministic Typed Adversarial Input Fuzzing
                    # ---------------------------------------------------------------
                    if "inputs" in resolved_vectors and _budget_remaining():
                        input_steps = generate_input_steps(
                            safe_entries,
                            seed=cfg.seed,
                            max_inputs_per_field=cfg.max_inputs_per_field,
                        )
                        batches = _group_input_batches(input_steps)
                        for batch in batches:
                            if not _budget_remaining():
                                break
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=40)
                            recorder.drain()

                            executed_trace: list[ActionStep] = [init_step]
                            last_sel = ""
                            has_xss_payload = False
                            for b_step in batch:
                                execute_action_step(
                                    page, b_step, timeout_ms=min(cfg.timeout_ms, 4000)
                                )
                                actions_executed += 1
                                executed_trace.append(b_step)
                                if b_step.selector:
                                    last_sel = b_step.selector
                                if "xss" in b_step.payload_id.lower() or "data-pc-xss-canary" in b_step.value:
                                    has_xss_payload = True
                            page.wait_for_timeout(90)
                            tel = recorder.drain()

                            _record_findings(
                                page,
                                evaluate_action_exploits(
                                    page=page,
                                    telemetry=tel,
                                    viewport=vp_key,
                                    url=page.url or goto_url,
                                    vector="inputs",
                                    selector=last_sel,
                                    steps=tuple(executed_trace),
                                    check_xss_canary=has_xss_payload,
                                    check_visual_regression=True,
                                    baseline_snapshot=vp_baseline,
                                    include_taste=cfg.include_taste,
                                ),
                            )

                    # ---------------------------------------------------------------
                    # Vector 3: Viewport, Dark Mode, Scrolled Sticky-Header & 200% Zoom
                    # ---------------------------------------------------------------
                    if "viewports" in resolved_vectors and _budget_remaining():
                        # 3a. Dark mode parity check
                        _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=40)
                        recorder.drain()
                        dark_step = ActionStep(
                            kind="emulate_color_scheme", value="dark", vector="viewports"
                        )
                        execute_action_step(page, dark_step, timeout_ms=min(cfg.timeout_ms, 4000))
                        actions_executed += 1
                        page.wait_for_timeout(80)
                        _record_findings(
                            page,
                            evaluate_action_exploits(
                                page=page,
                                telemetry=recorder.drain(),
                                viewport=vp_key,
                                url=page.url or goto_url,
                                vector="viewports",
                                steps=(init_step, dark_step),
                                check_visual_regression=True,
                                baseline_snapshot=vp_baseline,
                                include_taste=cfg.include_taste,
                            ),
                        )
                        page.emulate_media(color_scheme="light")

                        # 3b. Scrolled sticky-header + header button modal occlusion check
                        _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=40)
                        recorder.drain()
                        scroll_step = ActionStep(
                            kind="scroll", value="480", vector="viewports"
                        )
                        execute_action_step(page, scroll_step, timeout_ms=min(cfg.timeout_ms, 4000))
                        actions_executed += 1
                        page.wait_for_timeout(80)
                        _record_findings(
                            page,
                            evaluate_action_exploits(
                                page=page,
                                telemetry=recorder.drain(),
                                viewport=vp_key,
                                url=page.url or goto_url,
                                vector="viewports",
                                steps=(init_step, scroll_step),
                                check_visual_regression=True,
                                baseline_snapshot=vp_baseline,
                                include_taste=cfg.include_taste,
                            ),
                        )

                        # Test clicking sticky/header buttons while scrolled down!
                        sticky_btns = [
                            ep
                            for ep in safe_entries
                            if ep.tag == "button" and _is_in_sticky_header(page, ep.selector)
                        ][:4]
                        for s_ep in sticky_btns:
                            if not _budget_remaining():
                                break
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                            execute_action_step(page, scroll_step, timeout_ms=min(cfg.timeout_ms, 4000))
                            recorder.drain()
                            click_s = ActionStep(
                                kind="click",
                                selector=s_ep.selector,
                                value=s_ep.label[:40],
                                vector="viewports",
                            )
                            execute_action_step(page, click_s, timeout_ms=min(cfg.timeout_ms, 4000))
                            actions_executed += 1
                            page.wait_for_timeout(90)
                            _record_findings(
                                page,
                                evaluate_action_exploits(
                                    page=page,
                                    telemetry=recorder.drain(),
                                    viewport=vp_key,
                                    url=page.url or goto_url,
                                    vector="viewports",
                                    selector=s_ep.selector,
                                    steps=(init_step, scroll_step, click_s),
                                    check_visual_regression=True,
                                    baseline_snapshot=vp_baseline,
                                    include_taste=cfg.include_taste,
                                ),
                            )

                    # ---------------------------------------------------------------
                    # Vector 4: Reversible Dirty-Data & RTL Stress
                    # ---------------------------------------------------------------
                    if "dirty_data" in resolved_vectors and _budget_remaining():
                        for mode_name in DIRTY_DATA_MODES:
                            if not _budget_remaining():
                                break
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                            recorder.drain()
                            dirty_step = ActionStep(
                                kind="inject_dirty_data",
                                value=mode_name,
                                payload_id=f"dirty_{mode_name}",
                                vector="dirty_data",
                            )
                            apply_dirty_data_stress(page, mode_name)
                            actions_executed += 1
                            page.wait_for_timeout(70)
                            dirty_findings = evaluate_action_exploits(
                                page=page,
                                telemetry=recorder.drain(),
                                viewport=vp_key,
                                url=page.url or goto_url,
                                vector="dirty_data",
                                steps=(init_step, dirty_step),
                                check_visual_regression=True,
                                baseline_snapshot=vp_baseline,
                                include_taste=cfg.include_taste,
                            )
                            # Keep hard structural breaks under dirty-data stress
                            _record_findings(
                                page,
                                [
                                    df
                                    for df in dirty_findings
                                    if df.category != "visual_regression"
                                    or df.visual_category in (
                                        "horizontal_overflow",
                                        "element_overlap_collision",
                                        "z_index_occlusion",
                                    )
                                ],
                            )
                            revert_dirty_data_stress(page)

                    # ---------------------------------------------------------------
                    # Vector 5: Network & API Chaos Fault Injection
                    # ---------------------------------------------------------------
                    if "chaos" in resolved_vectors and is_http and _budget_remaining():
                        chaos_profiles = (
                            NetworkChaosProfile(kind="empty_json", url_pattern="**/*", label="empty_json"),
                            NetworkChaosProfile(kind="http_500", url_pattern="**/*", label="http_500"),
                        )
                        chaos_buttons = [
                            ep
                            for ep in safe_entries
                            if ep.tag == "button" or ep.role == "button"
                        ][:6]

                        for prof in chaos_profiles:
                            if not _budget_remaining():
                                break
                            install_network_chaos(
                                page, prof, target_origin=target_origin or ""
                            )
                            chaos_step = ActionStep(
                                kind="network_chaos",
                                value=prof.kind,
                                payload_id=f"chaos_{prof.kind}",
                                vector="chaos",
                                meta={"url_pattern": prof.url_pattern},
                            )
                            try:
                                recorder.drain()
                                _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=60)
                                actions_executed += 1
                                _record_findings(
                                    page,
                                    evaluate_action_exploits(
                                        page=page,
                                        telemetry=recorder.drain(),
                                        viewport=vp_key,
                                        url=page.url or goto_url,
                                        vector="chaos",
                                        steps=(chaos_step, init_step),
                                        chaos_profile=prof,
                                        ignore_injected_network_errors=True,
                                    ),
                                )
                                for c_ep in chaos_buttons:
                                    if not _budget_remaining():
                                        break
                                    _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                                    recorder.drain()
                                    c_step = ActionStep(
                                        kind="click",
                                        selector=c_ep.selector,
                                        value=c_ep.label[:40],
                                        vector="chaos",
                                    )
                                    execute_action_step(
                                        page, c_step, timeout_ms=min(cfg.timeout_ms, 1500)
                                    )
                                    actions_executed += 1
                                    page.wait_for_timeout(90)
                                    _record_findings(
                                        page,
                                        evaluate_action_exploits(
                                            page=page,
                                            telemetry=recorder.drain(),
                                            viewport=vp_key,
                                            url=page.url or goto_url,
                                            vector="chaos",
                                            selector=c_ep.selector,
                                            steps=(chaos_step, init_step, c_step),
                                            chaos_profile=prof,
                                            ignore_injected_network_errors=True,
                                        ),
                                    )
                            finally:
                                clear_network_chaos(page)

                    # ---------------------------------------------------------------
                    # Vector 6: Top-Level Keyboard Focus-Trap & Escape Probe
                    # ---------------------------------------------------------------
                    if "a11y" in resolved_vectors and _budget_remaining():
                        _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=40)
                        recorder.drain()
                        tab_step = ActionStep(kind="keyboard_tab_probe", vector="a11y")
                        probe_res = run_keyboard_a11y_probe(page, max_tabs=18)
                        actions_executed += 1
                        _record_findings(
                            page,
                            evaluate_keyboard_a11y_probe(
                                probe_res,
                                viewport=vp_key,
                                url=page.url or goto_url,
                                vector="a11y",
                                steps=(init_step, tab_step),
                            ),
                        )
                finally:
                    recorder.stop()
                    clear_network_chaos(page)
                    try:
                        ctx.close()
                    except Exception:  # noqa: BLE001
                        pass

            # ---------------------------------------------------------------
            # Post-Processing: Bounded Trace Minimization + Source Mapping
            # ---------------------------------------------------------------
            raw_findings = registry.all_findings()
            final_findings: list[ExploitFinding] = []
            minimize_budget_s = min(6.0, max(2.0, cfg.time_budget_s * 0.25))
            minimize_deadline = time.perf_counter() + minimize_budget_s
            minimized_count = 0
            for f in raw_findings:
                min_steps = f.steps
                if (
                    cfg.minimize_repros
                    and len(f.steps) > 2
                    and minimized_count < 6
                    and time.perf_counter() < minimize_deadline
                ):
                    minimized_count += 1

                    def _bounded_replay(cand_steps: Sequence[ActionStep], _f: ExploitFinding = f) -> bool:
                        if time.perf_counter() >= minimize_deadline:
                            return False
                        return _replay_trace_checks_bug(
                            browser,
                            goto_url=goto_url,
                            viewport_key=_f.viewport,
                            steps=cand_steps,
                            target_finding=_f,
                            timeout_ms=min(cfg.timeout_ms, 5000),
                            allow_network=effective_allow_network,
                            target_origin=target_origin,
                            baseline_snapshot=baselines_by_vp.get(_f.viewport),
                            include_taste=cfg.include_taste,
                        )

                    min_steps = minimize_exploit_steps(
                        f.steps,
                        _bounded_replay,
                        max_trials=4,
                    )
                src_locs: list[dict[str, Any]] = []
                if cfg.repo_root and f.selector:
                    mapped = map_selectors_to_source([f.selector], cfg.repo_root)
                    src_locs = [loc.to_dict() for loc in mapped.get(f.selector, [])]
                final_findings.append(
                    dataclasses.replace(
                        f,
                        minimal_steps=tuple(min_steps),
                        source_locations=src_locs,
                    )
                )
        finally:
            browser.close()

    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    summary = FuzzSummary(
        target=cfg.target,
        seed=cfg.seed,
        vectors=resolved_vectors,
        viewports=resolved_viewports,
        states_explored=len(visited_states),
        entry_points_discovered=len(discovered_keys),
        actions_executed=actions_executed,
        findings=tuple(final_findings),
        duration_ms=duration_ms,
        out_dir=str(out_path) if out_path is not None else None,
    )

    if out_path is not None:
        summary = write_fuzz_artifacts(summary, out_path)

    return summary


__all__ = ["fuzz_target"]
