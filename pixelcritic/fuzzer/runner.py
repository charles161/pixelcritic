# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic, stack-agnostic multi-step stateful UI fuzzer & regression-test generator."""

from __future__ import annotations

import collections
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
    clear_mutation_guard,
    compute_state_hash,
    discover_entry_points,
    execute_action_step,
    install_mutation_guard,
    is_localhost_url,
    resolve_select_options,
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
    filter_baseline_component_debt,
    read_click_probe_state,
)
from pixelcritic.fuzzer.repro import minimize_exploit_steps, write_fuzz_artifacts
from pixelcritic.fuzzer.types import (
    ALL_VECTORS,
    VIEWPORT_PRESETS,
    ActionStep,
    EntryPoint,
    ExecutionStatus,
    ExploitFinding,
    FuzzConfig,
    FuzzSummary,
    NetworkChaosProfile,
)
from pixelcritic.oracle.browser_pool import _SETTLE_JS
from pixelcritic.runtime.baseline import BaselineSnapshot
from pixelcritic.runtime.grounding import map_selectors_to_source

_CLICKABLE_ROLES = frozenset({"button", "tab", "switch", "menuitem", "link", "checkbox", "radio"})
_CLICKABLE_TAGS = frozenset({"button", "summary", "a"})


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
    storage_state_path: str | None = None,
) -> tuple[BrowserContext, Page]:
    w, h, is_mobile = VIEWPORT_PRESETS.get(viewport_key, (1440, 900, False))
    ctx_kwargs: dict[str, Any] = {
        "viewport": {"width": int(w), "height": int(h)},
        "device_scale_factor": 2 if is_mobile else 1,
        "is_mobile": bool(is_mobile),
        "has_touch": bool(is_mobile),
        "color_scheme": color_scheme,
        "reduced_motion": "reduce",
    }
    if storage_state_path:
        ss_path = Path(storage_state_path)
        if not ss_path.is_file():
            raise FileNotFoundError(f"storage_state file not found: {storage_state_path}")
        ctx_kwargs["storage_state"] = str(ss_path)

    ctx = browser.new_context(**ctx_kwargs)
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
    """Split flat generated input steps into clean per-payload ``[fill/select, optional submit/Enter]`` batches."""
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
                if step.kind in ("submit", "double_click", "press"):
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


def _is_clickable_entry(ep: EntryPoint) -> bool:
    if ep.tag == "input":
        return ep.input_type in ("checkbox", "radio", "button", "submit")
    if ep.tag in ("textarea", "select"):
        return False
    return ep.tag in _CLICKABLE_TAGS or ep.role in _CLICKABLE_ROLES


def _replay_steps_on_page(
    page: Page,
    steps: Sequence[ActionStep],
    *,
    goto_url: str,
    timeout_ms: int,
    target_origin: str | None,
) -> tuple[bool, NetworkChaosProfile, str]:
    """Deterministically replay a prefix trace on ``page`` cleanly from initial load."""
    loaded = False
    active_chaos = NetworkChaosProfile()
    last_selector = ""
    for step in steps:
        if step.kind == "goto":
            _load_target_clean(page, step.value or goto_url, timeout_ms=timeout_ms, wait_ms=40)
            loaded = True
            continue
        if not loaded:
            _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)
            loaded = True
        if step.kind == "network_chaos":
            chaos_kind = str(step.value or "none")
            active_chaos = NetworkChaosProfile(
                kind=chaos_kind,  # type: ignore[arg-type]
                url_pattern=str(step.meta.get("url_pattern", "**/*")),
                label=chaos_kind,
            )
            install_network_chaos(page, active_chaos, target_origin=target_origin or "")
            _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)
            continue
        if step.kind == "inject_dirty_data":
            apply_dirty_data_stress(page, step.value or "long_copy")
            continue
        res = execute_action_step(page, step, timeout_ms=min(timeout_ms, 3000))
        if step.selector:
            last_selector = step.selector
        if not res.get("ok", True):
            return False, active_chaos, last_selector
    if not loaded:
        _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)
    return True, active_chaos, last_selector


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
    desktop_baseline: BaselineSnapshot | None,
    include_taste: bool,
    storage_state_path: str | None = None,
    block_http_mutations: bool = False,
    exact_fingerprint: bool = True,
    action_timeout_ms: int = 2500,
) -> bool:
    """Replay a candidate trace in a fresh context and confirm exact fingerprint reproduction."""
    ctx, page = _new_context_and_page(
        browser,
        viewport_key=viewport_key,
        timeout_ms=timeout_ms,
        allow_network=allow_network,
        color_scheme="light",
        storage_state_path=storage_state_path,
    )
    if block_http_mutations:
        install_mutation_guard(
            page,
            target_origin=target_origin or "",
            allow_mutations=False,
            block_http_mutations=True,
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
                _load_target_clean(page, step.value or goto_url, timeout_ms=timeout_ms, wait_ms=40)
                loaded = True
                continue
            if not loaded:
                _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)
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
                _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)
                continue
            if step.kind == "click" and target_finding.category == "dead_click_no_effect":
                before_p = capture_click_probe_state(page, step.selector)
                recorder.drain()
                execute_action_step(page, step, timeout_ms=min(timeout_ms, 3000))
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
                a11y_probe = run_keyboard_a11y_probe(page, max_tabs=16)
                continue
            if step.kind == "inject_dirty_data":
                apply_dirty_data_stress(page, step.value or "long_copy")
                continue
            res = execute_action_step(page, step, timeout_ms=min(timeout_ms, action_timeout_ms))
            if not res.get("ok", True):
                return False
            if step.selector:
                last_selector = step.selector

        if not loaded:
            _load_target_clean(page, goto_url, timeout_ms=timeout_ms, wait_ms=40)

        if target_finding.category in ("keyboard_focus_trap", "modal_unclosable") and a11y_probe is None:
            a11y_probe = run_keyboard_a11y_probe(page, max_tabs=16)

        page.wait_for_timeout(80)
        tel = recorder.drain()

        # Responsive initial-viewport regression check uses desktop_baseline
        eff_baseline = baseline_snapshot
        if (
            target_finding.category == "visual_regression"
            and target_finding.vector == "viewports"
            and any(s.kind == "set_viewport" for s in steps)
        ):
            eff_baseline = None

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
            baseline_snapshot=eff_baseline,
            include_taste=include_taste,
            click_probe=click_probe,
            a11y_probe=a11y_probe,
        )
        if eff_baseline is None and desktop_baseline is not None:
            findings = filter_baseline_component_debt(findings, desktop_baseline)

        for cand in findings:
            if cand.fingerprint == target_finding.fingerprint:
                return True
            if not exact_fingerprint and (
                cand.category == target_finding.category
                and cand.visual_category == target_finding.visual_category
                and cand.component_group == target_finding.component_group
            ):
                return True
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        recorder.stop()
        clear_network_chaos(page)
        clear_mutation_guard(page)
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
    max_depth: int = 3,
    max_inputs_per_field: int = 4,
    time_budget_s: float = 45.0,
    timeout_ms: int = 12000,
    safe_mode: bool = True,
    allow_mutations: bool = False,
    allow_external_host: bool = False,
    allow_network: bool = False,
    storage_state_path: str | None = None,
    minimize_repros: bool = True,
    verify_repros: bool = True,
    out_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    include_taste: bool = False,
) -> FuzzSummary:
    """Explore an app's UI states, stress edge cases, and generate reproducible Playwright tests."""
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
            max_depth=int(max_depth),
            max_inputs_per_field=int(max_inputs_per_field),
            time_budget_s=float(time_budget_s),
            timeout_ms=int(timeout_ms),
            safe_mode=bool(safe_mode),
            allow_mutations=bool(allow_mutations),
            allow_external_host=bool(allow_external_host),
            allow_network=bool(allow_network),
            storage_state_path=str(storage_state_path) if storage_state_path else None,
            minimize_repros=bool(minimize_repros),
            verify_repros=bool(verify_repros),
            out_dir=str(out_dir) if out_dir is not None else None,
            repo_root=str(repo_root) if repo_root is not None else None,
            include_taste=bool(include_taste),
        )

    resolved_viewports = _normalize_fuzz_viewports(cfg.viewports)
    resolved_vectors = _normalize_fuzz_vectors(cfg.vectors)
    goto_url, is_http, target_origin = _resolve_fuzz_target(cfg.target)
    is_local = is_localhost_url(goto_url)

    # Hard safety boundary: refuse unattended mutating mode on non-localhost hosts unless explicitly opted in.
    if (cfg.allow_mutations or not cfg.safe_mode) and not is_local and not cfg.allow_external_host:
        raise ValueError(
            "Refusing mutating/non-safe fuzzing against non-localhost target "
            f"{goto_url!r}. Pass --allow-external-host only on explicitly authorized disposable environments."
        )

    effective_allow_network = bool(cfg.allow_network or is_http)
    block_http_mutations = bool(cfg.safe_mode and not cfg.allow_mutations)

    out_path: Path | None = Path(cfg.out_dir) if cfg.out_dir else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    budget_hit = False
    had_fatal_error = False

    # Allocate time cleanly per viewport so desktop cannot starve mobile!
    total_explore_budget_s = cfg.time_budget_s * 0.80
    vp_slice_s = total_explore_budget_s / max(1, len(resolved_viewports))

    def _within_global_budget() -> bool:
        nonlocal budget_hit
        if (time.perf_counter() - t_start) >= cfg.time_budget_s:
            budget_hit = True
            return False
        return True

    registry = ExploitRegistry()
    visited_states: set[str] = set()
    discovered_keys: set[tuple[str, str]] = set()
    actions_executed = 0
    actions_failed = 0
    max_depth_reached = 0
    blocked_mutations = 0
    baselines_by_vp: dict[str, BaselineSnapshot] = {}

    def _record_findings(
        page: Page,
        candidates: Sequence[ExploitFinding],
    ) -> list[ExploitFinding]:
        added_or_updated: list[ExploitFinding] = []
        for cand in candidates:
            # Attach storage_state metadata if used so exported repros honor auth state
            if cfg.storage_state_path and "storage_state_path" not in cand.evidence:
                ev = dict(cand.evidence)
                ev["storage_state_path"] = cfg.storage_state_path
                cand = dataclasses.replace(cand, evidence=ev)
            stored, needs_shot = registry.add_with_status(cand)
            if needs_shot:
                if out_path is not None:
                    shot = capture_exploit_screenshot(page, stored, out_path)
                    if shot is not None:
                        updated = registry.update_artifacts(
                            stored.fingerprint, screenshot_path=shot
                        )
                        if updated is not None:
                            stored = updated
                added_or_updated.append(stored)
        return added_or_updated

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-dev-shm-usage", "--disable-gpu"],
        )
        try:
            for vp_idx, vp_key in enumerate(resolved_viewports):
                if not _within_global_budget():
                    break
                vp_deadline = min(
                    t_start + cfg.time_budget_s * 0.85,
                    time.perf_counter() + vp_slice_s,
                )

                def _within_vp_budget() -> bool:
                    nonlocal budget_hit
                    if time.perf_counter() >= vp_deadline:
                        budget_hit = True
                        return False
                    return True

                ctx, page = _new_context_and_page(
                    browser,
                    viewport_key=vp_key,
                    timeout_ms=cfg.timeout_ms,
                    allow_network=effective_allow_network,
                    color_scheme="light",
                    storage_state_path=cfg.storage_state_path,
                )
                mut_guard: dict[str, Any] | None = None
                if block_http_mutations:
                    mut_guard = install_mutation_guard(
                        page,
                        target_origin=target_origin or "",
                        allow_mutations=False,
                        block_http_mutations=True,
                    )
                recorder = PageTelemetryRecorder(page).start()
                try:
                    # 0. Initial load & baseline capture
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

                    if (
                        vp_idx > 0
                        and vp_key in ("mobile", "se", "tablet")
                        and "viewports" in resolved_vectors
                        and "desktop" in baselines_by_vp
                    ):
                        # Compare narrow viewport cleanly using component-family desktop baseline
                        # (avoids invalid cross-viewport fingerprint replacement!)
                        raw_resp = detect_differential_visual_exploits(
                            page,
                            viewport=vp_key,
                            baseline_snapshot=None,
                            include_taste=cfg.include_taste,
                            vector="viewports",
                            url=page.url or goto_url,
                            steps=(
                                ActionStep(kind="set_viewport", value=vp_key, vector="viewports"),
                                init_step,
                            ),
                            suppress_baseline_component_debt=False,
                        )
                        filtered_resp = [
                            rf
                            for rf in filter_baseline_component_debt(
                                raw_resp, baselines_by_vp["desktop"]
                            )
                            if rf.visual_category in (
                                "horizontal_overflow",
                                "z_index_occlusion",
                                "element_overlap_collision",
                                "text_clipping_truncation",
                            )
                        ]
                        _record_findings(page, filtered_resp)

                    init_hash = compute_state_hash(page)
                    visited_states.add(f"{vp_key}:{init_hash}")

                    root_entries = discover_entry_points(
                        page,
                        safe_mode=cfg.safe_mode,
                        allow_mutations=cfg.allow_mutations,
                        same_origin=target_origin,
                    )
                    for ep in root_entries:
                        discovered_keys.add((ep.role, ep.selector))

                    safe_root_entries = [
                        ep for ep in root_entries if not (cfg.safe_mode and ep.is_destructive)
                    ]

                    # Resolve concrete <select> option values upfront so steps never store literal "first"/"last"
                    select_options_map: dict[str, list[str]] = {}
                    for ep in safe_root_entries:
                        if ep.tag == "select":
                            opts = resolve_select_options(page, ep.selector, timeout_ms=2000)
                            if opts:
                                select_options_map[ep.selector] = opts

                    per_vp_action_limit = max(10, cfg.max_actions // max(1, len(resolved_viewports)))
                    vp_actions_used = 0
                    vp_states_visited = 1

                    # ---------------------------------------------------------------
                    # Vector 1: TRUE Multi-Step Stateful BFS Queue (depth 1 .. max_depth)
                    # ---------------------------------------------------------------
                    if "states" in resolved_vectors and _within_vp_budget():
                        root_sel_set = {ep.selector for ep in safe_root_entries}
                        # Queue items: (prefix_trace, depth, candidate_entries, parent_known_selectors)
                        queue: collections.deque[
                            tuple[tuple[ActionStep, ...], int, list[EntryPoint], set[str]]
                        ] = collections.deque()

                        initial_queue_entries = [
                            ep for ep in safe_root_entries if _is_clickable_entry(ep)
                        ]
                        # Also seed depth-1 standalone text inputs (e.g. React TodoMVC .new-todo!)
                        # into BFS so creating an item unlocks depth-2 controls (toggle, edit, filter)!
                        standalone_seed_inputs = [
                            ep
                            for ep in safe_root_entries
                            if ep.tag == "input"
                            and ep.input_type in ("text", "search", "")
                            and not ep.form_selector
                        ][:2]

                        queue.append(((init_step,), 0, initial_queue_entries, set()))

                        for s_in in standalone_seed_inputs:
                            if not _within_vp_budget() or vp_actions_used >= per_vp_action_limit:
                                break
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                            recorder.drain()
                            seed_fill = ActionStep(
                                kind="fill",
                                selector=s_in.selector,
                                value="PixelCritic sample task",
                                payload_id="bfs_seed_item",
                                vector="states",
                            )
                            seed_enter = ActionStep(
                                kind="press",
                                selector=s_in.selector,
                                value="Enter",
                                payload_id="bfs_seed_enter",
                                vector="states",
                            )
                            r_f = execute_action_step(page, seed_fill, timeout_ms=2500)
                            r_e = execute_action_step(page, seed_enter, timeout_ms=2500)
                            if r_f.get("ok") and r_e.get("ok"):
                                actions_executed += 2
                                vp_actions_used += 2
                                page.wait_for_timeout(80)
                                new_h = compute_state_hash(page)
                                sk = f"{vp_key}:{new_h}"
                                if sk not in visited_states and vp_states_visited < cfg.max_states:
                                    visited_states.add(sk)
                                    vp_states_visited += 1
                                    max_depth_reached = max(max_depth_reached, 1)
                                    sub_eps = [
                                        ep
                                        for ep in discover_entry_points(
                                            page,
                                            safe_mode=cfg.safe_mode,
                                            allow_mutations=cfg.allow_mutations,
                                            same_origin=target_origin,
                                        )
                                        if not (cfg.safe_mode and ep.is_destructive)
                                    ]
                                    for ep in sub_eps:
                                        discovered_keys.add((ep.role, ep.selector))
                                    fresh_clickables = [
                                        ep
                                        for ep in sub_eps
                                        if _is_clickable_entry(ep) and ep.selector not in root_sel_set
                                    ]
                                    if fresh_clickables and cfg.max_depth >= 2:
                                        queue.append(
                                            (
                                                (init_step, seed_fill, seed_enter),
                                                1,
                                                fresh_clickables[:8],
                                                root_sel_set | {ep.selector for ep in fresh_clickables},
                                            )
                                        )
                            else:
                                actions_failed += 1

                        while queue and _within_vp_budget():
                            if vp_actions_used >= per_vp_action_limit or vp_states_visited >= cfg.max_states:
                                break
                            prefix_trace, depth, cand_entries, seen_sels = queue.popleft()
                            next_depth = depth + 1

                            for ep in cand_entries:
                                if not _within_vp_budget():
                                    break
                                if vp_actions_used >= per_vp_action_limit or vp_states_visited >= cfg.max_states:
                                    break

                                # Replay prefix_trace cleanly so every branch has exact standalone steps
                                ok_prefix, _, _ = _replay_steps_on_page(
                                    page,
                                    prefix_trace,
                                    goto_url=goto_url,
                                    timeout_ms=cfg.timeout_ms,
                                    target_origin=target_origin,
                                )
                                if not ok_prefix:
                                    actions_failed += 1
                                    continue
                                recorder.drain()

                                step = ActionStep(
                                    kind="click",
                                    selector=ep.selector,
                                    value=ep.label[:40],
                                    vector="states",
                                )
                                trace = (*prefix_trace, step)

                                before_probe = capture_click_probe_state(page, ep.selector)
                                exec_res = execute_action_step(
                                    page, step, timeout_ms=min(cfg.timeout_ms, 3000)
                                )
                                if not exec_res.get("ok"):
                                    actions_failed += 1
                                    continue

                                actions_executed += 1
                                vp_actions_used += 1
                                max_depth_reached = max(max_depth_reached, next_depth)
                                page.wait_for_timeout(85)
                                after_probe = read_click_probe_state(page, ep.selector)
                                tel = recorder.drain()

                                click_eval = evaluate_click_effect(
                                    before_probe,
                                    after_probe,
                                    selector=ep.selector,
                                    requests_started=tel.requests_started,
                                    dialogs_seen=tel.dialogs_seen,
                                    popups_seen=tel.popups_seen,
                                    page_errors=len(tel.page_errors),
                                )
                                if click_eval.get("is_dead_click"):
                                    # Confirm dead click in a clean replay without mutating trace
                                    ok_re, _, _ = _replay_steps_on_page(
                                        page,
                                        prefix_trace,
                                        goto_url=goto_url,
                                        timeout_ms=cfg.timeout_ms,
                                        target_origin=target_origin,
                                    )
                                    if ok_re:
                                        b2 = capture_click_probe_state(page, ep.selector)
                                        recorder.drain()
                                        execute_action_step(page, step, timeout_ms=min(cfg.timeout_ms, 3000))
                                        page.wait_for_timeout(85)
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

                                modal_opened_now = bool(
                                    exec_res.get("dialog_opened") or _find_open_modal_count(page) > 0
                                )

                                # 1. Compute state hash while any newly opened modal is STILL OPEN
                                state_h = compute_state_hash(page)
                                state_key = f"{vp_key}:{state_h}"
                                is_new_state = state_key not in visited_states
                                if is_new_state:
                                    visited_states.add(state_key)
                                    vp_states_visited += 1

                                # 2. Evaluate visual findings + broken assets while modal is STILL OPEN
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
                                        a11y_probe=None,
                                    ),
                                )

                                # 3. TRUE MULTI-STEP BFS ENQUEUE while modal is STILL OPEN!
                                if is_new_state and next_depth < cfg.max_depth and vp_states_visited < cfg.max_states:
                                    sub_eps = [
                                        se
                                        for se in discover_entry_points(
                                            page,
                                            safe_mode=cfg.safe_mode,
                                            allow_mutations=cfg.allow_mutations,
                                            same_origin=target_origin,
                                        )
                                        if not (cfg.safe_mode and se.is_destructive)
                                    ]
                                    for se in sub_eps:
                                        discovered_keys.add((se.role, se.selector))
                                    newly_revealed = [
                                        se
                                        for se in sub_eps
                                        if _is_clickable_entry(se)
                                        and se.selector not in seen_sels
                                        and se.selector not in root_sel_set
                                        and se.selector != ep.selector
                                    ][:6]
                                    if newly_revealed:
                                        queue.append(
                                            (
                                                trace,
                                                next_depth,
                                                newly_revealed,
                                                seen_sels | {se.selector for se in newly_revealed},
                                            )
                                        )

                                # 4. Run keyboard a11y/Escape probe AFTER visual + BFS enqueue so closing
                                #    working accessible modals never hides their interior controls!
                                if "a11y" in resolved_vectors and modal_opened_now:
                                    a11y_res = run_keyboard_a11y_probe(page, max_tabs=16)
                                    _record_findings(
                                        page,
                                        evaluate_keyboard_a11y_probe(
                                            a11y_res,
                                            viewport=vp_key,
                                            url=page.url or goto_url,
                                            vector="states",
                                            steps=trace,
                                        ),
                                    )

                    # ---------------------------------------------------------------
                    # Vector 2: Deterministic Typed Adversarial Input Fuzzing
                    # ---------------------------------------------------------------
                    if "inputs" in resolved_vectors and _within_vp_budget():
                        input_steps = generate_input_steps(
                            safe_root_entries,
                            seed=cfg.seed,
                            max_inputs_per_field=cfg.max_inputs_per_field,
                            select_options_by_selector=select_options_map,
                            allow_mutations=bool(cfg.allow_mutations or not cfg.safe_mode),
                        )
                        batches = _group_input_batches(input_steps)
                        for batch in batches:
                            if not _within_vp_budget() or vp_actions_used >= per_vp_action_limit * 2:
                                break
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=35)
                            recorder.drain()

                            executed_trace: list[ActionStep] = [init_step]
                            last_sel = ""
                            has_xss_payload = False
                            for b_step in batch:
                                ex = execute_action_step(
                                    page, b_step, timeout_ms=min(cfg.timeout_ms, 3000)
                                )
                                if not ex.get("ok"):
                                    actions_failed += 1
                                    continue
                                # Replace select strategy placeholder with concrete resolved_value
                                concrete_step = b_step
                                if b_step.kind == "select" and ex.get("resolved_value"):
                                    concrete_step = dataclasses.replace(
                                        b_step,
                                        value=str(ex["resolved_value"]),
                                        meta={**b_step.meta, "resolved_value": str(ex["resolved_value"])},
                                    )
                                actions_executed += 1
                                vp_actions_used += 1
                                executed_trace.append(concrete_step)
                                if concrete_step.selector:
                                    last_sel = concrete_step.selector
                                if (
                                    "xss" in concrete_step.payload_id.lower()
                                    or "data-pc-xss-canary" in concrete_step.value
                                ):
                                    has_xss_payload = True
                            page.wait_for_timeout(85)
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
                    # Vector 3: Dark Mode, 200% Zoom & Scrolled Sticky-Header Stress
                    # ---------------------------------------------------------------
                    if "viewports" in resolved_vectors and _within_vp_budget():
                        # 3a. Dark mode parity
                        _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=35)
                        recorder.drain()
                        dark_step = ActionStep(
                            kind="emulate_color_scheme", value="dark", vector="viewports"
                        )
                        execute_action_step(page, dark_step, timeout_ms=2500)
                        actions_executed += 1
                        page.wait_for_timeout(75)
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

                        # 3b. 200% zoom stress (hard overflow / occlusion check)
                        if _within_vp_budget():
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                            recorder.drain()
                            zoom_step = ActionStep(
                                kind="set_zoom", value="200%", vector="viewports"
                            )
                            execute_action_step(page, zoom_step, timeout_ms=2500)
                            actions_executed += 1
                            page.wait_for_timeout(70)
                            zoom_findings = evaluate_action_exploits(
                                page=page,
                                telemetry=recorder.drain(),
                                viewport=vp_key,
                                url=page.url or goto_url,
                                vector="viewports",
                                steps=(init_step, zoom_step),
                                check_visual_regression=True,
                                baseline_snapshot=vp_baseline,
                                include_taste=cfg.include_taste,
                            )
                            _record_findings(
                                page,
                                [
                                    zf
                                    for zf in zoom_findings
                                    if zf.category != "visual_regression"
                                    or zf.visual_category in ("horizontal_overflow", "z_index_occlusion")
                                ],
                            )
                            execute_action_step(
                                page, ActionStep(kind="set_zoom", value="100%", vector="viewports")
                            )

                        # 3c. Scrolled sticky-header + header button modal occlusion
                        if _within_vp_budget():
                            _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                            recorder.drain()
                            scroll_step = ActionStep(kind="scroll", value="480", vector="viewports")
                            execute_action_step(page, scroll_step, timeout_ms=2500)
                            actions_executed += 1
                            page.wait_for_timeout(70)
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
                            sticky_btns = [
                                ep
                                for ep in safe_root_entries
                                if ep.tag == "button" and _is_in_sticky_header(page, ep.selector)
                            ][:4]
                            for s_ep in sticky_btns:
                                if not _within_vp_budget():
                                    break
                                _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                                execute_action_step(page, scroll_step, timeout_ms=2500)
                                recorder.drain()
                                click_s = ActionStep(
                                    kind="click",
                                    selector=s_ep.selector,
                                    value=s_ep.label[:40],
                                    vector="viewports",
                                )
                                ex_s = execute_action_step(page, click_s, timeout_ms=2500)
                                if not ex_s.get("ok"):
                                    actions_failed += 1
                                    continue
                                actions_executed += 1
                                page.wait_for_timeout(85)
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
                    if "dirty_data" in resolved_vectors and _within_vp_budget():
                        for mode_name in DIRTY_DATA_MODES:
                            if not _within_vp_budget():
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
                            page.wait_for_timeout(65)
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
                    if "chaos" in resolved_vectors and is_http and _within_vp_budget():
                        chaos_profiles = (
                            NetworkChaosProfile(kind="empty_json", url_pattern="**/*", label="empty_json"),
                            NetworkChaosProfile(kind="http_500", url_pattern="**/*", label="http_500"),
                        )
                        chaos_buttons = [
                            ep
                            for ep in safe_root_entries
                            if ep.tag == "button" or ep.role == "button"
                        ][:5]

                        for prof in chaos_profiles:
                            if not _within_vp_budget():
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
                                _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=55)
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
                                    if not _within_vp_budget():
                                        break
                                    _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=30)
                                    recorder.drain()
                                    c_step = ActionStep(
                                        kind="click",
                                        selector=c_ep.selector,
                                        value=c_ep.label[:40],
                                        vector="chaos",
                                    )
                                    ex_c = execute_action_step(page, c_step, timeout_ms=1500)
                                    if not ex_c.get("ok"):
                                        actions_failed += 1
                                        continue
                                    actions_executed += 1
                                    page.wait_for_timeout(85)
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
                    if "a11y" in resolved_vectors and _within_vp_budget():
                        _load_target_clean(page, goto_url, timeout_ms=cfg.timeout_ms, wait_ms=35)
                        recorder.drain()
                        tab_step = ActionStep(kind="keyboard_tab_probe", vector="a11y")
                        probe_res = run_keyboard_a11y_probe(page, max_tabs=16)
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
                    if mut_guard is not None:
                        blocked_mutations += int(mut_guard.get("stats", {}).get("blocked", 0))
                    recorder.stop()
                    clear_network_chaos(page)
                    clear_mutation_guard(page)
                    try:
                        ctx.close()
                    except Exception:  # noqa: BLE001
                        pass

            # ---------------------------------------------------------------
            # Post-Processing: Single Repo Scan + Bounded Exact Minimization
            # + Independent Fresh-Context Replay Verification (evidence_level)
            # ---------------------------------------------------------------
            raw_findings = registry.all_findings()

            # Scan repo ONCE for all unique selectors across all findings!
            source_map_by_selector: dict[str, list[dict[str, Any]]] = {}
            if cfg.repo_root and raw_findings:
                unique_sels = list(
                    dict.fromkeys(f.selector for f in raw_findings if f.selector)
                )
                if unique_sels:
                    mapped = map_selectors_to_source(unique_sels, cfg.repo_root)
                    source_map_by_selector = {
                        sel: [loc.to_dict() for loc in locs]
                        for sel, locs in mapped.items()
                        if locs
                    }

            min_budget_s = min(5.0, max(2.0, cfg.time_budget_s * 0.12))
            verify_budget_s = min(10.0, max(4.0, cfg.time_budget_s * 0.22))
            min_deadline = time.perf_counter() + min_budget_s
            final_findings: list[ExploitFinding] = []
            minimized_count = 0
            verified_count = 0

            # Pass 1: Bounded exact minimization (separate budget so minimization never starves verification!)
            minimized_pairs: list[tuple[ExploitFinding, tuple[ActionStep, ...], bool]] = []
            for f in raw_findings:
                min_steps = f.steps
                already_verified = False
                if (
                    cfg.minimize_repros
                    and len(f.steps) > 2
                    and minimized_count < 6
                    and time.perf_counter() < min_deadline
                ):
                    minimized_count += 1

                    def _exact_replay(cand_steps: Sequence[ActionStep], _f: ExploitFinding = f) -> bool:
                        if time.perf_counter() >= min_deadline:
                            return False
                        return _replay_trace_checks_bug(
                            browser,
                            goto_url=goto_url,
                            viewport_key=_f.viewport,
                            steps=cand_steps,
                            target_finding=_f,
                            timeout_ms=min(cfg.timeout_ms, 4000),
                            allow_network=effective_allow_network,
                            target_origin=target_origin,
                            baseline_snapshot=baselines_by_vp.get(_f.viewport),
                            desktop_baseline=baselines_by_vp.get("desktop"),
                            include_taste=cfg.include_taste,
                            storage_state_path=cfg.storage_state_path,
                            block_http_mutations=block_http_mutations,
                            exact_fingerprint=True,
                            action_timeout_ms=900,
                        )

                    min_steps = minimize_exploit_steps(f.steps, _exact_replay, max_trials=4)
                    if len(min_steps) < len(f.steps):
                        already_verified = True
                minimized_pairs.append((f, tuple(min_steps), already_verified))

            # Pass 2: Guaranteed dedicated fresh-context verification gate -> promotes "observed" -> "reproduced"!
            verify_deadline = time.perf_counter() + verify_budget_s
            for f, min_steps, already_verified in minimized_pairs:
                evidence_level = "reproduced" if already_verified else f.evidence_level
                if (
                    cfg.verify_repros
                    and evidence_level != "reproduced"
                    and verified_count < 10
                    and time.perf_counter() < verify_deadline
                ):
                    verified_count += 1
                    reproduced_ok = _replay_trace_checks_bug(
                        browser,
                        goto_url=goto_url,
                        viewport_key=f.viewport,
                        steps=min_steps,
                        target_finding=f,
                        timeout_ms=min(cfg.timeout_ms, 5000),
                        allow_network=effective_allow_network,
                        target_origin=target_origin,
                        baseline_snapshot=baselines_by_vp.get(f.viewport),
                        desktop_baseline=baselines_by_vp.get("desktop"),
                        include_taste=cfg.include_taste,
                        storage_state_path=cfg.storage_state_path,
                        block_http_mutations=block_http_mutations,
                        exact_fingerprint=True,
                        action_timeout_ms=2500,
                    )
                    if reproduced_ok:
                        evidence_level = "reproduced"

                final_findings.append(
                    dataclasses.replace(
                        f,
                        minimal_steps=min_steps,
                        evidence_level=evidence_level,
                        source_locations=source_map_by_selector.get(f.selector, []),
                    )
                )
        except Exception:
            had_fatal_error = True
            raise
        finally:
            browser.close()

    exec_status: ExecutionStatus = (
        "error" if had_fatal_error else ("budget_reached" if budget_hit else "complete")
    )

    prelim_summary = FuzzSummary(
        target=cfg.target,
        seed=cfg.seed,
        vectors=resolved_vectors,
        viewports=resolved_viewports,
        states_explored=len(visited_states),
        entry_points_discovered=len(discovered_keys),
        actions_executed=actions_executed,
        actions_failed=actions_failed,
        max_depth_reached=max_depth_reached,
        blocked_mutations=blocked_mutations,
        execution_status=exec_status,
        findings=tuple(final_findings),
        duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        out_dir=str(out_path) if out_path is not None else None,
    )

    if out_path is not None:
        prelim_summary = write_fuzz_artifacts(prelim_summary, out_path)
        # Update duration_ms to include report generation honestly!
        prelim_summary = dataclasses.replace(
            prelim_summary,
            duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        )

    return prelim_summary


__all__ = ["fuzz_target"]
