# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Shared deterministic data contracts for the PixelCritic UI fuzzing & bug-exploit engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ActionKind = Literal[
    "goto",
    "click",
    "double_click",
    "fill",
    "select",
    "submit",
    "press",
    "scroll",
    "set_viewport",
    "emulate_color_scheme",
    "set_zoom",
    "inject_dirty_data",
    "set_rtl",
    "network_chaos",
    "keyboard_tab_probe",
]

NetworkChaosKind = Literal[
    "none",
    "empty_json",
    "http_500",
    "broken_images",
    "network_abort",
]

Severity = Literal["critical", "major", "minor"]

BugCategory = Literal[
    "uncaught_js_exception",
    "console_error",
    "http_5xx_crash",
    "unhandled_network_failure",
    "dead_click_no_effect",
    "keyboard_focus_trap",
    "modal_unclosable",
    "xss_raw_html_reflection",
    "broken_asset_404",
    "visual_regression",
]

EvidenceLevel = Literal[
    "observed",
    "reproduced",
    "regression_test_verified",
]

FindingClassification = Literal[
    "existing_debt",
    "newly_discovered_state",
    "stress_induced",
    "pr_regression",
]

ExecutionStatus = Literal[
    "complete",
    "budget_reached",
    "error",
]

ALL_VECTORS: tuple[str, ...] = (
    "states",
    "inputs",
    "dirty_data",
    "viewports",
    "chaos",
    "a11y",
)

VIEWPORT_PRESETS: dict[str, tuple[int, int, bool]] = {
    "se": (320, 568, True),
    "mobile": (390, 844, True),
    "tablet": (768, 1024, True),
    "desktop": (1440, 900, False),
}


@dataclass(frozen=True)
class NetworkChaosProfile:
    """Deterministic network fault-injection profile applied via Playwright page.route."""

    kind: NetworkChaosKind = "none"
    url_pattern: str = "**/*"
    label: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EntryPoint:
    """Discovered stack-agnostic interactive control (standard DOM or open Shadow DOM)."""

    selector: str
    tag: str
    role: str
    input_type: str = ""
    label: str = ""
    href: str = ""
    in_shadow_dom: bool = False
    shadow_host_chain: tuple[str, ...] = ()
    form_selector: str = ""
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    dom_order: int = 0
    is_destructive: bool = False
    destructive_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["shadow_host_chain"] = list(self.shadow_host_chain)
        data["bbox"] = list(self.bbox)
        return data


@dataclass(frozen=True)
class ActionStep:
    """Single deterministic, serializable browser action inside an exploit trace."""

    kind: ActionKind
    selector: str = ""
    value: str = ""
    payload_id: str = ""
    vector: str = "states"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "selector": self.selector,
            "value": self.value,
            "payload_id": self.payload_id,
            "vector": self.vector,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ActionStep:
        return cls(
            kind=raw["kind"],
            selector=str(raw.get("selector", "")),
            value=str(raw.get("value", "")),
            payload_id=str(raw.get("payload_id", "")),
            vector=str(raw.get("vector", "states")),
            meta=dict(raw.get("meta") or {}),
        )


@dataclass(frozen=True)
class ExploitFinding:
    """Single proven, deduplicated bug exploited during deterministic fuzzing."""

    finding_id: str
    fingerprint: str
    category: BugCategory
    severity: Severity
    title: str
    summary: str
    vector: str
    viewport: str
    url: str
    selector: str = ""
    visual_category: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    steps: tuple[ActionStep, ...] = ()
    minimal_steps: tuple[ActionStep, ...] = ()
    chaos_profile: NetworkChaosProfile = field(default_factory=NetworkChaosProfile)
    screenshot_path: str | None = None
    repro_py_path: str | None = None
    repro_ts_path: str | None = None
    source_locations: list[dict[str, Any]] = field(default_factory=list)
    occurrence_count: int = 1
    evidence_level: EvidenceLevel = "observed"
    classification: FindingClassification = "newly_discovered_state"
    component_group: str = ""
    sample_selectors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "fingerprint": self.fingerprint,
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "summary": self.summary,
            "vector": self.vector,
            "viewport": self.viewport,
            "url": self.url,
            "selector": self.selector,
            "visual_category": self.visual_category,
            "evidence": dict(self.evidence),
            "steps": [s.to_dict() for s in self.steps],
            "minimal_steps": [s.to_dict() for s in self.minimal_steps],
            "chaos_profile": self.chaos_profile.to_dict(),
            "screenshot_path": self.screenshot_path,
            "repro_py_path": self.repro_py_path,
            "repro_ts_path": self.repro_ts_path,
            "source_locations": list(self.source_locations),
            "occurrence_count": int(self.occurrence_count),
            "evidence_level": self.evidence_level,
            "classification": self.classification,
            "component_group": self.component_group,
            "sample_selectors": list(self.sample_selectors),
        }


@dataclass(frozen=True)
class FuzzConfig:
    """Deterministic configuration for a PixelCritic UI fuzzing run."""

    target: str
    seed: int = 42
    viewports: tuple[str, ...] = ("desktop", "mobile")
    vectors: tuple[str, ...] = ALL_VECTORS
    max_states: int = 16
    max_actions: int = 60
    max_depth: int = 3
    max_inputs_per_field: int = 4
    time_budget_s: float = 45.0
    timeout_ms: int = 12000
    safe_mode: bool = True
    allow_mutations: bool = False
    allow_external_host: bool = False
    allow_network: bool = False
    storage_state_path: str | None = None
    minimize_repros: bool = True
    verify_repros: bool = True
    out_dir: str | None = None
    repo_root: str | None = None
    include_taste: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["viewports"] = list(self.viewports)
        data["vectors"] = list(self.vectors)
        return data


@dataclass(frozen=True)
class FuzzSummary:
    """Complete deterministic output of a PixelCritic UI fuzzing session."""

    target: str
    seed: int
    vectors: tuple[str, ...]
    viewports: tuple[str, ...]
    states_explored: int
    entry_points_discovered: int
    actions_executed: int
    findings: tuple[ExploitFinding, ...]
    duration_ms: float
    out_dir: str | None = None
    report_html_path: str | None = None
    report_json_path: str | None = None
    summary_md_path: str | None = None
    execution_status: ExecutionStatus = "complete"
    actions_failed: int = 0
    max_depth_reached: int = 0
    blocked_mutations: int = 0

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "critical")

    @property
    def major_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "major")

    @property
    def minor_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "minor")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "seed": int(self.seed),
            "vectors": list(self.vectors),
            "viewports": list(self.viewports),
            "states_explored": int(self.states_explored),
            "entry_points_discovered": int(self.entry_points_discovered),
            "actions_executed": int(self.actions_executed),
            "actions_failed": int(self.actions_failed),
            "max_depth_reached": int(self.max_depth_reached),
            "blocked_mutations": int(self.blocked_mutations),
            "execution_status": self.execution_status,
            "total_findings": len(self.findings),
            "counts_by_severity": {
                "critical": self.critical_count,
                "major": self.major_count,
                "minor": self.minor_count,
            },
            "counts_by_category": _count_by(self.findings, lambda f: f.category),
            "counts_by_vector": _count_by(self.findings, lambda f: f.vector),
            "counts_by_evidence_level": _count_by(self.findings, lambda f: f.evidence_level),
            "counts_by_classification": _count_by(self.findings, lambda f: f.classification),
            "findings": [f.to_dict() for f in self.findings],
            "duration_ms": round(self.duration_ms, 2),
            "out_dir": self.out_dir,
            "report_html_path": self.report_html_path,
            "report_json_path": self.report_json_path,
            "summary_md_path": self.summary_md_path,
        }


def _count_by(items: tuple[ExploitFinding, ...], key_fn: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        k = str(key_fn(item))
        counts[k] = counts.get(k, 0) + 1
    return dict(sorted(counts.items()))
