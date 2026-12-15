# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""FastMCP server exposing PixelCritic visual audit, DOM pruning, and CSS verification tools."""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pixelcritic.runtime.backends import InferenceBackend, OpenAICompatBackend
from pixelcritic.runtime.loop import (
    audit_target,
    prune_target_dom,
    verify_target_css_patches,
)
from pixelcritic.schema import CSSPatch

_FastMCPClass: Any = None
try:
    from mcp.server.fastmcp import FastMCP as _ImportedFastMCP  # type: ignore[import-not-found]

    _FastMCPClass = _ImportedFastMCP
except ImportError:
    try:
        from fastmcp import FastMCP as _ImportedFastMCP  # type: ignore[import-not-found]

        _FastMCPClass = _ImportedFastMCP
    except ImportError:
        _FastMCPClass = None

HAS_MCP: bool = _FastMCPClass is not None


def _tool_input_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        ann = str(param.annotation).lower()
        if "bool" in ann:
            ptype = "boolean"
        elif "int" in ann:
            ptype = "integer"
        elif "sequence" in ann or "list" in ann:
            ptype = "array"
        elif "dict" in ann:
            ptype = "object"
        else:
            ptype = "string"
        entry: dict[str, Any] = {"type": ptype}
        if param.default is not inspect.Parameter.empty and param.default is not None:
            entry["default"] = (
                list(param.default) if isinstance(param.default, tuple) else param.default
            )
        else:
            if param.default is inspect.Parameter.empty:
                required.append(name)
        props[name] = entry
    return {"type": "object", "properties": props, "required": required}


@dataclass
class FallbackMCPServer:
    """Zero-dependency JSON-RPC 2.0 stdio MCP server used when optional mcp/fastmcp extras are absent."""

    name: str = "pixelcritic"
    version: str = "2.0.1"
    is_fallback: bool = True
    tools: dict[str, Callable[..., Any]] = field(default_factory=dict)

    def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a tool callable on the fallback server."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[fn.__name__] = fn
            return fn

        return _decorator

    def list_tools(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(self.tools.keys())

    def call_tool(self, name: str, **kwargs: Any) -> Any:
        """Invoke a registered tool directly by name."""
        if name not in self.tools:
            raise KeyError(f"Unknown PixelCritic MCP tool: {name!r}")
        return self.tools[name](**kwargs)

    def handle_jsonrpc(self, req: dict[str, Any]) -> tuple[bool, Any, dict[str, Any] | None]:
        """Handle a single MCP JSON-RPC 2.0 message."""
        method = req.get("method")
        rid = req.get("id")
        params = req.get("params") or {}

        if method == "initialize":
            return (
                True,
                {
                    "protocolVersion": str(params.get("protocolVersion") or "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                },
                None,
            )
        if method in ("notifications/initialized", "notifications/cancelled"):
            return (False, None, None)
        if method == "ping":
            return (True, {}, None)
        if method == "tools/list":
            tool_specs = [
                {
                    "name": tname,
                    "description": (fn.__doc__ or "").strip(),
                    "inputSchema": _tool_input_schema(fn),
                }
                for tname, fn in self.tools.items()
            ]
            return (True, {"tools": tool_specs}, None)
        if method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            if tname not in self.tools:
                return (True, None, {"code": -32601, "message": f"Unknown tool: {tname}"})
            try:
                data = self.tools[tname](**targs)
                return (
                    True,
                    {"content": [{"type": "text", "text": json.dumps(data, indent=2, ensure_ascii=False)}]},
                    None,
                )
            except Exception as exc:  # noqa: BLE001
                return (True, None, {"code": -32602, "message": str(exc)})
        if rid is not None:
            return (True, None, {"code": -32601, "message": f"Unknown method: {method}"})
        return (False, None, None)

    def run(self, *_args: Any, **_kwargs: Any) -> None:
        """Serve MCP tools over newline-delimited JSON-RPC 2.0 stdio."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            rid: Any = None
            try:
                req = json.loads(line)
                rid = req.get("id")
                should_reply, result, error = self.handle_jsonrpc(req)
                if should_reply:
                    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid}
                    if error is not None:
                        payload["error"] = error
                    else:
                        payload["result"] = result
                    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
            except Exception as exc:  # noqa: BLE001
                if rid is not None:
                    err_payload = {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32603, "message": f"Internal error: {exc}"},
                    }
                    sys.stdout.write(json.dumps(err_payload, ensure_ascii=False) + "\n")
                    sys.stdout.flush()


def _normalize_ollama_base_url(raw_url: str) -> str:
    base = raw_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    if base.endswith("/chat/completions") or base.endswith("/v1"):
        return base
    return f"{base}/v1"


def _resolve_mcp_backend(
    base_url: str | None,
    model: str | None,
) -> tuple[InferenceBackend | None, bool]:
    resolved_base_url = base_url or os.environ.get("PIXELCRITIC_BASE_URL")
    if resolved_base_url:
        resolved_model = model or os.environ.get("PIXELCRITIC_MODEL") or "pixelcritic-4b"
        return (
            OpenAICompatBackend(
                base_url=resolved_base_url,
                model_id=resolved_model,
                runtime_label="openai-compat",
            ),
            False,
        )
    if model and model.strip().lower() not in ("oracle", "deterministic"):
        ollama_url = _normalize_ollama_base_url(
            os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        )
        return (
            OpenAICompatBackend(
                base_url=ollama_url,
                model_id=model.strip(),
                runtime_label="ollama",
                api_key_env=None,
            ),
            False,
        )
    return None, True


def pixelcritic_audit_url(
    url: str,
    viewports: Sequence[str] = ("desktop", "mobile"),
    mode: str = "FAST",
    verify_fix: bool = True,
    base_url: str | None = None,
    model: str | None = None,
    repo_root: str | None = None,
    baseline_path: str | None = None,
    save_baseline_path: str | None = None,
    include_taste: bool = False,
) -> dict[str, Any]:
    """Audit a live HTTP(S) URL across viewports with optional verified fix, PR baseline diff, and source map."""
    cleaned_url = url.strip()
    if not cleaned_url.lower().startswith(("http://", "https://")):
        raise ValueError(
            f"pixelcritic_audit_url expects an http:// or https:// URL, got {url!r}"
        )
    backend, use_oracle = _resolve_mcp_backend(base_url=base_url, model=model)
    result = audit_target(
        cleaned_url,
        viewports=tuple(viewports),
        mode=mode.strip().upper(),  # type: ignore[arg-type]
        backend=backend,
        use_oracle_fallback=use_oracle,
        verify_fix=bool(verify_fix),
        allow_network=True,
        repo_root=repo_root,
        baseline_path=baseline_path,
        save_baseline_path=save_baseline_path,
        include_taste=bool(include_taste),
    )
    return result.to_dict()


def pixelcritic_audit_html(
    html_path: str,
    viewports: Sequence[str] = ("desktop", "mobile"),
    mode: str = "FAST",
    verify_fix: bool = True,
    annotate_dir: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    repo_root: str | None = None,
    baseline_path: str | None = None,
    save_baseline_path: str | None = None,
    include_taste: bool = False,
) -> dict[str, Any]:
    """Audit a local HTML file across viewports with verified repair, PNG overlays, PR diff, and source map."""
    backend, use_oracle = _resolve_mcp_backend(base_url=base_url, model=model)
    result = audit_target(
        Path(html_path),
        viewports=tuple(viewports),
        mode=mode.strip().upper(),  # type: ignore[arg-type]
        backend=backend,
        use_oracle_fallback=use_oracle,
        verify_fix=bool(verify_fix),
        annotate_dir=annotate_dir,
        allow_network=False,
        repo_root=repo_root,
        baseline_path=baseline_path,
        save_baseline_path=save_baseline_path,
        include_taste=bool(include_taste),
    )
    return result.to_dict()


def pixelcritic_diff_baseline(
    target: str,
    baseline_path: str,
    viewports: Sequence[str] = ("desktop", "mobile"),
    save_baseline: bool = False,
    repo_root: str | None = None,
    include_taste: bool = False,
    verify_fix: bool = False,
) -> dict[str, Any]:
    """Run sub-second deterministic visual QA against a PR baseline, returning only NEW regressions + source map."""
    cleaned = target.strip()
    is_url = cleaned.lower().startswith(("http://", "https://"))
    result = audit_target(
        cleaned if is_url else Path(cleaned),
        viewports=tuple(viewports),
        mode="FAST",
        backend=None,
        use_oracle_fallback=True,
        verify_fix=bool(verify_fix),
        allow_network=is_url,
        repo_root=repo_root,
        baseline_path=None if save_baseline else baseline_path,
        save_baseline_path=baseline_path if save_baseline else None,
        include_taste=bool(include_taste),
    )
    return result.to_dict()


def pixelcritic_verify_css_patch(
    url_or_path: str,
    css_patches: str | dict[str, Any] | Sequence[CSSPatch | dict[str, Any]],
    viewport: str = "desktop",
) -> dict[str, Any]:
    """Verify CSS patches live in Playwright with anti-reward-hacking invariants."""
    return verify_target_css_patches(
        url_or_path,
        css_patches,
        viewport=viewport,
    )


def pixelcritic_prune_dom(
    url_or_path: str,
    viewport: str = "desktop",
    drop_flags: bool = False,
) -> dict[str, Any]:
    """Extract a deterministic <=2KB pruned DOM & computed-style JSON summary."""
    pruned_dict, compact_json = prune_target_dom(
        url_or_path,
        viewport=viewport,
        drop_flags=bool(drop_flags),
    )
    return {
        "target": str(url_or_path),
        "viewport": viewport,
        "bytes": len(compact_json.encode("utf-8")),
        "dom": pruned_dict,
        "dom_json": compact_json,
    }


def pixelcritic_fuzz_app(
    target: str,
    viewports: Sequence[str] = ("desktop", "mobile"),
    vectors: Sequence[str] = ("states", "inputs", "viewports", "chaos", "a11y"),
    seed: int = 42,
    max_states: int = 12,
    max_actions: int = 40,
    max_depth: int = 3,
    time_budget_s: float = 35.0,
    storage_state_path: str | None = None,
    out_dir: str | None = None,
    repo_root: str | None = None,
) -> dict[str, Any]:
    """Explore an app's UI states, stress edge cases, and generate reproducible Playwright tests."""
    from pixelcritic.fuzzer.runner import fuzz_target

    cleaned = target.strip()
    is_url = cleaned.lower().startswith(("http://", "https://"))
    summary = fuzz_target(
        cleaned if is_url else Path(cleaned),
        seed=int(seed),
        viewports=tuple(viewports),
        vectors=tuple(vectors),
        max_states=int(max_states),
        max_actions=int(max_actions),
        max_depth=int(max_depth),
        time_budget_s=float(time_budget_s),
        allow_network=is_url,
        storage_state_path=storage_state_path,
        out_dir=out_dir,
        repo_root=repo_root,
    )
    return summary.to_dict()


_CORE_TOOLS: tuple[Callable[..., Any], ...] = (
    pixelcritic_audit_url,
    pixelcritic_audit_html,
    pixelcritic_diff_baseline,
    pixelcritic_fuzz_app,
    pixelcritic_verify_css_patch,
    pixelcritic_prune_dom,
)


def create_mcp_server(fastmcp_cls: Any | None = None) -> Any:
    """Build a PixelCritic FastMCP server (or zero-crash FallbackMCPServer if extras are absent)."""
    cls = fastmcp_cls if fastmcp_cls is not None else _FastMCPClass
    server = cls("pixelcritic") if cls is not None else FallbackMCPServer(name="pixelcritic")
    for fn in _CORE_TOOLS:
        server.tool()(fn)
    return server


def run_stdio() -> None:
    """Start the PixelCritic MCP server over stdio transport."""
    server = create_mcp_server()
    try:
        server.run(transport="stdio")
    except TypeError:
        server.run()


__all__ = [
    "FallbackMCPServer",
    "HAS_MCP",
    "create_mcp_server",
    "pixelcritic_audit_html",
    "pixelcritic_audit_url",
    "pixelcritic_diff_baseline",
    "pixelcritic_fuzz_app",
    "pixelcritic_prune_dom",
    "pixelcritic_verify_css_patch",
    "run_stdio",
]

if __name__ == "__main__":
    run_stdio()
