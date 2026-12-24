"""Router: chọn model/prompt/dpi/input_mode cho từng trang dựa trên routing.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .classify import PageInfo


@dataclass
class Route:
    name: str
    model: str
    prompt: str
    dpi: int
    input_mode: str  # image | image+text


def _match(match: dict[str, Any], page: PageInfo) -> bool:
    if not match:
        return True
    for key, expected in match.items():
        if key == "source_type":
            allowed = expected if isinstance(expected, list) else [expected]
            if page.source_type not in allowed:
                return False
        elif key == "has_table_hint":
            if bool(expected) != bool(page.has_table_hint):
                return False
        else:
            raise KeyError(f"Điều kiện match không hỗ trợ: {key}")
    return True


class Router:
    def __init__(self, routing_config: dict[str, Any]):
        routes = routing_config.get("routes") or []
        if not routes:
            raise ValueError("routing.yaml phải có ít nhất một route")
        self.routes: list[tuple[dict, Route]] = []
        for r in routes:
            route = Route(
                name=r.get("name", "unnamed"),
                model=r["model"],
                prompt=r["prompt"],
                dpi=int(r.get("dpi", 200)),
                input_mode=r.get("input_mode", "image"),
            )
            self.routes.append((r.get("match") or {}, route))

    def route(
        self,
        page: PageInfo,
        *,
        model_override: str | None = None,
        prompt_override: str | None = None,
        dpi_override: int | None = None,
        input_mode_override: str | None = None,
    ) -> Route:
        chosen: Route | None = None
        for match, route in self.routes:
            if _match(match, page):
                chosen = Route(**route.__dict__)
                break
        if chosen is None:
            # Không khớp route nào: dùng route cuối làm fallback
            chosen = Route(**self.routes[-1][1].__dict__)
        if model_override:
            chosen.model = model_override
        if prompt_override:
            chosen.prompt = prompt_override
        if dpi_override:
            chosen.dpi = int(dpi_override)
        if input_mode_override:
            chosen.input_mode = input_mode_override
        return chosen
