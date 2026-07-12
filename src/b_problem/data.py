from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    defect_rate: float
    purchase_cost: float
    inspection_cost: float


@dataclass(frozen=True)
class ProductSpec:
    defect_rate: float
    assembly_cost: float
    inspection_cost: float
    price: float
    exchange_loss: float
    disassembly_cost: float


@dataclass(frozen=True)
class TwoComponentCase:
    case: int
    component1: ComponentSpec
    component2: ComponentSpec
    product: ProductSpec


@dataclass(frozen=True)
class AssemblySpec:
    name: str
    children: tuple[str, ...]
    defect_rate: float
    assembly_cost: float
    inspection_cost: float
    disassembly_cost: float


@dataclass(frozen=True)
class MultiStageSpec:
    components: tuple[ComponentSpec, ...]
    semiproducts: tuple[AssemblySpec, ...]
    final: AssemblySpec
    price: float
    exchange_loss: float


def load_problem_config(path: str | Path) -> dict[str, Any]:
    """读取题目全部参数的统一配置文件。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _component_from_mapping(name: str, raw: dict[str, Any]) -> ComponentSpec:
    return ComponentSpec(
        name=name,
        defect_rate=float(raw["defect_rate"]),
        purchase_cost=float(raw["purchase_cost"]),
        inspection_cost=float(raw["inspection_cost"]),
    )


def two_component_cases(config: dict[str, Any]) -> list[TwoComponentCase]:
    cases: list[TwoComponentCase] = []
    for raw in config["problem2_cases"]:
        product = raw["product"]
        cases.append(
            TwoComponentCase(
                case=int(raw["case"]),
                component1=_component_from_mapping("C1", raw["component1"]),
                component2=_component_from_mapping("C2", raw["component2"]),
                product=ProductSpec(**{key: float(value) for key, value in product.items()}),
            )
        )
    return cases


def multistage_spec(config: dict[str, Any]) -> MultiStageSpec:
    raw = config["problem3"]
    components = tuple(
        ComponentSpec(
            name=item["name"],
            defect_rate=float(item["defect_rate"]),
            purchase_cost=float(item["purchase_cost"]),
            inspection_cost=float(item["inspection_cost"]),
        )
        for item in raw["components"]
    )
    semiproducts = tuple(
        AssemblySpec(
            name=item["name"],
            children=tuple(item["children"]),
            defect_rate=float(item["defect_rate"]),
            assembly_cost=float(item["assembly_cost"]),
            inspection_cost=float(item["inspection_cost"]),
            disassembly_cost=float(item["disassembly_cost"]),
        )
        for item in raw["semiproducts"]
    )
    final_raw = raw["final"]
    final = AssemblySpec(
        name=final_raw["name"],
        children=tuple(final_raw["children"]),
        defect_rate=float(final_raw["defect_rate"]),
        assembly_cost=float(final_raw["assembly_cost"]),
        inspection_cost=float(final_raw["inspection_cost"]),
        disassembly_cost=float(final_raw["disassembly_cost"]),
    )
    return MultiStageSpec(
        components=components,
        semiproducts=semiproducts,
        final=final,
        price=float(final_raw["price"]),
        exchange_loss=float(final_raw["exchange_loss"]),
    )
