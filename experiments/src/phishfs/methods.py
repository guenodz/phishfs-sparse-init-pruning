"""Method ids: grammar, canonical form and display names.

An id is ``<base>`` or ``<base>@r<rho>_s<s>`` or ``<base>@r<rho>``; rho and s always carry
exactly two decimals in the canonical form (``so_e@r0.10_s0.25``). The set of bases is static
(it does not import the optimizer registry), so ids can be validated without importing the
experiment stack.

Parameter rules, enforced by ``parse_method`` / ``format_method`` (violations raise ValueError):
``<core>_e``, ``<core>_e23``, ``ga_e``, ``bpso_e23`` and ``bgwo_e23`` need both rho and s; ``<core>_e12`` and ``<core>_e2``
need rho only; every other base takes no parameters. (``_e2`` / ``_e23``: Amendment A, the
variants without E1.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CORES = ("dbo", "so", "wo")

PHASE1_BASES = ("abhho", "bhho", "bhho_xi", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr",
                "all")
PHASE2_BASES = tuple(f"{c}_{v}" for v in ("plain", "e", "e1", "e12", "e2", "e23")
                     for c in CORES) + ("ga_e",)
# Phase 3: E2' + E3' on the phase-1 optimizers.
PHASE3_BASES = ("bpso_e23", "bgwo_e23")
BASES = frozenset(PHASE1_BASES + PHASE2_BASES + PHASE3_BASES)

_NEEDS_RHO_AND_S = frozenset([f"{c}_{v}" for c in CORES for v in ("e", "e23")]
                             + ["ga_e", *PHASE3_BASES])
_NEEDS_RHO_ONLY = frozenset(f"{c}_{v}" for c in CORES for v in ("e12", "e2"))

PHASE1_NAMES = {"abhho": "ABHHO", "bhho": "BHHO", "ga": "GA", "bpso": "BPSO", "bgwo": "BGWO",
                "bwoa": "BWOA", "bssa": "BSSA", "mi": "MI", "l1lr": "L1-LR", "all": "All",
                "bhho_xi": "BHHO+ξ"}

# base, then an optional "@r<rho>" with an optional "_s<s>"; at most two decimals per value.
_ID = re.compile(r"([a-z0-9_]+)(?:@r(\d+(?:\.\d{1,2})?)(?:_s(\d+(?:\.\d{1,2})?))?)?")


@dataclass(frozen=True)
class MethodSpec:
    base: str
    rho: float | None = None
    s: float | None = None


def _check(spec: MethodSpec) -> None:
    if spec.base not in BASES:
        raise ValueError(f"unknown method base {spec.base!r}")
    if spec.base in _NEEDS_RHO_AND_S:
        want = (True, True)
    elif spec.base in _NEEDS_RHO_ONLY:
        want = (True, False)
    else:
        want = (False, False)
    have = (spec.rho is not None, spec.s is not None)
    if have != want:
        names = ["rho" if want[0] else None, "s" if want[1] else None]
        need = " and ".join(n for n in names if n) or "no parameters"
        raise ValueError(f"method base {spec.base!r} takes {need}, got rho={spec.rho}, s={spec.s}")


def parse_method(mid: str) -> MethodSpec:
    """Parse a method id (any value with at most two decimals); ValueError if invalid."""
    m = _ID.fullmatch(mid) if isinstance(mid, str) else None
    if m is None:
        raise ValueError(f"invalid method id {mid!r}")
    base, rho, s = m.groups()
    spec = MethodSpec(base, None if rho is None else float(rho), None if s is None else float(s))
    _check(spec)
    return spec


def format_method(spec: MethodSpec) -> str:
    """The canonical id: ρ and s with two decimals."""
    _check(spec)
    if spec.rho is None:
        return spec.base
    if spec.s is None:
        return f"{spec.base}@r{spec.rho:.2f}"
    return f"{spec.base}@r{spec.rho:.2f}_s{spec.s:.2f}"


def canonical(mid: str) -> str:
    return format_method(parse_method(mid))


def is_canonical(mid: str) -> bool:
    try:
        return canonical(mid) == mid
    except ValueError:
        return False


def method_label(mid: str, reference: str | None = None, tex: bool = False) -> str:
    """Display name. Phase-1 ids keep their usual names; ``<core>_plain`` is "B<CORE>" and
    ``<core>_e1`` is "<CORE>-E1". Every id with parameters shows them, so distinct ids never
    share a label: "SO-E (ρ=0.25, s=0.10)", "SO-E23 (ρ=0.25, s=0.10)", "WO-E12 (ρ=0.25)",
    "WO-E2 (ρ=0.25)", "GA-E (ρ=0.25, s=0.10)" -- except the reference method itself, which is
    "Proposed (<NAME>)", e.g. "Proposed (SO-E)" / "Proposed (SO-E23)".
    ``tex=True`` writes ρ, s and ξ as LaTeX math.
    """
    spec = parse_method(mid)
    base = spec.base
    core, _, variant = base.partition("_")
    if base in PHASE1_NAMES:
        return r"BHHO+$\xi$" if tex and base == "bhho_xi" else PHASE1_NAMES[base]
    if variant == "plain":
        return f"B{core.upper()}"
    name = f"{core.upper()}-{variant.upper()}"  # SO-E, SO-E1, SO-E12, SO-E2, SO-E23, GA-E
    if spec.rho is None:
        return name  # e1
    if reference is not None and canonical(reference) == format_method(spec):
        return f"Proposed ({name})"
    rho, s = ("$\\rho$", "$s$") if tex else ("ρ", "s")
    params = f"{rho}={spec.rho:.2f}" + ("" if spec.s is None else f", {s}={spec.s:.2f}")
    return f"{name} ({params})"
