"""Method ids: grammar, canonical form, labels, config validation, configurable job lists."""
from collections import Counter
from pathlib import Path

import pytest
import yaml

from phishfs.analysis import common
from phishfs.config import DEFAULTS, load_config
from phishfs.methods import MethodSpec, format_method, method_label, parse_method
from phishfs.run import build_jobs, result_path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PHASE1 = ["abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr", "all"]


def test_method_id_canonical_roundtrip():
    assert format_method(parse_method("so_e@r0.1_s0.25")) == "so_e@r0.10_s0.25"
    assert parse_method("ga") == MethodSpec("ga", None, None)
    assert parse_method("so_e@r0.25_s0.10") == MethodSpec("so_e", 0.25, 0.10)
    assert parse_method("wo_e12@r0.1") == MethodSpec("wo_e12", 0.1, None)
    assert format_method(parse_method("wo_e12@r0.1")) == "wo_e12@r0.10"
    for mid in ["dbo_plain", "so_e1", "wo_e@r0.25_s0.25", "ga_e@r0.10_s0.10", "bhho_xi"]:
        assert format_method(parse_method(mid)) == mid


def test_unknown_base_rejected():
    for bad in ["nope", "so", "so_x@r0.10_s0.10", "", "ABHHO", "dbo_e3", "ga_e2"]:
        with pytest.raises(ValueError):
            parse_method(bad)


@pytest.mark.parametrize("bad", [
    "so_e", "so_e@r0.25", "so_e@s0.10", "ga_e@r0.25",          # _e and ga_e need rho and s
    "so_e12", "so_e12@r0.25_s0.10",                            # _e12 needs rho only
    "so_e2", "so_e2@r0.25_s0.10",                              # _e2 needs rho only
    "so_e23", "so_e23@r0.25",                                  # _e23 needs rho and s
    "abhho@r0.25", "ga@r0.10_s0.10", "so_plain@r0.25", "so_e1@r0.25_s0.10",  # no parameters
    "so_e@r0.25_s0.10_x", "so_e@r_s0.10", "so_e@r0.255_s0.10", "so_e@r-0.25_s0.10",
    "so_e@r0.25_s0.10 ",
])
def test_parameter_rules_violations_rejected(bad):
    with pytest.raises(ValueError):
        parse_method(bad)


def test_format_rejects_invalid_spec():
    with pytest.raises(ValueError):
        format_method(MethodSpec("so_e", 0.25, None))
    with pytest.raises(ValueError):
        format_method(MethodSpec("abhho", 0.25, None))


def test_method_labels():
    assert method_label("so_e@r0.25_s0.10", "so_e@r0.25_s0.10") == "Proposed (SO-E)"
    assert method_label("dbo_e@r0.10_s0.10", "dbo_e@r0.10_s0.10") == "Proposed (DBO-E)"
    assert method_label("abhho", "abhho") == "ABHHO"  # phase-1 reference keeps its name
    assert method_label("abhho", None) == "ABHHO"
    assert [method_label(f"{c}_plain", None) for c in ("dbo", "so", "wo")] == [
        "BDBO", "BSO", "BWO"]
    assert method_label("so_e1", None) == "SO-E1"
    assert method_label("wo_e12@r0.25", None) == "WO-E12 (ρ=0.25)"
    assert method_label("ga_e@r0.25_s0.10", None) == "GA-E (ρ=0.25, s=0.10)"
    assert method_label("ga_e@r0.25_s0.10", None, tex=True) == "GA-E ($\\rho$=0.25, $s$=0.10)"
    assert method_label("so_e@r0.25_s0.10", None) == "SO-E (ρ=0.25, s=0.10)"
    assert method_label("so_e@r0.25_s0.10", "abhho") == "SO-E (ρ=0.25, s=0.10)"
    assert method_label("so_e@r0.1_s0.1", "so_e@r0.10_s0.10") == "Proposed (SO-E)"
    names = ["ABHHO", "BHHO", "GA", "BPSO", "BGWO", "BWOA", "BSSA", "MI", "L1-LR", "All"]
    assert [method_label(m, None) for m in PHASE1] == names
    assert method_label("bhho_xi", None) == "BHHO+ξ"


def test_grammar_e2_e23():
    assert parse_method("so_e23@r0.25_s0.10") == MethodSpec("so_e23", 0.25, 0.10)
    with pytest.raises(ValueError):
        parse_method("so_e2@r0.25_s0.10")
    for c in ("dbo", "so", "wo"):
        assert format_method(parse_method(f"{c}_e2@r0.1")) == f"{c}_e2@r0.10"
        assert format_method(parse_method(f"{c}_e23@r0.1_s0.25")) == f"{c}_e23@r0.10_s0.25"
    assert method_label("wo_e2@r0.25", None) == "WO-E2 (ρ=0.25)"
    assert method_label("wo_e2@r0.25", None, tex=True) == "WO-E2 ($\\rho$=0.25)"
    assert method_label("so_e23@r0.25_s0.10", None) == "SO-E23 (ρ=0.25, s=0.10)"
    assert method_label("so_e23@r0.25_s0.10", "so_e23@r0.25_s0.10") == "Proposed (SO-E23)"


def test_parameterised_labels_are_distinct():
    ids = [f"{c}_{v}@r{r}" for c in ("dbo", "so", "wo") for v in ("e12", "e2")
           for r in ("0.10", "0.25")]
    ids += [f"{b}@r{r}_s{s}" for b in ("so_e", "so_e23", "ga_e") for r in ("0.10", "0.25")
            for s in ("0.10", "0.25")]
    for tex in (False, True):
        labels = [method_label(m, "wo_e@r0.10_s0.10", tex=tex) for m in ids]
        assert len(set(labels)) == len(ids)


def test_fallback_styles_are_deterministic_and_known_styles_unchanged():
    s = common.method_style("so_e@r0.25_s0.10")
    assert s == common.method_style("so_e@r0.25_s0.10")
    assert s[0] in common.OKABE_ITO and s[1] and s[2] is not None
    assert common.method_style("abhho") == common.STYLE["abhho"]


def test_defaults_list_phase1_methods():
    assert DEFAULTS["main_methods"] == PHASE1 and DEFAULTS["reference_method"] == "abhho"
    c = load_config(CONFIGS / "full.yaml")
    assert c["main_methods"] == PHASE1 and c["reference_method"] == "abhho"


def _cfg(tmp_path, **kw):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(kw))
    return load_config(p)


def test_config_validation(tmp_path):
    assert _cfg(tmp_path, reference_method=None)["reference_method"] is None
    c = _cfg(tmp_path, main_methods=["ga", "so_e@r0.25_s0.10"],
             reference_method="so_e@r0.25_s0.10")
    assert c["main_methods"] == ["ga", "so_e@r0.25_s0.10"]
    with pytest.raises(ValueError):  # reference not in main_methods
        _cfg(tmp_path, main_methods=["ga", "bhho"], reference_method="abhho")
    with pytest.raises(ValueError):  # id does not parse
        _cfg(tmp_path, main_methods=["ga", "so_e"], reference_method=None)
    with pytest.raises(ValueError):
        _cfg(tmp_path, main_methods=["ga", "nope"], reference_method="ga")
    with pytest.raises(ValueError):  # non-canonical id would split results across paths
        _cfg(tmp_path, main_methods=["ga", "so_e@r0.1_s0.25"], reference_method="ga")


def test_build_jobs_uses_config_lists(tmp_path):
    cfg = _cfg(tmp_path, main_methods=["ga", "so_e@r0.25_s0.10"], reference_method="ga",
               datasets=["tan2018", "uci_phish"], runs=3, ablation_methods=[], sweep_runs=0)
    jobs = build_jobs(cfg)
    assert Counter(j.block for j in jobs) == {"main": 12}
    assert {j.method for j in jobs} == {"ga", "so_e@r0.25_s0.10"}


def test_result_path_uses_canonical_id(tmp_path):
    jobs = build_jobs(_cfg(tmp_path, main_methods=["so_e@r0.25_s0.10"],
                           reference_method=None, datasets=["tan2018"], runs=1,
                           ablation_methods=[], sweep_runs=0))
    assert "so_e@r0.25_s0.10" in str(result_path(tmp_path, jobs[0]))
