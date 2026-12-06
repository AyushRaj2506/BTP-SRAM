"""
tests/test_dataset_generator.py -- Unit tests for dataset generator functions.
"""

from pathlib import Path
import pytest

from generate_dataset import (
    format_temp_str,
    format_vdd_str,
    build_sample_id,
    get_default_fault_specs,
)


def test_format_temp_str():
    assert format_temp_str(27.0) == "27C"
    assert format_temp_str(-40.0) == "M40C"
    assert format_temp_str(0.0) == "0C"
    assert format_temp_str(125.0) == "125C"


def test_format_vdd_str():
    assert format_vdd_str(1.0) == "1P0V"
    assert format_vdd_str(0.9) == "0P9V"
    assert format_vdd_str(1.1) == "1P1V"


def test_build_sample_id_healthy():
    sid = build_sample_id(0, "none", 0, 27.0, 1.0, 1)
    assert sid == "SRAM_TT_F0_S0_27C_1P0V_0001"


def test_build_sample_id_faulty():
    sid = build_sample_id(1, "M5", 3, -40.0, 0.9, 42)
    assert sid == "SRAM_TT_F1_M5_S3_M40C_0P9V_0042"

    sid2 = build_sample_id(2, "Q_Qb", 1, 125.0, 1.1, 105)
    assert sid2 == "SRAM_TT_F2_Q_Qb_S1_125C_1P1V_0105"


def test_fault_specs_taxonomy():
    specs = get_default_fault_specs()
    classes = {s["fault_class"] for s in specs}
    assert classes == {0, 1, 2, 3, 4}

    # Healthy spec
    healthy = [s for s in specs if s["fault_class"] == 0]
    assert len(healthy) == 1

    # Class 1 (Open): M5 and M6 both present
    opens = [s for s in specs if s["fault_class"] == 1]
    targets = {s["target"] for s in opens}
    assert targets == {"M5", "M6"}

    # Class 2 (Bridge)
    bridges = [s for s in specs if s["fault_class"] == 2]
    assert len(bridges) == 5

    # Class 3 and 4 (Vth drift)
    vth_sp = [s for s in specs if s["fault_class"] == 3]
    vth_ac = [s for s in specs if s["fault_class"] == 4]
    assert len(vth_sp) == 6
    assert len(vth_ac) == 6


def test_dataset_output_paths_guards_and_pilot_isolation(tmp_path):
    import generate_dataset as gd

    protected = [
        gd.MASTER_CSV,
        gd.MASTER_CSV.with_stem("sram_fault_dataset_indist"),
        gd.MASTER_CSV.with_stem("sram_fault_dataset_ood"),
        gd.DATA_DIR / "sram_fault_dataset_45corner_analytical_archive.csv",
        gd.PROJECT_ROOT / "reports" / "final_results" / "indiacom_table3_loco_benchmark.csv",
        gd.PROJECT_ROOT / "reports" / "final_results" / "table3_loco_benchmark.csv",
        gd.PROJECT_ROOT / "INDIACom-2027" / "custom.csv",
        gd.PROJECT_ROOT / "Overleaf_Upload_Package" / "custom.csv",
    ]
    for target in protected:
        with pytest.raises(ValueError):
            gd.dataset_output_paths(str(target), scope="full", overwrite_master=False)

    pilot_out = gd.dataset_output_paths(None, scope="pilot", overwrite_master=False)
    assert pilot_out[0].parent == (gd.DATA_DIR / "pilot_batch").resolve()

    custom = gd.dataset_output_paths(str(tmp_path / "custom.csv"), scope="full", overwrite_master=False)
    assert custom[0] == (tmp_path / "custom.csv").resolve()
    assert custom[1] == (tmp_path / "custom_indist.csv").resolve()
    assert custom[2] == (tmp_path / "custom_ood.csv").resolve()


def test_simulate_reference_cells_prune_raw_flag(tmp_path, monkeypatch):
    import pandas as pd
    import generate_dataset as gd

    def fake_run_batch(net_paths, raw_dir, log_dir, flags_csv, max_workers=8):
        rows = []
        Path(raw_dir).mkdir(parents=True, exist_ok=True)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        Path(flags_csv).parent.mkdir(parents=True, exist_ok=True)
        for net in net_paths:
            stem = Path(net).stem
            raw_p = Path(raw_dir) / f"{stem}.raw"
            log_p = Path(log_dir) / f"{stem}.log"
            raw_p.write_bytes(b"RAW")
            log_p.write_text("Total elapsed time: 0.01", encoding="utf-8")
            rows.append({"net_path": net, "raw_path": str(raw_p), "log_path": str(log_p), "converged": 1})
        return pd.DataFrame(rows)

    monkeypatch.setattr(gd, "run_batch", fake_run_batch)
    monkeypatch.setattr(gd, "extract_hold_features", lambda *a, **k: {"i_ddq_uA": 1.0})
    monkeypatch.setattr(gd, "extract_write_features", lambda *a, **k: {"t_write_ps": 100.0})
    monkeypatch.setattr(gd, "extract_read_features", lambda *a, **k: {"dv_bl_strobe_mV": 120.0})
    monkeypatch.setattr(
        gd,
        "extract_snm_features",
        lambda *a, mode="hold", **k: {"hold_snm_v": 0.4} if mode == "hold" else {"read_snm_v": 0.25},
    )

    gd.simulate_reference_cells([(1.0, 27)], tmp_path / "keep", prune_raw=False, flags_dir=tmp_path / "f1")
    gd.simulate_reference_cells([(1.0, 27)], tmp_path / "prune", prune_raw=True, flags_dir=tmp_path / "f2")

    assert len(list((tmp_path / "keep" / "ref_raw").glob("*.raw"))) == 7
    assert len(list((tmp_path / "prune" / "ref_raw").glob("*.raw"))) == 0
