"""
notebook_ui.py (v0.2.0) — Hardened Offline ipywidgets Audit UI for Colab & Kaggle.

Fixes B2, M1, M5, M6:
  - Explicitly stamps EXPLORATION SANDBOX vs SINGLE-SHOT LOCKED status + SYNTHETIC DEMO warning.
  - Auto-estimates one-way ANOVA ICC from entity clusters on cal (M5).
  - Displays raw -> effective n (%) in the status banner and Stage 1 table (M1).
  - Disables ALL protocol controls (hypotheses, mode, ICC, columns, Lock button) immediately
    after Lock Splits executes so post-hoc p-hacking is blocked in-session (B2).
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional
import pandas as pd

from . import asplit_gate as AG
from . import ml_claim_runner as MCR
from . import ml_pair as MP
from . import rclaim_ml as RC


def launch_ui(
    default_csv: Optional[str | Path] = None,
    out_dir: str = "audit_outputs",
    ledger_path: Optional[str | Path] = None,
):
    try:
        import ipywidgets as W
        from IPython.display import display, clear_output
    except ImportError as exc:
        raise ImportError("Install ipywidgets to use the notebook UI: pip install ipywidgets") from exc

    state = {
        "df": None,
        "ledger": MCR.SplitLedger(ledger_path=ledger_path),
        "data_label": "USER_UPLOAD",
        "locked": False,
        "icc_est": 0.0,
    }

    title = W.HTML(
        "<div style='border:2px solid #b45309;padding:8px 12px;background:#fffbeb;margin-bottom:8px;'>"
        "<h3 style='margin:0 0 4px 0;'>ASPLIT + CLAIM + RCLAIM — ML Hypothesis Gate (v0.2.0)</h3>"
        "<p style='margin:0;color:#78350f;'><b>EXPLORATION SANDBOX NOTICE:</b> Interactive controls are for pre-lock planning only. "
        "Once <b>Lock Splits</b> runs, all protocol knobs (<i>m, mode, ICC, hypotheses</i>) freeze permanently for this ledger. "
        "For camera-ready confirmation, run scripted pre-registration via <code>ml_claim_runner.run_ml_claim_audit()</code>.</p>"
        "</div>"
    )

    upload = W.FileUpload(accept=".csv", multiple=False, description="Upload CSV")
    btn_sample = W.Button(description="Load SYNTHETIC Demo CSV", button_style="info")
    status_box = W.HTML("<i>Upload a pre-split CSV (split column: cal/test/ood) or click Load SYNTHETIC Demo CSV.</i>")

    split_col = W.Dropdown(description="split col:")
    id_col = W.Dropdown(description="id col:")
    y_col = W.Dropdown(description="y_true col:")
    base_col = W.Dropdown(description="baseline col:")
    time_col = W.Dropdown(description="time col:")
    entity_col = W.Dropdown(description="entity col:")
    hyp_select = W.SelectMultiple(description="Hypotheses:", layout=W.Layout(width="420px", height="110px"))
    task_dd = W.Dropdown(options=["classification", "regression"], value="classification", description="Task:")
    mode_dd = W.Dropdown(
        options=[
            ("Frozen v2.6.2 Strict (alpha/m — DEFAULT SAFE)", "strict_v262"),
            ("Experimental Conjunctive (sqrt(alpha/m) — rho=0.5 FWER risk)", "conjunctive"),
        ],
        value="strict_v262",
        description="Gate mode:",
        layout=W.Layout(width="460px"),
    )
    icc_slider = W.FloatSlider(value=0.0, min=0.0, max=0.9, step=0.05, description="Cluster ICC:")
    icc_note = W.HTML("<small>Auto-estimated ICC: 0.00</small>")

    btn_plan = W.Button(
        description="1. Outcome-Blind Pre-Lock Power Gate",
        button_style="warning",
        layout=W.Layout(width="320px"),
    )
    btn_lock = W.Button(
        description="2. Freeze Protocol, Lock Splits & Run",
        button_style="success",
        disabled=True,
        layout=W.Layout(width="300px"),
    )

    out_plan = W.Output()
    out_lock = W.Output()

    all_controls = [
        upload, btn_sample, split_col, id_col, y_col, base_col,
        time_col, entity_col, hyp_select, task_dd, mode_dd, icc_slider, btn_plan, btn_lock,
    ]

    def _freeze_controls():
        state["locked"] = True
        for ctrl in all_controls:
            ctrl.disabled = True

    def _estimate_icc_now():
        df = state["df"]
        if df is None or entity_col.value == "(none)" or entity_col.value not in df.columns:
            state["icc_est"] = 0.0
            icc_slider.value = 0.0
            icc_note.value = "<small>Auto-estimated ICC: 0.00 (no multi-row entity column)</small>"
            return
        cal = df[df[split_col.value].astype(str).str.lower().str.strip() == "cal"]
        if len(cal) > 0 and cal[entity_col.value].nunique() < len(cal) and base_col.value in cal.columns:
            est = round(MP.estimate_cluster_icc(cal[base_col.value].values, cal[entity_col.value].values), 2)
        else:
            est = 0.0
        state["icc_est"] = est
        icc_slider.value = est
        icc_note.value = f"<small>Auto-estimated ICC on cal entities: <b>{est:.2f}</b> (override logged in receipt)</small>"

    def _populate_columns(df: pd.DataFrame, data_label: str):
        state["data_label"] = data_label
        cols = list(df.columns)
        opt_none = ["(none)"] + cols
        for dd, guess in [
            (split_col, "split"),
            (id_col, "row_id"),
            (y_col, "y_true"),
            (base_col, "baseline"),
        ]:
            dd.options = cols
            dd.value = guess if guess in cols else cols[0]

        for dd, guess in [(time_col, "time"), (entity_col, "entity")]:
            dd.options = opt_none
            dd.value = guess if guess in cols else "(none)"

        reserved = {split_col.value, id_col.value, y_col.value, base_col.value, time_col.value, entity_col.value}
        cand = [c for c in cols if c not in reserved]
        hyp_select.options = cols
        hyp_select.value = tuple(cand[:6]) if cand else (cols[-1],)
        btn_lock.disabled = True
        _estimate_icc_now()

        counts = df[split_col.value].astype(str).str.lower().str.strip().value_counts().to_dict()
        tag = "<span style='color:#b91c1c;font-weight:bold;'>[SYNTHETIC DEMO DATA]</span> " if "SYNTHETIC" in data_label else ""
        status_box.value = (
            f"{tag}<b>Loaded {len(df):,} raw rows</b> | raw split counts: {counts} "
            f"(run Step 1 to inspect effective discordant <code>n_eff</code>)."
        )

    def _on_upload(change):
        if not upload.value or state["locked"]:
            return
        item = upload.value[0] if isinstance(upload.value, (list, tuple)) else next(iter(upload.value.values()))
        df = pd.read_csv(io.BytesIO(item["content"]))
        state["df"] = df
        _populate_columns(df, "USER_UPLOAD_PRE_SPLIT_CSV")

    def _on_sample(_):
        if state["locked"]:
            return
        if default_csv and Path(default_csv).exists():
            df = pd.read_csv(default_csv)
            state["df"] = df
            _populate_columns(df, "SYNTHETIC_DEMO_FIXTURE")
        else:
            status_box.value = "<span style='color:red;'>Sample CSV not found. Please upload a CSV.</span>"

    def _get_splits():
        df = state["df"]
        s = df[split_col.value].astype(str).str.lower().str.strip()
        splits = {
            "cal": df[s == "cal"].reset_index(drop=True),
            "test": df[s == "test"].reset_index(drop=True),
        }
        ood = df[s == "ood"].reset_index(drop=True)
        if len(ood) > 0:
            splits["ood"] = ood
        return splits

    def _on_plan(_):
        with out_plan:
            clear_output()
            if state["df"] is None or not hyp_select.value:
                print("Load data and select at least one hypothesis column first.")
                return
            splits = _get_splits()
            hyps = {c: c for c in hyp_select.value}
            t_c = None if time_col.value == "(none)" else time_col.value
            e_c = None if entity_col.value == "(none)" else entity_col.value
            plans = AG.plan_hypotheses(
                splits=splits, hypotheses=hyps, baseline_col=base_col.value,
                y_col=y_col.value, task=task_dd.value, requested_mode=mode_dd.value,
                time_col=t_c, entity_col=e_c, icc=icc_slider.value,
            )
            plan_df = pd.DataFrame([vars(p) for p in plans])
            m_eff = int(plans[0].m_eff_family)
            min_eff = min(p.n_eff_cal for p in plans)
            max_eff = max(p.n_eff_cal for p in plans)
            n_raw_cal = plans[0].n_raw_cal
            status_box.value = (
                f"<b>{state['data_label']}</b> | cal: {n_raw_cal} raw -> {min_eff}..{max_eff} eff "
                f"({100.0 * min_eff / max(n_raw_cal, 1):.1f}%..{100.0 * max_eff / max(n_raw_cal, 1):.1f}%) | "
                f"surviving m_eff = {m_eff}/{len(plans)}"
            )
            btn_lock.disabled = (m_eff == 0)
            print("Stage 1 — Outcome-Blind Pre-Lock Power Gate (cal/test/ood y_true NOT accessed):")
            display(plan_df[[
                "hypothesis_id", "pattern_tse", "route", "mode_allowed",
                "n_raw_cal", "n_eff_cal", "cal_eff_pct", "proj_n_eff_test", "proj_n_eff_ood",
                "m_eff_family", "mde_id_80", "reason",
            ]])
            if m_eff == 0:
                print("ABORTED PRE-LOCK: 0 hypotheses pass power floor. SplitLedger NOT burned.")

    def _on_lock(_):
        with out_lock:
            clear_output()
            if state["df"] is None or state["locked"]:
                return
            splits = _get_splits()
            hyps = {c: c for c in hyp_select.value}
            t_c = None if time_col.value == "(none)" else time_col.value
            e_c = None if entity_col.value == "(none)" else entity_col.value
            try:
                verdicts_df, receipt = MCR.run_ml_claim_audit(
                    splits=splits, hypotheses=hyps, id_col=id_col.value,
                    y_col=y_col.value, baseline_col=base_col.value,
                    ledger=state["ledger"], task=task_dd.value,
                    requested_mode=mode_dd.value, time_col=t_c, entity_col=e_c,
                    icc=icc_slider.value, data_label=state["data_label"],
                )
            except ValueError as err:
                print(f"BLOCKED BY SPLIT LEDGER: {err}")
                return

            if receipt.get("ledger_locked"):
                _freeze_controls()

            rclaim_df = RC.diagnose_family(verdicts_df, m_eff=receipt.get("m_eff"))
            paths = MCR.export_audit_card(verdicts_df, receipt, out_dir=out_dir, rclaim_df=rclaim_df)
            print("PROTOCOL FROZEN & LOCKED — Interactive controls disabled to preserve P1/P5.")
            print("Split Ledger Receipt:", receipt)
            print("\nStage 2 — CLAIM Lock Arm Verdicts (Hand-Checkable):")
            display(verdicts_df)
            print("\nStage 3 — RCLAIM Lantern Arm Diagnostics (claim_emitted is strictly False):")
            display(rclaim_df)
            print("\nExported Audit Card:", paths)

    upload.observe(_on_upload, names="value")
    entity_col.observe(lambda _: _estimate_icc_now(), names="value")
    btn_sample.on_click(_on_sample)
    btn_plan.on_click(_on_plan)
    btn_lock.on_click(_on_lock)

    controls = W.VBox([
        title,
        W.HBox([upload, btn_sample]),
        status_box,
        W.HBox([W.VBox([split_col, id_col, y_col, base_col]), W.VBox([time_col, entity_col, task_dd, icc_slider, icc_note])]),
        W.HBox([hyp_select, mode_dd]),
        W.HBox([btn_plan, btn_lock]),
        out_plan,
        out_lock,
    ])
    display(controls)
