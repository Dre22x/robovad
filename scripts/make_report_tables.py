"""Generate all LaTeX tables for final_report/tables/ directly from saved JSON metrics.

Run from the repo root: python scripts/make_report_tables.py
"""
import json
from pathlib import Path

OUT_DIR = Path("final_report/tables")
TEST_DIR = Path("runs/2026-11-29_test_run")
BREAKDOWN_DIR = Path("runs/2026-11-29_test_breakdown")
PROXY_DIR = Path("runs/2026-11-26_finalist_comparisons")
TUNING_PATH = Path("runs/2026-11-29_video_tuning/metrics.json")
ERROR_PATH = Path("runs/2026-12-01_test_error_analysis/summary.json")
DEVICE_PATH = Path("runs/2026-12-01_feature_device_check/metrics.json")

POPULATIONS = ("in_domain", "cross_anomaly", "cross_task", "cross_task+anomaly")

MODEL_LABELS = [
    ("joint transformer state", "Joint Transformer (state)"),
    ("joint transformer state_action", "Joint Transformer (s+c)"),
    ("video transformer raw", "Video Transformer (raw)"),
    ("video transformer raw_diff", "Video Transformer (raw+diff)"),
    ("forecast state h10", "Joint Forecaster (state, $h{=}10$)"),
    ("forecast state h30", "Joint Forecaster (state, $h{=}30$)"),
    ("forecast state_action h10", "Joint Forecaster (s+c, $h{=}10$)"),
    ("forecast state_action h30", "Joint Forecaster (s+c, $h{=}30$)"),
    ("forecast video_raw h3", "Video Forecaster (PCA-32, $h{=}3$)"),
    ("forecast video_raw h10", "Video Forecaster (PCA-32, $h{=}10$)"),
    ("fusion F1 (joint transformer state + forecast state_action h30)", "Fusion F1 (Joint state + Forec. s+c, $h{=}30$)"),
    ("fusion F2 (joint transformer state + video transformer raw)", "Fusion F2 (Joint state + Video raw)"),
]

SHORT_MODEL_LABELS = [
    ("joint transformer state", "Joint Tr. (state)"),
    ("joint transformer state_action", "Joint Tr. (s+c)"),
    ("video transformer raw", "Video Tr. (raw)"),
    ("video transformer raw_diff", "Video Tr. (raw+diff)"),
    ("forecast state h10", "Forec. (state, $h{=}10$)"),
    ("forecast state h30", "Forec. (state, $h{=}30$)"),
    ("forecast state_action h10", "Forec. (s+c, $h{=}10$)"),
    ("forecast state_action h30", "Forec. (s+c, $h{=}30$)"),
    ("forecast video_raw h3", "Video Forec. ($h{=}3$)"),
    ("forecast video_raw h10", "Video Forec. ($h{=}10$)"),
    ("fusion F1 (joint transformer state + forecast state_action h30)", "Fusion F1"),
    ("fusion F2 (joint transformer state + video transformer raw)", "Fusion F2"),
]

SHORT_REF_LABELS = [
    ("floor", "Time floor ($t$)"),
    ("zero-change h10", "Joint zero-change ($h{=}10$)"),
    ("zero-change h30", "Joint zero-change ($h{=}30$)"),
    ("video zero-change h3", "Video zero-change ($h{=}3$)"),
    ("video zero-change h10", "Video zero-change ($h{=}10$)"),
]

REF_LABELS = [
    ("floor", "Time-in-episode floor ($t$)"),
    ("zero-change h10", "Joint zero-change ($h{=}10$)"),
    ("zero-change h30", "Joint zero-change ($h{=}30$)"),
    ("video zero-change h3", "Video zero-change ($h{=}3$)"),
    ("video zero-change h10", "Video zero-change ($h{=}10$)"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(x: float) -> float:
    return 100.0 * x


def fmt_val(est: dict) -> str:
    return f"{pct(est['auc']):.1f}"


def fmt_ci(est: dict, signed: bool = False) -> str:
    s = "+" if signed else ""
    v, lo, hi = pct(est["auc"]), pct(est["low"]), pct(est["high"])
    return f"{v:{s}.1f} {{\\scriptsize [{lo:{s}.1f}, {hi:{s}.1f}]}}"


FORECAST_ZC = {
    "forecast state h10": "zero-change h10",
    "forecast state h30": "zero-change h30",
    "forecast state_action h10": "zero-change h10",
    "forecast state_action h30": "zero-change h30",
    "forecast video_raw h3": "video zero-change h3",
    "forecast video_raw h10": "video zero-change h10",
}


REF_KEYS = {k for k, _ in REF_LABELS}


def rule1_mark(data: dict, prefix: str, key: str, level: str) -> str:
    """Rule 1 marker: beats time floor (and matched zero-change for forecasters) in paired 95% bootstrap.

    Returns star if every required paired lower bound > 0.5, dagger if all > 0 (borderline <= 0.5), else empty.
    """
    if key in REF_KEYS:
        return ""
    p = f"{prefix}: " if prefix else ""
    req = [data[f"{p}{key} minus floor"][level]]
    if key in FORECAST_ZC:
        req.append(data[f"{p}{key} minus {FORECAST_ZC[key]}"][level])
    lows = [pct(est["low"]) for est in req]
    if all(lo > 0.5 for lo in lows):
        return "$^{\\star}$"
    if all(lo > 0.0 for lo in lows):
        return "$^{\\dagger}$"
    return ""


def sig_any_mark(diff_est: dict) -> str:
    """Marker for two-sided paired difference excluding 0."""
    lo, hi = pct(diff_est["low"]), pct(diff_est["high"])
    if lo > 0.5 or hi < -0.5:
        return "$^{\\star}$"
    if lo > 0.0 or hi < 0.0:
        return "$^{\\dagger}$"
    return ""


def make_test_main() -> str:
    data = {p: load_json(TEST_DIR / f"metrics_{p}.json") for p in POPULATIONS}
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Sealed test-set frame-level micro AUC / failure-episodes micro AUC ($\times 100$) across all four official RoboVAD populations (3-seed ensembles; \emph{s+c}: measured state, commands, and their gap). Failure-episodes micro AUC pools all scored frames across failure episodes (excluding clean normal episodes). $^{\star}$Paired 95\% episode-bootstrap interval clears the time floor---and, for forecasters, also the matched zero-change reference---by $>0.5$ points ($^{\dagger}$clears all required references, with an endpoint within 0.5 of 0). Bold marks the top entry per column when it clears the time floor pooled (on cross-anomaly the time floor is highest; on cross-task+anomaly no model beats it pooled). Published best combines FlowJigsaw-Supervised (94.6, 72.0) and FlowJigsaw-SSL (79.6, 67.4)~\cite{dura2026robovad}. Full 95\% intervals and per-seed spreads appear in Appendix Table~\ref{tab:app_test_ci}.}",
        r"  \label{tab:test_main}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Model & In-domain & Cross-anomaly & Cross-task & Cross-task+anom. \\",
        r"    \midrule",
        r"    \multicolumn{5}{l}{\textit{Published video-only reference (micro AUC only)~\cite{dura2026robovad}}} \\",
        r"    Published best (FlowJigsaw-Sup / SSL) & 94.6 / --- & 79.6 / --- & 72.0 / --- & 67.4 / --- \\",
        r"    \midrule",
        r"    \multicolumn{5}{l}{\textit{No-learning references}} \\",
    ]
    for key, label in REF_LABELS:
        cells = []
        for p in POPULATIONS:
            d = data[p][f"{p}: {key}"]
            m, w = pct(d["micro"]["auc"]), pct(d["failure episodes"]["auc"])
            if key == "floor" and p == "cross_anomaly":
                cells.append(f"\\textbf{{{m:.1f}}} / {w:.1f}")
            else:
                cells.append(f"{m:.1f} / {w:.1f}")
        lines.append(f"    {label} & " + " & ".join(cells) + r" \\")

    sections = [
        ("Supervised temporal transformers (3-seed ensemble)", MODEL_LABELS[0:4]),
        ("Normal-only forecasters (3-seed ensemble)", MODEL_LABELS[4:10]),
        ("Offline rank-average fusions", MODEL_LABELS[10:12]),
    ]
    for title, items in sections:
        lines.append(r"    \midrule")
        lines.append(f"    \\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for key, label in items:
            cells = []
            for p in POPULATIONS:
                d = data[p][f"{p}: {key}"]
                m, w = pct(d["micro"]["auc"]), pct(d["failure episodes"]["auc"])
                ms = rule1_mark(data[p], p, key, "micro")
                ws = rule1_mark(data[p], p, key, "failure episodes")
                bold_m = (p == "in_domain" and key == "joint transformer state_action") or (
                    p == "cross_task" and key in ("joint transformer state_action", "fusion F2 (joint transformer state + video transformer raw)")
                )
                m_str = f"\\textbf{{{m:.1f}}}{ms}" if bold_m else f"{m:.1f}{ms}"
                w_str = f"{w:.1f}{ws}"
                cells.append(f"{m_str} / {w_str}")
            lines.append(f"    {label} & " + " & ".join(cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_test_breakdown() -> str:
    ct_all = load_json(TEST_DIR / "metrics_cross_task.json")
    ct_rings = load_json(BREAKDOWN_DIR / "metrics_cross_task_h_rings_on_peg.json")
    ct_pour = load_json(BREAKDOWN_DIR / "metrics_cross_task_h_pour_rice.json")
    ca_col = load_json(BREAKDOWN_DIR / "metrics_cross_anomaly_collision.json")
    ca_plc = load_json(BREAKDOWN_DIR / "metrics_cross_anomaly_placement_failure.json")
    ca_nd = load_json(BREAKDOWN_DIR / "metrics_cross_anomaly_object_not_dropped.json")
    ca_un = load_json(BREAKDOWN_DIR / "metrics_cross_anomaly_unseen_only.json")
    ca_ws = load_json(BREAKDOWN_DIR / "metrics_cross_anomaly_with_seen.json")

    def cell(d: dict, key: str, prefix: str = "") -> str:
        p = f"{prefix}: " if prefix else ""
        m = pct(d[f"{p}{key}"]["micro"]["auc"])
        w = pct(d[f"{p}{key}"]["failure episodes"]["auc"])
        ms = rule1_mark(d, prefix, key, "micro")
        ws = rule1_mark(d, prefix, key, "failure episodes")
        return f"{m:.1f}{ms} / {w:.1f}{ws}"

    panel_a_models = [
        ("joint transformer state", "Joint Transformer (state)"),
        ("joint transformer state_action", "Joint Transformer (s+c)"),
        ("video transformer raw", "Video Transformer (raw)"),
        ("video transformer raw_diff", "Video Transformer (raw+diff)"),
        ("forecast state_action h10", "Joint Forecaster (s+c, $h{=}10$)"),
        ("fusion F2 (joint transformer state + video transformer raw)", "Fusion F2 (Joint state + Video raw)"),
        ("floor", "Time-in-episode floor ($t$)"),
    ]
    panel_b_models = [
        ("joint transformer state", "Joint Tr. (state)"),
        ("joint transformer state_action", "Joint Tr. (s+c)"),
        ("video transformer raw", "Video Tr. (raw)"),
        ("forecast state h10", "Joint Forec. (state, $h{=}10$)"),
        ("forecast state_action h30", "Joint Forec. (s+c, $h{=}30$)"),
        ("forecast video_raw h3", "Video Forec. ($h{=}3$)"),
        ("fusion F1 (joint transformer state + forecast state_action h30)", "Fusion F1"),
        ("floor", "Time floor ($t$)"),
    ]

    def fmt_pair(est: dict) -> str:
        m = est["micro"]
        w = est["failure episodes"]
        return f"${pct(m['auc']):+.1f}${sig_any_mark(m)} / ${pct(w['auc']):+.1f}${sig_any_mark(w)}"

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Exploratory post-test breakdowns using the frozen test-run ensembles (micro / failure-episodes micro AUC $\times 100$; failure/normal episode counts in headers). $^{\star}$Paired 95\% interval clears the time floor (and matched zero-change for forecasters) by $>0.5$ points ($^{\dagger}$within 0.5 of 0). In~(a), joint vs.\ video reverses sharply between tasks, and Fusion~F2 sits below its better input on each task individually. In~(b), supervised joint models collapse on \emph{object not dropped} (time floor 92.6) and on episodes containing unscored seen failures (\emph{with seen}); type groups overlap. Full \texttt{cross\_anomaly} and \texttt{cross\_task+anomaly} tables (all 12 models and 5 references) appear in Appendix Table~\ref{tab:app_breakdown_full}.}",
        r"  \label{tab:test_breakdown}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.5pt}",
        r"  \begin{tabular}{lccc}",
        r"    \toprule",
        r"    \multicolumn{4}{l}{\textbf{(a) Cross-task by target task} (micro / failure-episodes micro AUC $\times 100$)} \\",
        r"    \midrule",
        r"    Model & Rings on peg (94/124) & Pour rice (38/52) & Aggregated (132/176) \\",
        r"    \midrule",
    ]
    for key, label in panel_a_models:
        r_str = cell(ct_rings, key)
        p_str = cell(ct_pour, key)
        a_str = cell(ct_all, key, prefix="cross_task")
        lines.append(f"    {label} & {r_str} & {p_str} & {a_str} \\\\")

    lines.append(
        "    \\textit{Paired: Joint state $-$ Video raw} & "
        + fmt_pair(ct_rings["joint transformer state minus video transformer raw"]) + " & "
        + fmt_pair(ct_pour["joint transformer state minus video transformer raw"]) + " & "
        + fmt_pair(ct_all["cross_task: joint transformer state minus video transformer raw"]) + r" \\"
    )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \par\vspace{5pt}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    \multicolumn{6}{l}{\textbf{(b) Cross-anomaly by failure type and episode composition} (micro / fail-ep.\ AUC $\times 100$)} \\",
        r"    \midrule",
        r"    Model & Collision (154/66) & Placement (151/66) & Not dropped (30/66) & Unseen only (38/66) & With seen (193/66) \\",
        r"    \midrule",
    ]
    for key, label in panel_b_models:
        row_cells = [cell(d, key) for d in (ca_col, ca_plc, ca_nd, ca_un, ca_ws)]
        lines.append(f"    {label} & " + " & ".join(row_cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_test_ci() -> str:
    data = {p: load_json(TEST_DIR / f"metrics_{p}.json") for p in POPULATIONS}
    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Full test-set micro AUC ($\times 100$) with 95\% stratified episode-bootstrap intervals and, in parentheses, the min--max range across the 3 individual seeds.}",
        r"  \label{tab:app_test_ci}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Model & In-domain & Cross-anomaly & Cross-task & Cross-task+anom. \\",
        r"    \midrule",
    ]
    for key, label in MODEL_LABELS + REF_LABELS:
        cells = []
        for p in POPULATIONS:
            est = data[p][f"{p}: {key}"]["micro"]
            seed_vals = []
            for s in range(3):
                sk = f"{p}: {key}, seed run {s}"
                if sk in data[p]:
                    seed_vals.append(pct(data[p][sk]["micro"]["auc"]))
            base = f"{pct(est['auc']):.1f} [{pct(est['low']):.1f}, {pct(est['high']):.1f}]"
            if seed_vals:
                base += f" ({min(seed_vals):.1f}--{max(seed_vals):.1f})"
            cells.append(base)
        lines.append(f"    {label} & " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_paired() -> str:
    data = {p: load_json(TEST_DIR / f"metrics_{p}.json") for p in POPULATIONS}
    comparisons = [
        ("joint transformer state minus video transformer raw", "Joint Tr. (state) $-$ Video Tr. (raw)"),
        ("joint transformer state_action minus video transformer raw", "Joint Tr. (s+c) $-$ Video Tr. (raw)"),
        ("joint transformer state minus video transformer raw_diff", "Joint Tr. (state) $-$ Video Tr. (raw+diff)"),
        ("joint transformer state_action minus video transformer raw_diff", "Joint Tr. (s+c) $-$ Video Tr. (raw+diff)"),
        ("video transformer raw_diff minus video transformer raw", "Video Tr. (raw+diff) $-$ Video Tr. (raw)"),
        ("joint transformer state_action minus joint transformer state", "Joint Tr. (s+c) $-$ Joint Tr. (state)"),
        ("forecast state_action h30 minus joint transformer state", "Forec. (s+c, $h{=}30$) $-$ Joint Tr. (state)"),
        ("forecast state_action h30 minus joint transformer state_action", "Forec. (s+c, $h{=}30$) $-$ Joint Tr. (s+c)"),
        ("forecast state_action h10 minus forecast state h10", "Forec. (s+c, $h{=}10$) $-$ Forec. (state, $h{=}10$)"),
        ("forecast state_action h30 minus forecast state h30", "Forec. (s+c, $h{=}30$) $-$ Forec. (state, $h{=}30$)"),
        ("forecast video_raw h3 minus forecast state h10", "Video Forec. ($h{=}3$) $-$ Joint Forec. ($h{=}10$)"),
        ("forecast video_raw h10 minus forecast state h30", "Video Forec. ($h{=}10$) $-$ Joint Forec. ($h{=}30$)"),
        ("fusion F1 (joint transformer state + forecast state_action h30) minus joint transformer state", "F1 $-$ Joint Tr. (state)"),
        ("fusion F1 (joint transformer state + forecast state_action h30) minus forecast state_action h30", "F1 $-$ Forec. (s+c, $h{=}30$)"),
        ("fusion F2 (joint transformer state + video transformer raw) minus joint transformer state", "F2 $-$ Joint Tr. (state)"),
        ("fusion F2 (joint transformer state + video transformer raw) minus video transformer raw", "F2 $-$ Video Tr. (raw)"),
        ("forecast state_action h30 minus zero-change h30", "Forec. (s+c, $h{=}30$) $-$ Zero-change ($h{=}30$)"),
        ("forecast state h30 minus zero-change h30", "Forec. (state, $h{=}30$) $-$ Zero-change ($h{=}30$)"),
        ("forecast state_action h10 minus zero-change h10", "Forec. (s+c, $h{=}10$) $-$ Zero-change ($h{=}10$)"),
        ("forecast video_raw h10 minus video zero-change h10", "Video Forec. ($h{=}10$) $-$ Video zero-change ($h{=}10$)"),
    ]
    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Pre-registered paired micro AUC differences ($\times 100$) with 95\% stratified episode-bootstrap intervals on the four test populations. $^{\star}$Interval excludes 0 by $>0.5$ points; $^{\dagger}$borderline (interval excludes 0, but endpoint lies within 0.5 points of 0). Differences and markers ($^{\star}$, $^{\dagger}$) are computed before 1-decimal rounding (e.g., $-0.04$ prints as $-0.0$, $+0.47$ receives $^{\dagger}$, and $-0.55$ receives $^{\star}$).}",
        r"  \label{tab:app_paired}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Paired difference (micro AUC $\times 100$) & In-domain & Cross-anomaly & Cross-task & Cross-task+anom. \\",
        r"    \midrule",
    ]
    for key, label in comparisons:
        cells = []
        for p in POPULATIONS:
            est = data[p][f"{p}: {key}"]["micro"]
            v, lo, hi = pct(est["auc"]), pct(est["low"]), pct(est["high"])
            mark = sig_any_mark(est)
            cells.append(f"${v:+.1f}${mark} [${lo:+.1f}$, ${hi:+.1f}$]")
        lines.append(f"    {label} & " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_proxies() -> str:
    files = [
        ("validation", "metrics_validation.json", "Validation"),
        ("not-dropped check", "metrics_not-dropped_check.json", "Not-dropped"),
        ("task proxy", "metrics_task_proxy.json", "Task proxy"),
        ("type proxy", "metrics_type_proxy.json", "Type proxy"),
        ("type proxy, grasp-only", "metrics_type_proxy_grasp-only.json", "Grasp-only"),
    ]
    loaded = [(prefix, load_json(PROXY_DIR / fn), hdr) for prefix, fn, hdr in files]

    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Pre-test 3-seed finalist results on validation, the validation \emph{object not dropped} check ($n=15$ intervals), and the training-only proxy transfer splits (micro / failure-episodes micro AUC $\times 100$). All model designs and pre-freeze test predictions were made from these populations before unsealing the test set.}",
        r"  \label{tab:app_proxies}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    Model (3-seed ensemble, micro / fail-ep.) & Validation & Not-dropped & Task proxy & Type proxy & Grasp-only \\",
        r"    \midrule",
    ]
    for key, label in MODEL_LABELS + [("floor", "Time-in-episode floor ($t$)")]:
        cells = []
        for prefix, d, _ in loaded:
            est = d[f"{prefix}: {key}"]
            m, w = pct(est["micro"]["auc"]), pct(est["failure episodes"]["auc"])
            cells.append(f"{m:.1f} / {w:.1f}")
        lines.append(f"    {label} & " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_tuning() -> str:
    d = load_json(TUNING_PATH)
    rows = []
    for name, info in d["settings"].items():
        parts = name.split("_")
        ep = parts[4].removeprefix("e")
        wd = parts[5].removeprefix("wd")
        lr = parts[6].removeprefix("lr")
        m = info["ensemble"]["micro"]
        w = info["ensemble"]["failure episodes"]
        seeds = ", ".join(f"{s:.1f}" for s in info["seed micro AUCs"])
        is_win = name == d["winner"]
        rows.append((m["auc"], ep, wd, lr, m, w, seeds, is_win))
    rows.sort(key=lambda r: r[0], reverse=True)

    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Pre-freeze hyperparameter tuning grid for the Video Transformer (\texttt{raw+diff}) on the unseen-task proxy (cube stacking held out; 8 settings $\times$ 3 seeds = 24 runs). Selection rule fixed beforehand: highest 3-seed ensemble micro AUC (failure-episodes micro AUC breaks ties within 0.5 points). The untuned default (bold: 10 epochs, no weight decay, lr $10^{-3}$) won by 1.7 points, so no retrained model was added to the test run.}",
        r"  \label{tab:app_tuning}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.5pt}",
        r"  \begin{tabular}{cccccl}",
        r"    \toprule",
        r"    Epochs & Weight decay & Learning rate & Ensemble micro [95\% CI] & Fail-ep.\ micro [95\% CI] & Per-seed micro \\",
        r"    \midrule",
    ]
    for _, ep, wd, lr, m, w, seeds, is_win in rows:
        opt = "AdamW" if float(wd) > 0 else "Adam"
        wd_s = f"{wd} ({opt})" if float(wd) > 0 else "0 (Adam)"
        m_s = f"{pct(m['auc']):.1f} [{pct(m['low']):.1f}, {pct(m['high']):.1f}]"
        w_s = f"{pct(w['auc']):.1f} [{pct(w['low']):.1f}, {pct(w['high']):.1f}]"
        if is_win:
            lines.append(f"    \\textbf{{{ep}}} & \\textbf{{{wd_s}}} & \\textbf{{{lr}}} & \\textbf{{{m_s}}} & \\textbf{{{w_s}}} & \\textbf{{{seeds}}} \\\\")
        else:
            lines.append(f"    {ep} & {wd_s} & {lr} & {m_s} & {w_s} & {seeds} \\\\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_breakdown_full() -> str:
    ca_groups = [
        ("metrics_cross_anomaly_collision.json", "Collision (154/66)"),
        ("metrics_cross_anomaly_placement_failure.json", "Placement (151/66)"),
        ("metrics_cross_anomaly_object_not_dropped.json", "Not dropped (30/66)"),
        ("metrics_cross_anomaly_unseen_only.json", "Unseen only (38/66)"),
        ("metrics_cross_anomaly_with_seen.json", "With seen (193/66)"),
    ]
    cta_groups = [
        ("metrics_cross_task+anomaly_collision.json", "Collision (73/176)"),
        ("metrics_cross_task+anomaly_placement_failure.json", "Placement (81/176)"),
        ("metrics_cross_task+anomaly_unseen_only.json", "Unseen only (24/176)"),
        ("metrics_cross_task+anomaly_with_seen.json", "With seen (83/176)"),
        ("metrics_cross_task+anomaly_h_rings_on_peg.json", "Rings (64/124)"),
        ("metrics_cross_task+anomaly_h_pour_rice.json", "Pour rice (43/52)"),
    ]
    ca_loaded = [(load_json(BREAKDOWN_DIR / fn), hdr) for fn, hdr in ca_groups]
    cta_loaded = [(load_json(BREAKDOWN_DIR / fn), hdr) for fn, hdr in cta_groups]

    def build_rows(loaded: list[tuple[dict, str]], include_refs: bool = True) -> list[str]:
        out = []
        for key, label in SHORT_MODEL_LABELS:
            cells = []
            for d, _ in loaded:
                m = pct(d[key]["micro"]["auc"])
                w = pct(d[key]["failure episodes"]["auc"])
                ms = rule1_mark(d, "", key, "micro")
                ws = rule1_mark(d, "", key, "failure episodes")
                cells.append(f"{m:.1f}{ms} / {w:.1f}{ws}")
            out.append(f"    {label} & " + " & ".join(cells) + r" \\")
        if include_refs:
            out.append(r"    \midrule")
            for key, label in SHORT_REF_LABELS:
                cells = [f"{pct(d[key]['micro']['auc']):.1f} / {pct(d[key]['failure episodes']['auc']):.1f}" for d, _ in loaded]
                out.append(f"    {label} & " + " & ".join(cells) + r" \\")
        return out

    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Complete exploratory post-test breakdowns for \textbf{(a)}~\texttt{cross\_anomaly} and \textbf{(b)}~\texttt{cross\_task+anomaly}, covering all 12 finalists and all 5 no-learning references (micro / failure-episodes micro AUC $\times 100$; \emph{object not dropped} omitted in~(b) as only 1 episode exists). $^{\star}$Paired 95\% interval clears the time floor (and matched zero-change for forecasters) by $>0.5$ points before rounding ($^{\dagger}$within 0.5 of 0).}",
        r"  \label{tab:app_breakdown_full}",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.0pt}",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    \multicolumn{6}{l}{\textbf{(a) Full \texttt{cross\_anomaly} breakdown} (micro / fail-ep.\ micro AUC $\times 100$)} \\",
        r"    \midrule",
        "    Model / Reference & " + " & ".join(h for _, h in ca_loaded) + r" \\",
        r"    \midrule",
        *build_rows(ca_loaded),
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"  \par\vspace{6pt}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{2.6pt}",
        r"  \begin{tabular}{lcccccc}",
        r"    \toprule",
        r"    \multicolumn{7}{l}{\textbf{(b) Full \texttt{cross\_task+anomaly} breakdown} (micro / fail-ep.\ micro AUC $\times 100$)} \\",
        r"    \midrule",
        "    Model / Reference & " + " & ".join(h for _, h in cta_loaded) + r" \\",
        r"    \midrule",
        *build_rows(cta_loaded),
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_app_error_analysis() -> str:
    s = load_json(ERROR_PATH)
    models = [
        ("joint_state", "Joint Tr. (state)"),
        ("joint_sc", "Joint Tr. (s+c)"),
        ("video_raw", "Video Tr. (raw)"),
        ("video_raw_diff", "Video Tr. (raw+diff)"),
        ("forecast_sc_h30", "Joint Forec. (s+c, $h{=}30$)"),
        ("forecast_video_h10", "Video Forec. ($h{=}10$)"),
    ]
    pop_names = {
        "in_domain": "In-domain",
        "cross_anomaly": "Cross-anomaly",
        "cross_task": "Cross-task",
        "cross_task+anomaly": "Cross-task+anom.",
    }
    lines = [
        r"\begin{table}[ht]",
        r"  \centering",
        r"  \caption{Post-test error-analysis summary across all four official test populations. \emph{Med.\ peak \%} is the median peak-score percentile of all positive failure intervals among scored normal frames; \emph{$<50$th \%} is the fraction whose peak falls below the normal median. The right four columns partition the 20 highest-scoring false-alarm runs above the 99th normal percentile into mutually exclusive cause buckets (summing to 20 per row; priority: $\le 60$ frames of a removed other-type failure, else $\le 30$ frames of a positive failure, else distant in a failure episode, else in a clean normal episode).}",
        r"  \label{tab:app_error_analysis}",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.2pt}",
        r"  \begin{tabular}{llcccccc}",
        r"    \toprule",
        r"    Population & Model & Med.\ peak \% & $<50$th \% & Near rem.\ ($\le$60f) & Pos.\ bdry.\ ($\le$30f) & Fail ep.\ dist. & Clean norm. \\",
        r"    \midrule",
    ]
    for i, pop in enumerate(POPULATIONS):
        if i > 0:
            lines.append(r"    \midrule")
        for j, (mk, ml) in enumerate(models):
            ms = s["misses"][pop][mk]
            bc = s["false_alarms"][pop][mk]["by_cause"]
            n_rem = sum(v for k, v in bc.items() if k.startswith("near_removed_"))
            n_pos = sum(v for k, v in bc.items() if k.startswith("boundary_"))
            n_dist = bc.get("failure_ep_distant", 0)
            n_clean = bc.get("clean_normal_ep", 0)
            total = n_rem + n_pos + n_dist + n_clean
            assert total == 20, f"{pop}/{mk}: cause counts sum to {total} != 20 ({bc})"
            p_lbl = pop_names[pop] if j == 0 else ""
            lines.append(
                f"    {p_lbl} & {ml} & {ms['median_peak_pct']:.1f}\\% & {ms['pct_below_50th']:.1f}\\% & "
                f"{n_rem} & {n_pos} & {n_dist} & {n_clean} \\\\"
            )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tab_test_main.tex": make_test_main(),
        "tab_test_breakdown.tex": make_test_breakdown(),
        "tab_app_test_ci.tex": make_app_test_ci(),
        "tab_app_paired.tex": make_app_paired(),
        "tab_app_proxies.tex": make_app_proxies(),
        "tab_app_tuning.tex": make_app_tuning(),
        "tab_app_breakdown_full.tex": make_app_breakdown_full(),
        "tab_app_error_analysis.tex": make_app_error_analysis(),
    }
    for name, content in outputs.items():
        (OUT_DIR / name).write_text(content)
        print(f"wrote {OUT_DIR / name}")

    dev = load_json(DEVICE_PATH)
    print(f"MPS vs T4 max |AUC diff| verified: {dev['largest AUC difference (points)']:.4f} points")


if __name__ == "__main__":
    main()
