from pathlib import Path

import mne
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import welch, stft

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict


ROOT = Path(__file__).resolve().parent.parent


def resolve_dataset_base() -> Path:
    """Resolve where EDF subject folders live.

    Supports:
    - ROOT / "eeg motor movements" / S001 / S001R04.edf   (user-described layout)
    - ROOT / "eeg-motor-movementimagery-dataset-1.0.0" / "files" / S001 / S001R04.edf  (PhysioNet download layout in this repo)
    - ROOT / S001R04.edf   (legacy layout: EDFs placed directly in project root)
    """
    candidates = [
        ROOT / "eeg motor movements",
        ROOT / "eeg-motor-movementimagery-dataset-1.0.0" / "files",
        ROOT,
    ]
    for base in candidates:
        if (base / "S001").is_dir():
            return base
        if (base / "S001R04.edf").exists():
            return base
    raise FileNotFoundError(
        "Could not locate dataset base. Expected either a subject-folder layout "
        '(e.g., "eeg motor movements/S001/...") or EDFs in the project root.'
    )


def list_subjects(dataset_base: Path) -> list[str]:
    """List available subjects under dataset_base."""
    if (dataset_base / "S001").is_dir():
        subs = sorted([p.name for p in dataset_base.iterdir() if p.is_dir() and p.name.startswith("S")])
        return subs

    subs = set()
    for p in dataset_base.glob("S???R??.edf"):
        subs.add(p.name[:4])
    return sorted(subs) if subs else ["S001"]


def subject_run_path(dataset_base: Path, subject: str, run: int) -> Path:
    """Return EDF path for a subject and run, supporting both layouts."""
    if (dataset_base / subject).is_dir():
        return dataset_base / subject / f"{subject}R{run:02d}.edf"
    return dataset_base / f"{subject}R{run:02d}.edf"


@st.cache_resource
def load_data_and_models(
    subject: str = "S001",
    dataset_base: str | None = None,
    cv_splits: int = 3,
    rf_estimators: int = 50,
):
    """Load EDFs, preprocess, epoch, and train CSP+LDA/RF once."""
    dataset_root = Path(dataset_base) if dataset_base else resolve_dataset_base()
    runs_fists_lr = [4, 8, 12]
    runs_fists_feet = [6, 10, 14]
    runs_all = runs_fists_lr + runs_fists_feet

    raws = []
    events_list = []

    for run in runs_all:
        fname = subject_run_path(dataset_root, subject, run)
        if not fname.exists():
            raise FileNotFoundError(f"EDF file not found: {fname}")

        raw_run = mne.io.read_raw_edf(fname, preload=True, stim_channel=None, verbose="warning")

        eeg_picks = mne.pick_types(raw_run.info, eeg=True, exclude=[])
        for idx in eeg_picks:
            raw_run.set_channel_types({raw_run.ch_names[idx]: "eeg"})

        new_names = {}
        for ch in raw_run.ch_names:
            ch_base = ch.strip()
            ch_base = ch_base.rstrip(".")
            ch_base = ch_base.upper()
            new_names[ch] = ch_base
        raw_run.rename_channels(new_names)

        try:
            raw_run.set_montage("standard_1020", match_case=False, on_missing="ignore")
        except Exception as exc:
            print(f"Montage note for {fname.name}: {exc}")

        event_map = {"T0": 0, "T1": 1, "T2": 2}
        events_run, _ = mne.events_from_annotations(
            raw_run, event_id=event_map, verbose="warning"
        )
        if len(events_run) == 0:
            raise RuntimeError(f"No events found in run {run} ({fname}).")

        events_mi = events_run[np.isin(events_run[:, 2], [1, 2])].copy()
        if run in runs_fists_lr:
            events_mi[events_mi[:, 2] == 1, 2] = 1
            events_mi[events_mi[:, 2] == 2, 2] = 2
        else:
            events_mi[events_mi[:, 2] == 1, 2] = 3
            events_mi[events_mi[:, 2] == 2, 2] = 4

        raws.append(raw_run)
        events_list.append(events_mi)

    raw, events_all = mne.concatenate_raws(raws, events_list=events_list, verbose="warning")

    label_map = {
        1: "left_fist",
        2: "right_fist",
        3: "both_fists",
        4: "both_feet",
    }

    raw.filter(7.0, 30.0, fir_design="firwin", verbose="warning")
    raw.notch_filter(freqs=[60.0], verbose="warning")
    raw.set_eeg_reference("average", projection=False)

    event_id = {
        "left_fist": 1,
        "right_fist": 2,
        "both_fists": 3,
        "both_feet": 4,
    }

    epochs = mne.Epochs(
        raw,
        events_all,
        event_id=event_id,
        tmin=0.0,
        tmax=4.0,
        baseline=None,
        preload=True,
        picks="eeg",
        reject=None,
        verbose="warning",
    )

    reject_crit = dict(eeg=200e-6)
    n_before = len(epochs)
    epochs.drop_bad(reject=reject_crit)
    n_after = len(epochs)
    print(f"Dropped {n_before - n_after} epochs by p2p reject ({reject_crit['eeg']*1e6:.0f} µV)")

    X = epochs.get_data()
    y = epochs.events[:, 2]
    classes = np.unique(y)
    class_names = {int(code): label_map[int(code)] for code in classes}

    def make_csp():
        return CSP(n_components=8, reg=None, log=True, norm_trace=False)

    lda_clf = LDA()
    rf_clf = RandomForestClassifier(
        n_estimators=int(rf_estimators), max_depth=None, n_jobs=-1, random_state=42
    )

    pipe_lda = Pipeline(
        [("csp", make_csp()), ("scaler", StandardScaler()), ("clf", lda_clf)]
    )
    pipe_rf = Pipeline(
        [("csp", make_csp()), ("scaler", StandardScaler()), ("clf", rf_clf)]
    )

    skf = StratifiedKFold(n_splits=int(cv_splits), shuffle=True, random_state=42)

    proba_lda = cross_val_predict(pipe_lda, X, y, cv=skf, method="predict_proba", n_jobs=-1)
    y_pred_lda = classes[np.argmax(proba_lda, axis=1)]

    proba_rf = cross_val_predict(pipe_rf, X, y, cv=skf, method="predict_proba", n_jobs=-1)
    y_pred_rf = classes[np.argmax(proba_rf, axis=1)]

    pipe_lda.fit(X, y)
    pipe_rf.fit(X, y)

    acc_lda = accuracy_score(y, y_pred_lda)
    acc_rf = accuracy_score(y, y_pred_rf)
    cm_lda = confusion_matrix(y, y_pred_lda, labels=classes)
    cm_rf = confusion_matrix(y, y_pred_rf, labels=classes)

    def extract_csp_info(pipe: Pipeline):
        csp_step: CSP = pipe.named_steps["csp"]
        patterns_full = csp_step.patterns_
        X_csp = csp_step.transform(X)
        n_from_patterns = patterns_full.shape[0]
        n_from_X = X_csp.shape[1]
        n_comp = min(n_from_patterns, n_from_X)
        patterns = patterns_full[:n_comp]
        X_csp_use = X_csp[:, :n_comp]
        scores = np.zeros((n_comp, len(classes)))

        for i, cls in enumerate(classes):
            scores[:, i] = X_csp_use[y == cls].mean(axis=0)
        dom_idx = scores.argmax(axis=1)
        dom_classes = classes[dom_idx]
        return patterns, scores, dom_classes

    patterns_lda, scores_lda_csp, dom_lda = extract_csp_info(pipe_lda)
    patterns_rf, scores_rf_csp, dom_rf = extract_csp_info(pipe_rf)

    preds = {
        "y_true": y,
        "y_pred_lda": y_pred_lda,
        "proba_lda": proba_lda,
        "y_pred_rf": y_pred_rf,
        "proba_rf": proba_rf,
        "class_codes": classes,
        "class_names": np.array([class_names[int(c)] for c in classes], dtype=object),
        "cm_lda": cm_lda,
        "cm_rf": cm_rf,
        "acc_lda": acc_lda,
        "acc_rf": acc_rf,
        "n_epochs_before_reject": int(n_before),
        "n_epochs_after_reject": int(n_after),
        "n_epochs_dropped": int(n_before - n_after),
    }

    csp_info = {
        "class_codes": classes,
        "class_names": np.array([class_names[int(c)] for c in classes], dtype=object),
        "patterns_lda": patterns_lda,
        "scores_lda": scores_lda_csp,
        "dom_classes_lda": dom_lda,
        "patterns_rf": patterns_rf,
        "scores_rf": scores_rf_csp,
        "dom_classes_rf": dom_rf,
    }

    return epochs, preds, csp_info


def make_epoch_table(preds):
    y_true = preds["y_true"]
    y_pred_lda = preds["y_pred_lda"]
    y_pred_rf = preds["y_pred_rf"]
    class_codes = preds["class_codes"]
    class_names = preds["class_names"]
    code_to_name = {int(code): str(name) for code, name in zip(class_codes, class_names)}

    df = pd.DataFrame(
        {
            "epoch": np.arange(len(y_true)),
            "true_code": y_true,
            "true_label": [code_to_name[int(c)] for c in y_true],
            "pred_lda_code": y_pred_lda,
            "pred_lda_label": [code_to_name[int(c)] for c in y_pred_lda],
            "pred_rf_code": y_pred_rf,
            "pred_rf_label": [code_to_name[int(c)] for c in y_pred_rf],
        }
    )
    df["correct_lda"] = df["true_code"] == df["pred_lda_code"]
    df["correct_rf"] = df["true_code"] == df["pred_rf_code"]
    return df, code_to_name


def plot_time_domain(epoch_data, times, ch_names, sel_chs):
    picks = [ch_names.index(ch) for ch in sel_chs if ch in ch_names]
    if not picks:
        return None

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, len(picks)))
    for i, idx in enumerate(picks):
        ax.plot(times, epoch_data[idx] * 1e6, label=ch_names[idx], linewidth=1.5, color=colors[i])
    ax.set_xlabel("Time (s)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Amplitude (µV)", fontsize=11, fontweight='bold')
    ax.set_title("Time-domain EEG Signals", fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig


def plot_psd(epoch_data, sfreq, ch_names, ch, mu_band=(8, 13), beta_band=(13, 30)):
    if ch not in ch_names:
        return None
    idx = ch_names.index(ch)
    sig = epoch_data[idx]
    f, Pxx = welch(sig, sfreq, nperseg=min(256, sig.size))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(f, Pxx, linewidth=2, color='#2E86AB')
    ax.set_xlim(0, 40)
    ax.set_xlabel("Frequency (Hz)", fontsize=11, fontweight='bold')
    ax.set_ylabel("PSD (V²/Hz)", fontsize=11, fontweight='bold')
    ax.set_title(f"Power Spectral Density - Channel {ch}", fontsize=13, fontweight='bold', pad=10)

    ax.axvspan(mu_band[0], mu_band[1], color="#FF6B35", alpha=0.25, label="Mu band (8-13 Hz)")
    ax.axvspan(beta_band[0], beta_band[1], color="#4ECDC4", alpha=0.25, label="Beta band (13-30 Hz)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    try:
        from matplotlib.ticker import FuncFormatter

        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0e}" if y != 0 else "0"))
    except Exception:
        pass

    try:
        plt.tight_layout()
    except ValueError:
        pass
    return fig


def plot_time_frequency(epoch_data, sfreq, ch_names, ch, fmax=40.0):
    """Time-frequency (STFT) for a single channel of one epoch."""
    if ch not in ch_names:
        return None
    idx = ch_names.index(ch)
    sig = epoch_data[idx]
    f, t, Zxx = stft(sig, sfreq, nperseg=min(128, len(sig)), noverlap=64)
    power = np.abs(Zxx) ** 2

    mask = f <= fmax
    f = f[mask]
    power = power[mask, :]

    power_db = 10 * np.log10(power + 1e-12)
    vmin, vmax = np.nanpercentile(power_db, [5, 99])

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(
        power_db,
        origin="lower",
        aspect="auto",
        extent=[t[0], t[-1], f[0], f[-1]],
        cmap="viridis",
        interpolation='bilinear',
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("Time (s)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Frequency (Hz)", fontsize=11, fontweight='bold')
    ax.set_title(f"Time-Frequency Analysis (STFT) - Channel {ch}", fontsize=13, fontweight='bold', pad=10)
    cbar = fig.colorbar(im, ax=ax, label="Power (dB)")
    cbar.ax.set_ylabel("Power (dB)", fontsize=10, fontweight='bold')
    plt.tight_layout()
    return fig


def compute_band_power(epoch_data, sfreq, fmin, fmax):
    """Compute band-limited power per channel for a single epoch.

    epoch_data: shape (n_channels, n_times)
    """
    if epoch_data.ndim != 2:
        raise ValueError("epoch_data must have shape (n_channels, n_times)")
    n_times = epoch_data.shape[1]
    nperseg = min(256, n_times)
    if nperseg < 4:
        return None
    freqs, psd = welch(epoch_data, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return None
    band_power = psd[:, mask].mean(axis=-1)
    return band_power


def plot_confusion(cm, class_names, title):
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={'label': 'Count'},
        linewidths=0.5,
        linecolor='gray'
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight='bold')
    ax.set_ylabel("True Label", fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def plot_csp_topomaps(csp_npz, epochs, model_key="lda", n_components=8):
    patterns = csp_npz[f"patterns_{model_key}"]
    dom_classes = csp_npz[f"dom_classes_{model_key}"]
    class_codes = csp_npz["class_codes"]
    class_names = csp_npz["class_names"]
    code_to_name = {int(c): str(n) for c, n in zip(class_codes, class_names)}

    montage = mne.channels.make_standard_montage("standard_1020")
    ch_pos = montage.get_positions()["ch_pos"]
    valid_chs = [ch for ch in epochs.ch_names if ch in ch_pos]
    if not valid_chs:
        st.warning("No valid channel positions found for CSP topomaps.")
        return None

    picks = [epochs.ch_names.index(ch) for ch in valid_chs]

    patterns_use = patterns[:, picks]

    info_use = mne.create_info(
        ch_names=valid_chs,
        sfreq=float(epochs.info["sfreq"]),
        ch_types=["eeg"] * len(valid_chs),
    )
    info_use.set_montage(montage, match_case=False, on_missing="ignore")

    vmax = float(np.nanmax(np.abs(patterns_use[: min(n_components, patterns_use.shape[0])])))
    vlim = (-vmax, vmax) if vmax > 0 else "auto"

    n_comp = min(n_components, patterns_use.shape[0])
    n_cols = 4
    n_rows = int(np.ceil(n_comp / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 2.5 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for i in range(n_comp):
        ax = axes[i]
        label = code_to_name.get(int(dom_classes[i]), f"class{dom_classes[i]}")
        title = f"CSP {i+1} ({label})"
        mne.viz.plot_topomap(
            patterns_use[i],
            info_use,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            contours=0,
            outlines="head",
            extrapolate="head",
            sensors=True,
            sphere="auto",
            vlim=vlim,
        )
        ax.set_title(title, fontsize=9)

    for j in range(n_comp, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"CSP patterns ({model_key.upper()})", fontsize=12)
    plt.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="BCI Motor Imagery Explorer", layout="wide", initial_sidebar_state="expanded")
    
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }

    /* Streamlit metric styling (works with current DOM better than .stMetric) */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-left: 4px solid #1f77b4 !important;
        padding: 0.9rem 0.9rem !important;
        border-radius: 0.65rem !important;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18) !important;
        backdrop-filter: blur(8px) !important;
    }
    div[data-testid="stMetric"] > div {
        gap: 0.15rem !important;
    }
    div[data-testid="stMetricLabel"] p {
        font-weight: 700 !important;
        opacity: 0.95 !important;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 800 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="main-header">🧠 BCI Motor Imagery Explorer</h1>', unsafe_allow_html=True)
    st.markdown("**PhysioNet Dataset | 4-Class Classification | Real-time Analysis**")

    st.sidebar.header("⚙️ Controls")
    st.sidebar.markdown("### Dataset")
    dataset_base = resolve_dataset_base()
    subjects = list_subjects(dataset_base)
    default_idx = subjects.index("S001") if "S001" in subjects else 0
    subject = st.sidebar.selectbox(
        "Subject",
        options=subjects,
        index=default_idx,
        help="Choose which subject's EDF runs to load",
    )

    st.sidebar.markdown("### Performance vs Speed")
    perf_mode = st.sidebar.selectbox(
        "Evaluation mode",
        ["Fast (3-fold, RF=50 trees)", "Full (5-fold, RF=200 trees)"],
        index=0,
        help="Fast loads much quicker; Full is slower but slightly more stable.",
    )
    if perf_mode.startswith("Full"):
        cv_splits = 5
        rf_estimators = 200
    else:
        cv_splits = 3
        rf_estimators = 50

    with st.spinner(f"Loading {subject} (EDFs → preprocess → {cv_splits}-fold CV)..."):
        epochs, preds, csp_npz = load_data_and_models(
            subject,
            dataset_base=str(dataset_base),
            cv_splits=cv_splits,
            rf_estimators=rf_estimators,
        )
        df_epochs, code_to_name = make_epoch_table(preds)

    class_names = [code_to_name[int(c)] for c in preds["class_codes"]]
    
    class_colors = {
        "left_fist": "#FF6B6B",
        "right_fist": "#4ECDC4", 
        "both_fists": "#9B59B6",
        "both_feet": "#2ECC71"
    }

    st.sidebar.markdown("### Model Selection")
    model_choice = st.sidebar.radio("Choose Classifier", ["LDA", "Random Forest"], help="Select which model's predictions to view")

    st.sidebar.markdown("### Epoch Filtering")
    filter_mode = st.sidebar.selectbox(
        "Filter by correctness",
        ["All", "Correct only", "Incorrect only"],
        help="Show all epochs, only correctly classified, or only misclassified"
    )
    class_filter = st.sidebar.multiselect(
        "Filter by true class",
        options=class_names,
        default=class_names,
        help="Select which motor imagery classes to include in the epoch browser"
    )

    st.sidebar.markdown("### Visualization Settings")
    default_chs = [ch for ch in ["C3", "Cz", "C4"] if ch in epochs.ch_names]
    time_chs = st.sidebar.multiselect(
        "Channels (time-domain)", 
        options=epochs.ch_names, 
        default=default_chs,
        help="Select EEG channels to display in the time-domain plot (C3/Cz/C4 are motor cortex regions)"
    )
    psd_ch = st.sidebar.selectbox(
        "Channel (PSD & STFT)",
        options=epochs.ch_names,
        index=epochs.ch_names.index(default_chs[0]) if default_chs else 0,
        help="Select a single channel for frequency-domain analysis"
    )

    df_view = df_epochs.copy()
    if filter_mode != "All":
        col = "correct_lda" if model_choice == "LDA" else "correct_rf"
        if filter_mode == "Correct only":
            df_view = df_view[df_view[col]]
        elif filter_mode == "Incorrect only":
            df_view = df_view[~df_view[col]]
    if class_filter:
        df_view = df_view[df_view["true_label"].isin(class_filter)]

    # KPI Cards Row (counts + CV accuracies)
    st.markdown("---")
    col_k1, col_k2, col_k3, col_k4, col_k5 = st.columns(5)
    with col_k1:
        st.metric("📦 Total (before reject)", preds["n_epochs_before_reject"], help="Epochs before artifact rejection")
    with col_k2:
        st.metric("📊 Total (after reject)", len(df_epochs), help="Epochs remaining after artifact rejection")
    with col_k3:
        st.metric("⚠️ Dropped", preds["n_epochs_dropped"], help="Epochs removed due to artifacts (>200µV)")
    with col_k4:
        st.metric("👁️ Shown (after filters)", len(df_view), help="Epochs currently available in the browser after filters")
    with col_k5:
        st.metric("🎯 CV Acc (LDA / RF)", f"{preds['acc_lda']:.1%} / {preds['acc_rf']:.1%}", help="5-fold cross-validation accuracy")
    st.markdown("---")

    if df_view.empty:
        st.warning("No epochs match the current filters.")
        return

    epoch_idx = st.slider(
        f"Epoch index (filtered: {len(df_view)} / total: {len(df_epochs)})",
        0,
        len(df_view) - 1,
        0,
        step=1,
    )
    sel_epoch = int(df_view.iloc[epoch_idx]["epoch"])

    col_left, col_right = st.columns([2, 1])

    # Prediction summary - Enhanced
    with col_right:
        st.subheader("🎯 Prediction Summary")
        row = df_epochs.iloc[sel_epoch]
        true_label = row["true_label"]
        if model_choice == "LDA":
            pred_label = row["pred_lda_label"]
            proba = preds["proba_lda"][sel_epoch]
        else:
            pred_label = row["pred_rf_label"]
            proba = preds["proba_rf"][sel_epoch]

        correct = pred_label == true_label
        status_icon = "✅" if correct else "❌"
        status_text = "Correct" if correct else "Incorrect"
        status_color = "#2ECC71" if correct else "#E74C3C"
        
        # True class display - use Streamlit's native formatting
        true_color = class_colors.get(true_label, "#95A5A6")
        st.markdown(f"**True Class:** <span style='color: {true_color}; font-size: 1.2em; font-weight: bold;'>{true_label}</span>", unsafe_allow_html=True)
        
        # Predicted class display
        pred_color = class_colors.get(pred_label, "#95A5A6")
        st.markdown(f"**Predicted ({model_choice}):** <span style='color: {pred_color}; font-size: 1.2em; font-weight: bold;'>{pred_label}</span>", unsafe_allow_html=True)
        st.markdown(f"**Status:** <span style='color: {status_color}; font-weight: bold;'>{status_icon} {status_text}</span>", unsafe_allow_html=True)
        
        # Confidence margin
        sorted_proba = np.sort(proba)[::-1]
        top_prob = sorted_proba[0]
        second_prob = sorted_proba[1] if len(sorted_proba) > 1 else 0
        margin = top_prob - second_prob
        
        st.markdown("---")
        st.markdown(f"**Confidence:** {top_prob:.1%}")
        st.markdown(f"**Decision Margin:** {margin:.1%}", help="Difference between top prediction and second-best")
        
        # Confidence bar chart with colors
        proba_dict = {code_to_name[int(c)]: proba[i] for i, c in enumerate(preds["class_codes"])}
        proba_df = pd.DataFrame({
            'Probability': list(proba_dict.values()),
            'Class': list(proba_dict.keys())
        })
        proba_df['Color'] = proba_df['Class'].map(class_colors)
        
        st.bar_chart(proba_dict, height=250)

        # Optional motor asymmetry metric (C3 vs C4 mu/beta power)
        if "C3" in epochs.ch_names and "C4" in epochs.ch_names:
            data_epoch = epochs.get_data()[sel_epoch]
            sf = epochs.info["sfreq"]
            c3_idx = epochs.ch_names.index("C3")
            c4_idx = epochs.ch_names.index("C4")
            f_c3, P_c3 = welch(data_epoch[c3_idx], sf, nperseg=min(256, data_epoch.shape[1]))
            f_c4, P_c4 = welch(data_epoch[c4_idx], sf, nperseg=min(256, data_epoch.shape[1]))

            band_mask = (f_c3 >= 8) & (f_c3 <= 30)
            mu_beta_c3 = P_c3[band_mask].mean()
            mu_beta_c4 = P_c4[band_mask].mean()
            diff = mu_beta_c3 - mu_beta_c4

            st.markdown(
                f"**C3–C4 mu/beta power diff:** {diff:.2e} (positive ⇒ C3 > C4, negative ⇒ C4 > C3)"
            )

    # Time-domain and PSD - Enhanced with insights
    with col_left:
        st.subheader("📈 Signal Analysis")
        st.caption(
            "**What you’re seeing:** "
            "Time-domain is the raw EEG waveform (µV) across time. "
            "PSD summarizes *how much power* exists at each frequency across the whole epoch. "
            "STFT shows how frequency power changes *over time* (time–frequency map)."
        )
        data = epochs.get_data()[sel_epoch]  # (n_channels, n_times)
        times = epochs.times
        sfreq = epochs.info["sfreq"]

        fig_time = plot_time_domain(data, times, epochs.ch_names, time_chs)
        if fig_time is not None:
            st.pyplot(fig_time, clear_figure=True)
            st.caption(
                "Time-domain: amplitude vs time. Use it to spot artifacts (huge spikes), "
                "and gross changes during the 0–4s motor imagery window."
            )

        fig_psd = plot_psd(data, sfreq, epochs.ch_names, psd_ch)
        if fig_psd is not None:
            st.pyplot(fig_psd, clear_figure=True)
            st.caption(
                "PSD: power vs frequency (averaged over the epoch). Motor imagery is often reflected as "
                "changes in **mu (8–13 Hz)** and **beta (13–30 Hz)** power."
            )

        fig_tf = plot_time_frequency(data, sfreq, epochs.ch_names, psd_ch)
        if fig_tf is not None:
            st.pyplot(fig_tf, clear_figure=True)
            st.caption(
                "STFT: time–frequency power map. Yellow/green = higher power, blue = lower power. "
                "If it looked ‘all blue’ before, that was usually just a scaling issue; "
                "it’s now auto-scaled robustly to show contrast."
            )

    # Tabs: CSP, global metrics, sensors/activity - Better organization
    tab_signals, tab_csp, tab_metrics, tab_sensors = st.tabs(
        ["🔍 Epoch Details", "🧠 CSP Patterns", "📊 Performance Metrics", "🗺️ Spatial Activity"]
    )

    with tab_signals:
        st.subheader("Current Epoch Details")
        st.markdown(f"**Epoch Index:** {sel_epoch} | **True Label:** {true_label} | **Predicted:** {pred_label}")
        st.markdown("---")
        
        # Show C3-C4 asymmetry metric prominently
        if "C3" in epochs.ch_names and "C4" in epochs.ch_names:
            data_epoch = epochs.get_data()[sel_epoch]
            sf = epochs.info["sfreq"]
            c3_idx = epochs.ch_names.index("C3")
            c4_idx = epochs.ch_names.index("C4")
            f_c3, P_c3 = welch(data_epoch[c3_idx], sf, nperseg=min(256, data_epoch.shape[1]))
            f_c4, P_c4 = welch(data_epoch[c4_idx], sf, nperseg=min(256, data_epoch.shape[1]))

            band_mask = (f_c3 >= 8) & (f_c3 <= 30)
            mu_beta_c3 = P_c3[band_mask].mean()
            mu_beta_c4 = P_c4[band_mask].mean()
            diff = mu_beta_c3 - mu_beta_c4
            
            col_asym1, col_asym2 = st.columns(2)
            with col_asym1:
                st.metric("C3 Power (8-30 Hz)", f"{mu_beta_c3:.2e}", help="Left motor cortex power")
            with col_asym2:
                st.metric("C4 Power (8-30 Hz)", f"{mu_beta_c4:.2e}", help="Right motor cortex power")
            
            st.info(f"**Lateralization:** {diff:.2e} (positive = left > right, negative = right > left). For {true_label}, this pattern {'matches' if ('left' in true_label and diff > 0) or ('right' in true_label and diff < 0) else 'may differ'} expected motor cortex activation.")

    with tab_csp:
        st.subheader("🧠 Common Spatial Patterns (CSP)")
        model_key = "lda" if model_choice == "LDA" else "rf"
        fig_csp = plot_csp_topomaps(csp_npz, epochs, model_key=model_key, n_components=8)
        if fig_csp is not None:
            st.pyplot(fig_csp, clear_figure=True)
            st.caption("💡 **Insight:** CSP patterns show spatial filters that maximize class separability. Each component is labeled with its dominant class. Red/blue regions indicate where the component focuses attention. Components tuned to left/right fist typically show contralateral motor cortex patterns.")

    with tab_metrics:
        st.subheader("📊 Model Performance Metrics")
        
        y_true = preds["y_true"]

        # Confusion matrices side-by-side
        col_cm1, col_cm2 = st.columns(2)
        with col_cm1:
            st.markdown("### LDA")
            st.metric("Accuracy (CV)", f"{float(preds['acc_lda']):.1%}")
            fig_cm_lda = plot_confusion(preds["cm_lda"], class_names, "LDA Confusion Matrix")
            st.pyplot(fig_cm_lda, clear_figure=True)
        with col_cm2:
            st.markdown("### Random Forest")
            st.metric("Accuracy (CV)", f"{float(preds['acc_rf']):.1%}")
            fig_cm_rf = plot_confusion(preds["cm_rf"], class_names, "RF Confusion Matrix")
            st.pyplot(fig_cm_rf, clear_figure=True)

        st.caption(
            "💡 **How to read:** Diagonal cells are correct predictions. Off-diagonal cells show which classes the model confuses."
        )

        # Detailed per-class reports
        with st.expander("Show per-class classification report (LDA)", expanded=False):
            report_lda = classification_report(
                y_true,
                preds["y_pred_lda"],
                labels=preds["class_codes"],
                target_names=class_names,
                zero_division=0,
                output_dict=True,
            )
            df_rep_lda = pd.DataFrame(report_lda).T
            st.dataframe(
                df_rep_lda.style.format(
                    {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
                ),
                use_container_width=True,
            )
        with st.expander("Show per-class classification report (Random Forest)", expanded=False):
            report_rf = classification_report(
                y_true,
                preds["y_pred_rf"],
                labels=preds["class_codes"],
                target_names=class_names,
                zero_division=0,
                output_dict=True,
            )
            df_rep_rf = pd.DataFrame(report_rf).T
            st.dataframe(
                df_rep_rf.style.format(
                    {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
                ),
                use_container_width=True,
            )

        st.markdown("### 📈 Dataset Statistics")
        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.metric("Total Epochs", len(df_epochs))
        with col_stat2:
            class_dist_all = df_epochs["true_label"].value_counts().to_dict()
            class_dist_view = df_view["true_label"].value_counts().to_dict() if "df_view" in locals() else {}

            st.write("**Class Distribution (All):**")
            for lbl, cnt in class_dist_all.items():
                color = class_colors.get(lbl, "#95A5A6")
                st.markdown(f"- <span style='color: {color}; font-weight: bold;'>{lbl}: {cnt}</span>", unsafe_allow_html=True)

            if filter_mode != "All" or (class_filter and set(class_filter) != set(class_names)):
                st.write("**Class Distribution (After Filters):**")
                for lbl, cnt in class_dist_view.items():
                    color = class_colors.get(lbl, "#95A5A6")
                    st.markdown(f"- <span style='color: {color}; font-weight: bold;'>{lbl}: {cnt}</span>", unsafe_allow_html=True)

    with tab_sensors:
        st.subheader("🗺️ Spatial Activity Maps")
        st.markdown("Visualize brain activity patterns across the scalp for the current epoch.")
        
        col_band1, col_band2 = st.columns([1, 3])
        with col_band1:
            band_label = st.selectbox(
                "Frequency Band",
                ["Mu (8–13 Hz)", "Beta (13–30 Hz)"],
                index=0,
                help="Select which frequency band to visualize"
            )
        if "Mu" in band_label:
            fmin, fmax = 8.0, 13.0
        else:
            fmin, fmax = 13.0, 30.0

        data_ep = epochs.get_data()[sel_epoch]
        times_ep = epochs.times
        sfreq_ep = epochs.info["sfreq"]
        tmin_act, tmax_act = 0.5, 3.5
        mask_t = (times_ep >= tmin_act) & (times_ep <= tmax_act)
        if not np.any(mask_t):
            st.info("Selected time window outside epoch range.")
        else:
            seg = data_ep[:, mask_t]
            band_power = compute_band_power(seg, sfreq_ep, fmin, fmax)
            if band_power is None:
                st.info("Not enough data points to compute band power for this epoch.")
            else:
                # Slightly "zoomed out" topomap: use a slightly larger sphere radius than default
                fig_act, ax = plt.subplots(figsize=(5.2, 4.4))
                mne.viz.plot_topomap(
                    band_power,
                    epochs.info,
                    axes=ax,
                    show=False,
                    cmap="viridis",
                    contours=6,
                    outlines="head",
                    extrapolate="head",
                    sphere=(0.0, 0.0, 0.0, 0.105),
                )
                ax.set_title(f"{band_label} Power Topography\n({tmin_act:.1f}–{tmax_act:.1f} s window)", fontsize=13, fontweight='bold', pad=15)
                st.pyplot(fig_act, clear_figure=True)
                st.caption(f"💡 **Insight:** Topographic map showing {band_label.lower()} power distribution. Warmer colors indicate higher power. For {true_label}, expect {'lateralized' if 'left' in true_label or 'right' in true_label else 'central'} activation patterns over motor cortex regions.")


if __name__ == "__main__":
    main()


