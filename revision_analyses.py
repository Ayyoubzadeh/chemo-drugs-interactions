#!/usr/bin/env python3
"""
Revision analyses for the chemotherapy DDI manuscript.

These checks answer the reviewer requests that the archived pair-level
cross-validation does not cover:

  * drug-disjoint and unseen-drug splits
  * scaffold-disjoint and unseen-scaffold splits
  * a pre-specified temporal hold-out (DrugBank record created on or after
    2018-01-01), which is a within-database later-record test, not an
    independent external corpus
  * precision-recall operating points, Brier score, and calibration
  * alternative negative sampling, including a chemotherapy-matched draw
    that follows the same inclusion rule as the annotated pairs
  * SHAP on held-out folds and rank stability across folds
  * block permutation and single-bit ablation
  * the chemical environments that fold into Morgan bit 356

The archived 100,000-pair matrix is rebuilt from results/dataset_meta.csv
so the new splits use the same pairs as the published comparison. The
six-model comparison and the CYP3A4 docking are not repeated.

Run:  python drug_interaction_ml.py --revision
"""

from __future__ import annotations

import gc
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

import drug_interaction_ml as dm


TEMPORAL_CUTOFF = "2018-01-01"  # pre-specified; DrugBank 5.0 era, not tuned
N_PERM = 5
SHAP_N = 250
RANDOM_SEED = 42


def _logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("DDI-REVISION")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "revision.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def _versions() -> Dict[str, str]:
    import sklearn
    out = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        import rdkit
        out["rdkit"] = rdkit.__version__
    except Exception:
        out["rdkit"] = "unavailable"
    try:
        import xgboost
        out["xgboost"] = xgboost.__version__
    except Exception:
        out["xgboost"] = "unavailable"
    try:
        import lightgbm
        out["lightgbm"] = lightgbm.__version__
    except Exception:
        out["lightgbm"] = "unavailable"
    try:
        import shap
        out["shap"] = shap.__version__
    except Exception:
        out["shap"] = "unavailable"
    return out


def load_created_dates(xml_path: Path, cache_path: Path, logger: logging.Logger) -> Dict[str, str]:
    """Map DrugBank id -> record creation date. Cached after the first scan."""
    if cache_path.exists():
        df = pd.read_csv(cache_path, dtype=str)
        logger.info(f"Loaded {len(df):,} creation dates from cache")
        return dict(zip(df["drugbank_id"], df["created"]))

    logger.info(f"Scanning {xml_path.name} for record creation dates…")
    t0 = time.time()
    dates: Dict[str, str] = {}
    pending: Optional[str] = None
    created_re = re.compile(br'created="(\d{4}-\d{2}-\d{2})"')
    id_re = re.compile(br">(DB\d+)<")
    n_lines = 0
    with open(xml_path, "rb") as fh:
        for line in fh:
            n_lines += 1
            if b"<drug " in line and b"created=" in line:
                m = created_re.search(line)
                pending = m.group(1).decode() if m else None
            elif pending and b'primary="true"' in line:
                m = id_re.search(line)
                if m:
                    dates[m.group(1).decode()] = pending
                pending = None
            if n_lines % 5_000_000 == 0:
                logger.info(f"  {n_lines/1e6:.0f}M lines, {len(dates):,} dates "
                            f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame({"drugbank_id": list(dates.keys()), "created": list(dates.values())})
    df.to_csv(cache_path, index=False)
    logger.info(f"Creation dates: {len(dates):,} in {time.time()-t0:.1f}s")
    return dates


def matrix_from_frame(
    frame: pd.DataFrame,
    feat_cache: Dict[str, dm.DrugFeatures],
    cfg: dm.Config,
    logger: logging.Logger,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    rows: List[np.ndarray] = []
    keep: List[int] = []
    d1 = frame["drug1_id"].astype(str).to_numpy()
    d2 = frame["drug2_id"].astype(str).to_numpy()
    t0 = time.time()
    for i in range(len(frame)):
        f1 = feat_cache.get(d1[i])
        f2 = feat_cache.get(d2[i])
        if f1 is None or f2 is None:
            continue
        vec = dm.pair_feature_vector(f1, f2, cfg)
        if vec is None:
            continue
        rows.append(vec)
        keep.append(i)
        if (i + 1) % 25000 == 0:
            logger.info(f"  [{label}] featurized {i+1:,}/{len(frame):,}")
    if not rows:
        raise RuntimeError(f"No feature rows for {label}")
    X = np.nan_to_num(np.vstack(rows), nan=0.0, posinf=0.0, neginf=0.0)
    kept = frame.iloc[keep].reset_index(drop=True)
    y = kept["label"].to_numpy(dtype=np.int32)
    logger.info(
        f"[{label}] {X.shape[0]:,} × {X.shape[1]:,} | "
        f"pos={int(y.sum()):,} neg={int((y==0).sum()):,} | {time.time()-t0:.1f}s"
    )
    return X, y, kept


def annotated_pair_table(
    drugs_df: pd.DataFrame,
    ixns_df: pd.DataFrame,
    feat_cache: Dict[str, dm.DrugFeatures],
) -> Tuple[pd.DataFrame, Set[str], Set[str]]:
    valid_ids = {db_id for db_id, f in feat_cache.items() if f.valid}
    chemo_ids = set(drugs_df.loc[drugs_df["is_chemo"], "drugbank_id"].astype(str))
    chemo_valid = chemo_ids & valid_ids
    d1 = ixns_df["drug1_id"].astype(str)
    d2 = ixns_df["drug2_id"].astype(str)
    mask = d1.isin(valid_ids) & d2.isin(valid_ids) & (d1.isin(chemo_valid) | d2.isin(chemo_valid))
    pos = ixns_df.loc[mask, ["drug1_id", "drug2_id", "description"]].copy()
    pos["drug1_id"] = pos["drug1_id"].astype(str)
    pos["drug2_id"] = pos["drug2_id"].astype(str)
    # Canonical order matches the original parser.
    a = pos["drug1_id"].to_numpy()
    b = pos["drug2_id"].to_numpy()
    pos["drug1_id"] = np.where(a <= b, a, b)
    pos["drug2_id"] = np.where(a <= b, b, a)
    pos = pos.drop_duplicates(["drug1_id", "drug2_id"]).reset_index(drop=True)
    pos["interaction_type"] = pos["description"].map(dm.categorise_ddi)
    pos["label"] = 1
    return pos, valid_ids, chemo_valid


def _as_pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def sample_negatives(
    n_neg: int,
    valid_ids: Sequence[str],
    chemo_valid: Set[str],
    forbid: Set[Tuple[str, str]],
    pool_mode: str,
    rng: np.random.RandomState,
) -> Set[Tuple[str, str]]:
    pool = list(valid_ids)
    neg: Set[Tuple[str, str]] = set()
    tries = 0
    max_tries = max(n_neg * 80, 1000)
    while len(neg) < n_neg and tries < max_tries:
        tries += 1
        i, j = rng.choice(len(pool), 2, replace=False)
        a, b = pool[i], pool[j]
        if pool_mode == "chemo_matched" and a not in chemo_valid and b not in chemo_valid:
            continue
        pair = _as_pair(a, b)
        if pair in forbid or pair in neg:
            continue
        neg.add(pair)
    if len(neg) < n_neg:
        raise RuntimeError(f"Only sampled {len(neg):,} / {n_neg:,} negatives ({pool_mode})")
    return neg


def build_sampled_frame(
    pos_rows: pd.DataFrame,
    n_pos: int,
    neg_pos_ratio: float,
    valid_ids: Sequence[str],
    chemo_valid: Set[str],
    forbid: Set[Tuple[str, str]],
    pool_mode: str,
    positive_sampling: str,
    rng: np.random.RandomState,
    id_to_name: Dict[str, str],
) -> pd.DataFrame:
    if n_pos > len(pos_rows):
        raise ValueError(f"n_pos={n_pos} exceeds {len(pos_rows)} annotated pairs")
    if positive_sampling == "random":
        chosen = rng.choice(len(pos_rows), n_pos, replace=False)
    elif positive_sampling == "interaction_type":
        types = pos_rows["interaction_type"].to_numpy()
        uniq, counts = np.unique(types, return_counts=True)
        raw = counts / counts.sum() * n_pos
        alloc = np.floor(raw).astype(int)
        leftover = int(n_pos - alloc.sum())
        order = np.argsort(-(raw - alloc))
        for i in range(leftover):
            alloc[order[i % len(alloc)]] += 1
        picks = []
        for u, k in zip(uniq, alloc):
            pool_idx = np.flatnonzero(types == u)
            k = min(int(k), len(pool_idx))
            if k:
                picks.append(rng.choice(pool_idx, k, replace=False))
        chosen = np.concatenate(picks) if picks else np.array([], dtype=int)
        if len(chosen) < n_pos:
            rest = np.setdiff1d(np.arange(len(pos_rows)), chosen, assume_unique=False)
            extra = rng.choice(rest, n_pos - len(chosen), replace=False)
            chosen = np.concatenate([chosen, extra])
    elif positive_sampling == "given":
        chosen = np.arange(len(pos_rows))
        if len(chosen) != n_pos:
            raise ValueError("positive_sampling='given' requires pos_rows to already be the sample")
    else:
        raise ValueError(positive_sampling)

    pos = pos_rows.iloc[np.sort(chosen)].copy()
    pos["label"] = 1
    n_neg = int(round(n_pos * neg_pos_ratio))
    # Forbid every annotated pair, not only the sampled positives.
    neg_pairs = sample_negatives(n_neg, valid_ids, chemo_valid, forbid, pool_mode, rng)
    neg = pd.DataFrame(list(neg_pairs), columns=["drug1_id", "drug2_id"])
    neg["description"] = ""
    neg["interaction_type"] = ""
    neg["label"] = 0
    frame = pd.concat([pos, neg], ignore_index=True)
    frame["drug1_name"] = frame["drug1_id"].map(id_to_name)
    frame["drug2_name"] = frame["drug2_id"].map(id_to_name)
    return frame


def _metrics(y: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y, prob)),
        "avg_precision": float(average_precision_score(y, prob)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "brier": float(brier_score_loss(y, prob)),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "prevalence": float(y.mean()),
    }
    return out


def expected_calibration_error(
    y: np.ndarray, prob: np.ndarray, n_bins: int = 10
) -> Tuple[float, List[Dict[str, float]]]:
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, float]] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (prob >= lo) & (prob <= hi)
        else:
            mask = (prob >= lo) & (prob < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(prob[mask].mean())
        freq = float(y[mask].mean())
        weight = n / len(y)
        ece += weight * abs(freq - conf)
        rows.append({
            "bin": i + 1,
            "lo": float(lo),
            "hi": float(hi),
            "n": n,
            "mean_predicted": conf,
            "fraction_positive": freq,
        })
    return float(ece), rows


def _summarize(tag: str, split: str, model: str, fold_rows: List[Dict], y_pool, p_pool) -> Dict:
    df = pd.DataFrame(fold_rows)
    row: Dict[str, object] = {
        "dataset": tag,
        "split": split,
        "model": model,
        "n_folds": int(len(df)),
    }
    for col in ("roc_auc", "avg_precision", "f1", "precision", "recall", "mcc", "brier"):
        row[f"{col}_mean"] = float(df[col].mean()) if len(df) else float("nan")
        row[f"{col}_std"] = float(df[col].std(ddof=1)) if len(df) > 1 else float("nan")
    row["n_test_mean"] = float(df["n"].mean()) if len(df) else float("nan")
    row["n_pos_test_mean"] = float(df["n_pos"].mean()) if len(df) else float("nan")
    if len(y_pool):
        ece, _ = expected_calibration_error(np.asarray(y_pool), np.asarray(p_pool))
        pooled = _metrics(np.asarray(y_pool), np.asarray(p_pool))
        row["pooled_roc_auc"] = pooled["roc_auc"]
        row["pooled_avg_precision"] = pooled["avg_precision"]
        row["pooled_brier"] = pooled["brier"]
        row["pooled_ece"] = ece
        row["pooled_n"] = pooled["n"]
        row["pooled_prevalence"] = pooled["prevalence"]
    return row


def _fit_predict(cfg: dm.Config, model_name: str, Xtr, ytr, Xte):
    model = dm.get_model_zoo(cfg)[model_name]
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    return model, prob


def _usable(ytr, yte, min_class: int = 40) -> bool:
    return (
        len(np.unique(ytr)) > 1 and len(np.unique(yte)) > 1
        and int(yte.sum()) >= min_class and int((yte == 0).sum()) >= min_class
        and int(ytr.sum()) >= min_class and int((ytr == 0).sum()) >= min_class
    )


def iter_pair_folds(y: np.ndarray, n_folds: int, seed: int):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        yield k, tr, te


def assign_entity_folds(
    entities: Sequence[str], n_folds: int, seed: int
) -> Dict[str, int]:
    rng = np.random.RandomState(seed)
    order = np.array(sorted(set(entities)))
    rng.shuffle(order)
    return {ent: int(i % n_folds) for i, ent in enumerate(order)}


def iter_entity_folds(
    meta: pd.DataFrame,
    entity_of: Dict[str, str],
    n_folds: int,
    seed: int,
    mode: str,
):
    """
    mode 'both_unseen': test pairs whose two entities are both in the held-out
    fold; training pairs use neither held-out entity.
    mode 'one_unseen': test pairs with exactly one held-out entity.
    """
    drugs = sorted(set(meta["drug1_id"].astype(str)) | set(meta["drug2_id"].astype(str)))
    missing = [d for d in drugs if d not in entity_of]
    if missing:
        raise KeyError(f"{len(missing)} drugs have no entity assignment")
    fold_of = assign_entity_folds([entity_of[d] for d in drugs], n_folds, seed)
    e1 = meta["drug1_id"].astype(str).map(lambda d: fold_of[entity_of[d]]).to_numpy()
    e2 = meta["drug2_id"].astype(str).map(lambda d: fold_of[entity_of[d]]).to_numpy()
    d1 = meta["drug1_id"].astype(str).to_numpy()
    d2 = meta["drug2_id"].astype(str).to_numpy()
    for k in range(n_folds):
        in1 = e1 == k
        in2 = e2 == k
        if mode == "both_unseen":
            test = in1 & in2
        elif mode == "one_unseen":
            test = in1 ^ in2
        else:
            raise ValueError(mode)
        train = (~in1) & (~in2)
        tr = np.flatnonzero(train)
        te = np.flatnonzero(test)
        test_drugs = set(d1[te]) | set(d2[te]) if len(te) else set()
        train_drugs = set(d1[tr]) | set(d2[tr]) if len(tr) else set()
        held_drugs = set()
        if len(te):
            if mode == "both_unseen":
                held_drugs = test_drugs
            else:
                # The held-out entity is the one assigned to fold k.
                for drug in test_drugs:
                    if fold_of[entity_of[drug]] == k:
                        held_drugs.add(drug)
        overlap = held_drugs & train_drugs
        yield k, tr, te, len(overlap)


def _shap_matrix(sv) -> np.ndarray:
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    if hasattr(sv, "values"):
        sv = sv.values
    arr = np.asarray(sv)
    if arr.ndim == 3:
        if arr.shape[-1] == 2:
            arr = arr[:, :, 1]
        elif arr.shape[0] == 2:
            arr = arr[1]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP shape {arr.shape}")
    return arr


def _sample_idx(y: np.ndarray, n: int, rng: np.random.RandomState) -> np.ndarray:
    n = min(n, len(y))
    if n >= len(y):
        return np.arange(len(y))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = min(len(pos), max(1, int(round(n * float(y.mean())))))
    n_neg = min(len(neg), n - n_pos)
    if n_pos + n_neg < n and len(pos) > n_pos:
        n_pos = min(len(pos), n - n_neg)
    take = np.concatenate([
        rng.choice(pos, n_pos, replace=False) if n_pos else np.array([], dtype=int),
        rng.choice(neg, n_neg, replace=False) if n_neg else np.array([], dtype=int),
    ])
    rng.shuffle(take)
    return take


def _mean_abs_shap(model, X_rows: np.ndarray) -> np.ndarray:
    import shap
    scaler = model.named_steps.get("scl")
    clf = model.named_steps["clf"]
    xs = scaler.transform(X_rows) if scaler is not None else X_rows
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(xs)
    return np.abs(_shap_matrix(sv)).mean(axis=0)


def feature_blocks(names: Sequence[str]) -> Dict[str, np.ndarray]:
    def idx(pred: Callable[[str], bool]) -> np.ndarray:
        return np.array([i for i, n in enumerate(names) if pred(n)], dtype=int)

    return {
        "MorganAND_356": idx(lambda n: n == "MorganAND_356"),
        "MorganAND": idx(lambda n: n.startswith("MorganAND_")),
        "Morgan_all": idx(lambda n: n.startswith("Morgan")),
        "MACCS_all": idx(lambda n: n.startswith("MACCS")),
        "physicochemical": idx(lambda n: n.startswith("Desc")),
        "partial_charge": idx(lambda n: "PartialCharge" in n),
        "Tanimoto": idx(lambda n: n.startswith("Tanimoto")),
    }


def _block_permutation(
    model, Xte, yte, blocks: Dict[str, np.ndarray], rng: np.random.RandomState, n_perm: int
) -> List[Dict[str, float]]:
    base = float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
    rows = []
    for name, cols in blocks.items():
        if len(cols) == 0:
            continue
        drops = []
        zero_scores = []
        for _ in range(n_perm):
            xp = Xte.copy()
            perm = rng.permutation(len(xp))
            xp[:, cols] = Xte[perm][:, cols]
            drops.append(base - float(roc_auc_score(yte, model.predict_proba(xp)[:, 1])))
        xz = Xte.copy()
        xz[:, cols] = 0.0
        zero_delta = base - float(roc_auc_score(yte, model.predict_proba(xz)[:, 1]))
        zero_scores.append(zero_delta)
        rows.append({
            "block": name,
            "n_features": int(len(cols)),
            "baseline_auc": base,
            "perm_delta_auc_mean": float(np.mean(drops)),
            "perm_delta_auc_std": float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0,
            "zero_delta_auc": float(zero_delta),
        })
    return rows


def run_pair_evaluation(
    X, y, cfg: dm.Config, logger: logging.Logger,
    tag: str, model_name: str = "XGBoost",
    do_shap: bool = False, do_ablation: bool = False,
    feat_names: Optional[Sequence[str]] = None,
) -> Dict:
    logger.info(f"\n--- {tag} | pair-stratified {cfg.cv_folds}-fold | {model_name} ---")
    fold_rows = []
    oof = np.full(len(y), np.nan)
    shap_test: List[np.ndarray] = []
    shap_train: List[np.ndarray] = []
    abl_rows: List[Dict] = []
    blocks = feature_blocks(feat_names) if feat_names is not None else {}
    rng = np.random.RandomState(cfg.random_seed)
    t0 = time.time()
    for k, tr, te in iter_pair_folds(y, cfg.cv_folds, cfg.random_seed):
        model, prob = _fit_predict(cfg, model_name, X[tr], y[tr], X[te])
        oof[te] = prob
        m = _metrics(y[te], prob)
        m["fold"] = k + 1
        fold_rows.append(m)
        logger.info(
            f"    fold {k+1}: AUC={m['roc_auc']:.4f}  AP={m['avg_precision']:.4f}  "
            f"Brier={m['brier']:.4f}  P={m['precision']:.3f}  R={m['recall']:.3f}"
        )
        if do_ablation:
            part = _block_permutation(model, X[te], y[te], blocks, rng, N_PERM)
            for r in part:
                r["fold"] = k + 1
                r["dataset"] = tag
            abl_rows.extend(part)
        if do_shap and dm.SHAP_OK:
            try:
                te_s = _sample_idx(y[te], SHAP_N, rng)
                tr_s = _sample_idx(y[tr], SHAP_N, rng)
                shap_test.append(_mean_abs_shap(model, X[te][te_s]))
                shap_train.append(_mean_abs_shap(model, X[tr][tr_s]))
                logger.info(f"    fold {k+1}: held-out and training SHAP done")
            except Exception as exc:
                logger.warning(f"    fold {k+1}: SHAP failed ({exc})")
        del model
        gc.collect()
    summary = _summarize(tag, "pair_stratified", model_name, fold_rows, y, oof)
    summary["cv_time_s"] = round(time.time() - t0, 1)
    logger.info(
        f"  mean AUC={summary['roc_auc_mean']:.4f} ± {summary['roc_auc_std']:.4f}  "
        f"AP={summary['avg_precision_mean']:.4f}  ECE={summary['pooled_ece']:.4f}  "
        f"({summary['cv_time_s']}s)"
    )
    return {
        "summary": summary,
        "folds": fold_rows,
        "oof": oof,
        "shap_test": shap_test,
        "shap_train": shap_train,
        "ablation": abl_rows,
    }


def run_mask_evaluation(
    X, y, meta, cfg: dm.Config, logger: logging.Logger,
    tag: str, split: str, folds: Iterable, model_name: str = "XGBoost",
) -> Dict:
    logger.info(f"\n--- {tag} | {split} | {model_name} ---")
    fold_rows = []
    y_pool: List[np.ndarray] = []
    p_pool: List[np.ndarray] = []
    t0 = time.time()
    for item in folds:
        k, tr, te = item[0], item[1], item[2]
        overlap = item[3] if len(item) > 3 else None
        if not _usable(y[tr], y[te]):
            logger.info(
                f"    fold {k+1}: skipped (train {len(tr):,}, test {len(te):,}, "
                f"test pos {int(y[te].sum()) if len(te) else 0})"
            )
            continue
        if overlap:
            logger.warning(f"    fold {k+1}: held-out drugs overlapping training = {overlap}")
        _, prob = _fit_predict(cfg, model_name, X[tr], y[tr], X[te])
        m = _metrics(y[te], prob)
        m["fold"] = k + 1
        m["n_train"] = int(len(tr))
        m["heldout_overlap"] = int(overlap or 0)
        fold_rows.append(m)
        y_pool.append(y[te])
        p_pool.append(prob)
        logger.info(
            f"    fold {k+1}: n_test={m['n']:,} pos={m['n_pos']:,}  "
            f"AUC={m['roc_auc']:.4f}  AP={m['avg_precision']:.4f}  "
            f"Brier={m['brier']:.4f}"
        )
        gc.collect()
    y_cat = np.concatenate(y_pool) if y_pool else np.array([])
    p_cat = np.concatenate(p_pool) if p_pool else np.array([])
    summary = _summarize(tag, split, model_name, fold_rows, y_cat, p_cat)
    summary["cv_time_s"] = round(time.time() - t0, 1)
    if fold_rows:
        logger.info(
            f"  mean AUC={summary['roc_auc_mean']:.4f}  "
            f"AP={summary['avg_precision_mean']:.4f}  "
            f"ECE={summary.get('pooled_ece', float('nan')):.4f}"
        )
    else:
        logger.warning("  no usable folds")
    return {"summary": summary, "folds": fold_rows, "y": y_cat, "p": p_cat}


def prevalence_shift(y, prob, ratios: Sequence[float], seed: int, n_repeat: int = 10) -> List[Dict]:
    """
    Re-score the same out-of-fold probabilities at a rarer positive rate.

    The archived sample has more positives than a 1:10 or 1:30 draw can keep.
    When there are not enough negatives to thin, positives are thinned instead.
    """
    y = np.asarray(y)
    prob = np.asarray(prob)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rows = []
    rng = np.random.RandomState(seed)
    for ratio in ratios:
        if len(neg) >= ratio * len(pos):
            n_pos, n_neg = len(pos), int(round(len(pos) * ratio))
        else:
            n_neg = len(neg)
            n_pos = int(len(neg) / ratio)
        if n_pos < 50 or n_neg < 50:
            continue
        aucs, aps, precs, brs = [], [], [], []
        for _ in range(n_repeat):
            take_pos = rng.choice(pos, n_pos, replace=False)
            take_neg = rng.choice(neg, n_neg, replace=False)
            idx = np.concatenate([take_pos, take_neg])
            m = _metrics(y[idx], prob[idx])
            aucs.append(m["roc_auc"])
            aps.append(m["avg_precision"])
            precs.append(m["precision"])
            brs.append(m["brier"])
        rows.append({
            "neg_pos_ratio": ratio,
            "prevalence": float(n_pos / (n_pos + n_neg)),
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs, ddof=1)),
            "avg_precision_mean": float(np.mean(aps)),
            "avg_precision_std": float(np.std(aps, ddof=1)),
            "precision_at_0.5_mean": float(np.mean(precs)),
            "precision_at_0.5_std": float(np.std(precs, ddof=1)),
            "brier_mean": float(np.mean(brs)),
        })
    return rows


def murcko_map(drugs_df: pd.DataFrame, needed: Set[str], logger: logging.Logger) -> Dict[str, str]:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    smiles = dict(zip(drugs_df["drugbank_id"].astype(str), drugs_df["smiles"]))
    out: Dict[str, str] = {}
    n_acyclic = 0
    for drug in needed:
        smi = smiles.get(drug)
        if not isinstance(smi, str) or not smi or smi == "nan":
            out[drug] = f"NOSMILES:{drug}"
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out[drug] = f"INVALID:{drug}"
            continue
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaf = ""
        if not scaf:
            n_acyclic += 1
            out[drug] = "ACYCLIC:" + Chem.MolToSmiles(mol)
        else:
            out[drug] = scaf
    logger.info(
        f"Scaffolds: {len(set(out.values())):,} for {len(out):,} drugs "
        f"({n_acyclic:,} acyclic, each kept as its own group)"
    )
    return out


def _env_key(mol, atom_idx: int, radius: int) -> str:
    from rdkit import Chem
    atom = mol.GetAtomWithIdx(int(atom_idx))
    if radius <= 0:
        return f"{atom.GetSymbol()}|r0"
    try:
        bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(atom_idx))
        if not bonds:
            return f"{atom.GetSymbol()}|r{radius}"
        amap: Dict[int, int] = {}
        sub = Chem.PathToSubmol(mol, bonds, atomMap=amap)
        root = amap.get(int(atom_idx), 0)
        smi = Chem.MolToSmiles(sub, rootedAtAtom=root)
        return f"{smi}|r{radius}"
    except Exception:
        return f"{atom.GetSymbol()}|r{radius}|unparsed"


def map_morgan_bit(
    drugs_df: pd.DataFrame,
    feat_cache: Dict[str, dm.DrugFeatures],
    bit: int,
    cfg: dm.Config,
    logger: logging.Logger,
) -> pd.DataFrame:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator as rfg

    logger.info(f"\nMapping folded Morgan bit {bit} (radius {cfg.morgan_radius}, {cfg.morgan_nbits} bits)")
    gen = rfg.GetMorganGenerator(radius=cfg.morgan_radius, fpSize=cfg.morgan_nbits)
    smiles = dict(zip(drugs_df["drugbank_id"].astype(str), drugs_df["smiles"]))
    names = dict(zip(drugs_df["drugbank_id"].astype(str), drugs_df["name"]))
    counts: Dict[str, int] = {}
    examples: Dict[str, List[str]] = {}
    n_on = 0
    n_seen = 0
    for drug_id, feat in feat_cache.items():
        if not feat.valid or feat.morgan_fp is None:
            continue
        n_seen += 1
        if feat.morgan_fp[bit] < 0.5:
            continue
        n_on += 1
        smi = smiles.get(str(drug_id))
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ao = rfg.AdditionalOutput()
        ao.AllocateBitInfoMap()
        gen.GetFingerprint(mol, additionalOutput=ao)
        info = ao.GetBitInfoMap()
        hits = list(info.get(bit, []))
        if not hits:
            key = "COLLISION_ONLY"
            counts[key] = counts.get(key, 0) + 1
            continue
        # One molecule can set the bit from several atoms; count each environment once per drug.
        seen_local = set()
        for atom_idx, radius in hits:
            key = _env_key(mol, int(atom_idx), int(radius))
            if key in seen_local:
                continue
            seen_local.add(key)
            counts[key] = counts.get(key, 0) + 1
            examples.setdefault(key, [])
            if len(examples[key]) < 5:
                examples[key].append(str(names.get(str(drug_id), drug_id)))
    rows = []
    for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        smi, _, radius = key.partition("|")
        rows.append({
            "bit": bit,
            "environment": smi,
            "radius_token": radius,
            "n_drugs": n,
            "example_drugs": "; ".join(examples.get(key, [])),
        })
    logger.info(
        f"Bit {bit} is on in {n_on:,}/{n_seen:,} featurized drugs and collapses "
        f"{len(rows):,} distinct atom environments"
    )
    if rows:
        logger.info("Top environments:")
        for r in rows[:8]:
            logger.info(f"  {r['n_drugs']:5d}  {r['environment']} ({r['radius_token']})  e.g. {r['example_drugs']}")
    return pd.DataFrame(rows)


def _shap_tables(feat_names: Sequence[str], pack: Dict, tag: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test = pack["shap_test"]
    train = pack["shap_train"]
    if len(test) < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    T = np.vstack(test)
    R = np.vstack(train) if len(train) == len(test) else None
    fold_df = pd.DataFrame(T.T, columns=[f"heldout_fold_{i+1}" for i in range(T.shape[0])])
    fold_df.insert(0, "feature", list(feat_names))
    fold_df.insert(0, "dataset", tag)
    if R is not None:
        for i in range(R.shape[0]):
            fold_df[f"train_fold_{i+1}"] = R[i]
    mean = T.mean(axis=0)
    std = T.std(axis=0, ddof=1)
    order = np.argsort(-mean)
    top = []
    for rank, j in enumerate(order[:30], start=1):
        top.append({
            "dataset": tag,
            "feature": feat_names[j],
            "mean_abs_shap_heldout": float(mean[j]),
            "std_abs_shap_heldout": float(std[j]),
            "mean_rank": float(rank),
        })
    # Rank in every fold for the union of each fold's top 20, reported for the global top 30.
    corr_rows = []
    for a in range(len(test)):
        for b in range(a + 1, len(test)):
            rho, p = spearmanr(test[a], test[b])
            corr_rows.append({
                "dataset": tag, "comparison": f"heldout_fold_{a+1}_vs_{b+1}",
                "spearman_rho": float(rho), "p_value": float(p),
            })
        if R is not None:
            rho, p = spearmanr(train[a], test[a])
            corr_rows.append({
                "dataset": tag, "comparison": f"train_vs_heldout_fold_{a+1}",
                "spearman_rho": float(rho), "p_value": float(p),
            })
    return fold_df, pd.DataFrame(top), pd.DataFrame(corr_rows)


def plot_validation(df: pd.DataFrame, path: Path, logger: logging.Logger) -> None:
    if not dm.PLOT_OK:
        return
    import matplotlib.pyplot as plt
    sub = df[(df["model"] == "XGBoost")].copy()
    if sub.empty:
        return
    sub["label"] = sub["dataset"].map({
        "original": "Original negatives",
        "chemo_matched": "Chemo-matched negatives",
    }).fillna(sub["dataset"]) + "\n" + sub["split"].str.replace("_", " ")
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(sub))
    ax.bar(x - 0.18, sub["roc_auc_mean"], width=0.36, label="ROC-AUC", color="#2c7fb8")
    ax.bar(x + 0.18, sub["avg_precision_mean"], width=0.36, label="Average precision", color="#f03b20")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"], rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("XGBoost under pair, drug, scaffold, and temporal splits")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved {path}")


def plot_calibration(y, prob, path: Path, title: str, logger: logging.Logger) -> None:
    if not dm.PLOT_OK:
        return
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    frac, mean = calibration_curve(y, prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="0.5", label="Ideal")
    ax.plot(mean, frac, marker="o", color="#2c7fb8", label="XGBoost")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of annotated pairs")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved {path}")


def strict_suite(X, y, meta, cfg, logger, tag, scaffolds, dates, model_name="XGBoost") -> List[Dict]:
    drug_of = {d: d for d in set(meta["drug1_id"].astype(str)) | set(meta["drug2_id"].astype(str))}
    specs = [
        ("unseen_drug", iter_entity_folds(meta, drug_of, cfg.cv_folds, cfg.random_seed, "one_unseen")),
        ("drug_disjoint", iter_entity_folds(meta, drug_of, cfg.cv_folds, cfg.random_seed, "both_unseen")),
        ("unseen_scaffold", iter_entity_folds(meta, scaffolds, cfg.cv_folds, cfg.random_seed, "one_unseen")),
        ("scaffold_disjoint", iter_entity_folds(meta, scaffolds, cfg.cv_folds, cfg.random_seed, "both_unseen")),
    ]
    rows = []
    for name, folds in specs:
        pack = run_mask_evaluation(X, y, meta, cfg, logger, tag, name, folds, model_name)
        rows.append(pack["summary"])
    rows.append(temporal_split(X, y, meta, cfg, logger, tag, dates, model_name))
    return rows


def temporal_split(X, y, meta, cfg, logger, tag, dates, model_name) -> Dict:
    d1 = meta["drug1_id"].astype(str).to_numpy()
    d2 = meta["drug2_id"].astype(str).to_numpy()
    c1 = np.array([dates.get(d) for d in d1], dtype=object)
    c2 = np.array([dates.get(d) for d in d2], dtype=object)
    known = np.array([(a is not None and b is not None) for a, b in zip(c1, c2)])
    new1 = np.array([(a is not None and a >= TEMPORAL_CUTOFF) for a in c1])
    new2 = np.array([(b is not None and b >= TEMPORAL_CUTOFF) for b in c2])
    train = np.flatnonzero(known & ~new1 & ~new2)
    one = np.flatnonzero(known & (new1 ^ new2))
    both = np.flatnonzero(known & new1 & new2)
    logger.info(
        f"\n--- {tag} | temporal cutoff {TEMPORAL_CUTOFF} | "
        f"train={len(train):,} one-new={len(one):,} both-new={len(both):,} "
        f"undated pairs dropped={int((~known).sum()):,} ---"
    )
    fold_rows = []
    y_pool, p_pool = [], []
    # Report both test definitions. Training set is the pre-cutoff pairs.
    for label, te in (("temporal_one_new", one), ("temporal_both_new", both)):
        if not _usable(y[train], y[te], min_class=25):
            logger.info(f"    {label}: skipped (n_test={len(te):,}, pos={int(y[te].sum()) if len(te) else 0})")
            continue
        _, prob = _fit_predict(cfg, model_name, X[train], y[train], X[te])
        m = _metrics(y[te], prob)
        m["fold"] = 1
        m["n_train"] = int(len(train))
        fold_rows_one = [m]
        summary = _summarize(tag, label, model_name, fold_rows_one, y[te], prob)
        logger.info(
            f"    {label}: AUC={m['roc_auc']:.4f}  AP={m['avg_precision']:.4f}  "
            f"Brier={m['brier']:.4f}  n={m['n']:,}"
        )
        fold_rows.append(summary)
        y_pool.append(y[te])
        p_pool.append(prob)
    if not fold_rows:
        return _summarize(tag, "temporal", model_name, [], [], [])
    # Caller expects one summary per split; return the one-new row if present,
    # and the both-new row is appended by expanding below. Here return a list
    # via a sentinel consumed by the caller. Keep a single dict if only one.
    if len(fold_rows) == 1:
        return fold_rows[0]
    fold_rows[0]["_extra_summaries"] = fold_rows[1:]
    return fold_rows[0]


def _flatten_summaries(rows: List[Dict]) -> List[Dict]:
    out = []
    for row in rows:
        extra = row.pop("_extra_summaries", [])
        out.append(row)
        out.extend(extra)
    return out


def main() -> None:
    cfg = dm.Config()
    cfg.random_seed = RANDOM_SEED
    out = Path(cfg.output_dir) / "revision"
    logger = _logger(out)
    dm._build_desc_registry()
    if not dm.RDKIT_OK or not dm.XGB_OK:
        logger.error("RDKit and XGBoost are required for the revision analyses")
        sys.exit(1)

    versions = _versions()
    logger.info("Revision analyses | " + "  ".join(f"{k}={v}" for k, v in versions.items()))
    logger.info(f"Random seed = {cfg.random_seed}; temporal cutoff = {TEMPORAL_CUTOFF}")

    t_all = time.time()
    dates = load_created_dates(
        Path(cfg.drugbank_xml), Path(cfg.cache_dir) / "drug_created.csv", logger
    )
    drugs_df, ixns_df = dm.parse_drugbank(cfg, logger)
    drugs_df["drugbank_id"] = drugs_df["drugbank_id"].astype(str)
    feat_cache = dm.build_feature_cache(drugs_df, cfg, logger)
    id_to_name = dict(zip(drugs_df["drugbank_id"], drugs_df["name"]))

    meta_path = Path(cfg.output_dir) / "dataset_meta.csv"
    meta0 = pd.read_csv(meta_path, dtype={"drug1_id": str, "drug2_id": str})
    logger.info(f"Archived matrix metadata: {len(meta0):,} rows")
    X0, y0, meta0 = matrix_from_frame(meta0, feat_cache, cfg, logger, "original")

    pos_table, valid_ids, chemo_valid = annotated_pair_table(drugs_df, ixns_df, feat_cache)
    forbid = set(zip(pos_table["drug1_id"], pos_table["drug2_id"]))
    logger.info(
        f"Annotated chemo-associated pairs with features: {len(forbid):,}; "
        f"valid drugs={len(valid_ids):,}; chemo with features={len(chemo_valid):,}"
    )
    n_c, n_v = len(chemo_valid), len(valid_ids)
    n_universe = n_c * (n_v - n_c) + n_c * (n_c - 1) // 2
    n_all_pairs = n_v * (n_v - 1) // 2

    neg_mask = y0 == 0
    neg_pairs = list(zip(meta0.loc[neg_mask, "drug1_id"], meta0.loc[neg_mask, "drug2_id"]))
    n_leaked = sum(1 for p in neg_pairs if _as_pair(*p) in forbid)
    n_neg_chemo = 0
    for a, b in neg_pairs:
        if a in chemo_valid or b in chemo_valid:
            n_neg_chemo += 1
    audit = {
        "n_valid_drugs": n_v,
        "n_chemo_valid": n_c,
        "n_annotated_pairs": int(len(forbid)),
        "chemo_pair_universe": int(n_universe),
        "annotation_prevalence_in_chemo_universe": float(len(forbid) / n_universe),
        "all_pair_universe": int(n_all_pairs),
        "original_negatives": int(neg_mask.sum()),
        "original_negatives_that_are_annotated": int(n_leaked),
        "original_negatives_with_a_chemo_drug": int(n_neg_chemo),
        "fraction_original_negatives_with_a_chemo_drug": float(n_neg_chemo / max(1, int(neg_mask.sum()))),
    }
    logger.info("Sampling audit: " + json.dumps(audit))
    with open(out / "sampling_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    feat_names = dm.feature_names(cfg)
    if len(feat_names) != X0.shape[1]:
        raise RuntimeError(f"Feature name length {len(feat_names)} != {X0.shape[1]}")

    summaries: List[Dict] = []
    pair0 = run_pair_evaluation(
        X0, y0, cfg, logger, "original", "XGBoost",
        do_shap=True, do_ablation=True, feat_names=feat_names,
    )
    summaries.append(pair0["summary"])
    ece0, bins0 = expected_calibration_error(y0, pair0["oof"])
    pd.DataFrame(bins0).assign(dataset="original").to_csv(out / "calibration_bins_original.csv", index=False)
    plot_calibration(
        y0, pair0["oof"], out / "calibration_original.png",
        "Calibration, original sample, pair-level out-of-fold", logger,
    )
    shift0 = prevalence_shift(y0, pair0["oof"], ratios=(3, 10, 30), seed=cfg.random_seed)
    for r in shift0:
        r["dataset"] = "original"
        r["scores_from"] = "pair_stratified_oof_trained_at_1to3"

    needed = set(meta0["drug1_id"].astype(str)) | set(meta0["drug2_id"].astype(str))
    scaffolds = murcko_map(drugs_df, needed, logger)
    summaries.extend(strict_suite(X0, y0, meta0, cfg, logger, "original", scaffolds, dates))
    if dm.LGB_OK:
        drug_of = {d: d for d in needed}
        lgb_pack = run_mask_evaluation(
            X0, y0, meta0, cfg, logger, "original", "drug_disjoint",
            iter_entity_folds(meta0, drug_of, cfg.cv_folds, cfg.random_seed, "both_unseen"),
            "LightGBM",
        )
        summaries.append(lgb_pack["summary"])

    # Chemotherapy-matched negatives on the same 25,000 annotated pairs.
    pos0 = meta0.loc[y0 == 1, ["drug1_id", "drug2_id", "description", "interaction_type"]].copy()
    pos0["label"] = 1
    rng = np.random.RandomState(cfg.random_seed)
    matched_frame = build_sampled_frame(
        pos0, n_pos=len(pos0), neg_pos_ratio=3.0,
        valid_ids=sorted(valid_ids), chemo_valid=chemo_valid, forbid=forbid,
        pool_mode="chemo_matched", positive_sampling="given", rng=rng,
        id_to_name=id_to_name,
    )
    Xm, ym, metam = matrix_from_frame(matched_frame, feat_cache, cfg, logger, "chemo_matched_25k_r3")
    pair_m = run_pair_evaluation(
        Xm, ym, cfg, logger, "chemo_matched", "XGBoost",
        do_shap=True, do_ablation=True, feat_names=feat_names,
    )
    summaries.append(pair_m["summary"])
    _, bins_m = expected_calibration_error(ym, pair_m["oof"])
    pd.DataFrame(bins_m).assign(dataset="chemo_matched").to_csv(
        out / "calibration_bins_chemo_matched.csv", index=False
    )
    plot_calibration(
        ym, pair_m["oof"], out / "calibration_chemo_matched.png",
        "Calibration, chemo-matched sample, pair-level out-of-fold", logger,
    )
    shift_m = prevalence_shift(ym, pair_m["oof"], ratios=(3, 10, 30), seed=cfg.random_seed)
    for r in shift_m:
        r["dataset"] = "chemo_matched"
        r["scores_from"] = "pair_stratified_oof_trained_at_1to3"
    needed_m = set(metam["drug1_id"].astype(str)) | set(metam["drug2_id"].astype(str))
    missing_scaf = needed_m - set(scaffolds)
    if missing_scaf:
        scaffolds.update(murcko_map(drugs_df, missing_scaf, logger))
    summaries.extend(strict_suite(Xm, ym, metam, cfg, logger, "chemo_matched", scaffolds, dates))

    # Alternative draws. Positives are re-sampled from the full annotated table
    # except where noted. Every negative draw excludes all annotated pairs.
    sampling_rows: List[Dict] = []
    designs = [
        ("pos25000_ratio1_matched", 25000, 1.0, "random", RANDOM_SEED, "chemo_matched"),
        ("pos8000_ratio10_matched", 8000, 10.0, "random", RANDOM_SEED, "chemo_matched"),
        ("pos5000_ratio3_matched", 5000, 3.0, "random", RANDOM_SEED, "chemo_matched"),
        ("pos10000_ratio3_matched", 10000, 3.0, "random", RANDOM_SEED, "chemo_matched"),
        ("pos25000_ratio3_matched_seed49", 25000, 3.0, "random", 49, "chemo_matched"),
        ("pos25000_ratio3_stratified_type", 25000, 3.0, "interaction_type", RANDOM_SEED, "chemo_matched"),
        ("pos25000_ratio3_alldrug_exclude_known", 25000, 3.0, "random", RANDOM_SEED, "all_drugs"),
    ]
    for name, n_pos, ratio, how, seed, pool in designs:
        logger.info(f"\n=== Sampling design {name} ===")
        cfg_i = dm.Config()
        cfg_i.random_seed = seed
        cfg_i.neg_pos_ratio = ratio
        rng_i = np.random.RandomState(seed)
        frame = build_sampled_frame(
            pos_table, n_pos, ratio, sorted(valid_ids), chemo_valid, forbid,
            pool, how, rng_i, id_to_name,
        )
        Xs, ys, _ = matrix_from_frame(frame, feat_cache, cfg_i, logger, name)
        pack = run_pair_evaluation(Xs, ys, cfg_i, logger, name, "XGBoost")
        row = pack["summary"]
        row["design"] = name
        row["n_pos_requested"] = n_pos
        row["neg_pos_ratio"] = ratio
        row["positive_sampling"] = how
        row["negative_pool"] = pool
        row["seed"] = seed
        sampling_rows.append(row)
        del Xs, ys, frame, pack
        gc.collect()

    summaries = _flatten_summaries(summaries)
    # The matched 25k/3 design is already in summaries as chemo_matched pair CV.
    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(out / "validation_splits.csv", index=False)
    pd.DataFrame(sampling_rows).to_csv(out / "sampling_sensitivity.csv", index=False)
    pd.DataFrame(shift0 + shift_m).to_csv(out / "prevalence_shift.csv", index=False)

    shap_fold_frames = []
    shap_top_frames = []
    shap_corr_frames = []
    for tag, pack in (("original", pair0), ("chemo_matched", pair_m)):
        fold_df, top_df, corr_df = _shap_tables(feat_names, pack, tag)
        if not fold_df.empty:
            shap_fold_frames.append(fold_df)
            shap_top_frames.append(top_df)
            shap_corr_frames.append(corr_df)
    if shap_fold_frames:
        pd.concat(shap_fold_frames, ignore_index=True).to_csv(out / "shap_fold_importance.csv", index=False)
        pd.concat(shap_top_frames, ignore_index=True).to_csv(out / "shap_heldout_top.csv", index=False)
        pd.concat(shap_corr_frames, ignore_index=True).to_csv(out / "shap_stability.csv", index=False)
    abl = pd.DataFrame(pair0["ablation"] + pair_m["ablation"])
    if not abl.empty:
        abl.to_csv(out / "ablation_folds.csv", index=False)
        agg = (
            abl.groupby(["dataset", "block", "n_features"], as_index=False)
            .agg(
                baseline_auc=("baseline_auc", "mean"),
                perm_delta_auc_mean=("perm_delta_auc_mean", "mean"),
                perm_delta_auc_std=("perm_delta_auc_mean", "std"),
                zero_delta_auc_mean=("zero_delta_auc", "mean"),
                zero_delta_auc_std=("zero_delta_auc", "std"),
            )
        )
        agg.to_csv(out / "ablation_summary.csv", index=False)
        logger.info("\nAblation (mean AUC drop when the block is permuted):\n" + agg.to_string(index=False))

    bit_df = map_morgan_bit(drugs_df, feat_cache, bit=356, cfg=cfg, logger=logger)
    bit_df.to_csv(out / "morgan_bit_356_environments.csv", index=False)
    # Bit activation on the archived matrix, column MorganAND_356.
    bit_col = feat_names.index("MorganAND_356")
    bit_on = X0[:, bit_col] > 0.5
    bit_stats = {
        "feature": "MorganAND_356",
        "column_index": int(bit_col),
        "fraction_pairs_bit_on": float(bit_on.mean()),
        "fraction_annotated_pairs_bit_on": float(bit_on[y0 == 1].mean()),
        "fraction_unannotated_pairs_bit_on": float(bit_on[y0 == 0].mean()),
        "n_distinct_environments": int(len(bit_df)),
    }
    with open(out / "morgan_bit_356_summary.json", "w", encoding="utf-8") as fh:
        json.dump(bit_stats, fh, indent=2)
    logger.info("Bit 356 on the archived matrix: " + json.dumps(bit_stats))

    xgb_only = sum_df[sum_df["model"] == "XGBoost"].copy()
    plot_validation(xgb_only, out / "validation_splits.png", logger)

    repro = {
        "random_seed": cfg.random_seed,
        "temporal_cutoff": TEMPORAL_CUTOFF,
        "temporal_cutoff_meaning": (
            "DrugBank record creation date. Pairs in which both records were "
            "created before this date are the training slice. This is a "
            "within-DrugBank curation-time hold-out, not an external dataset."
        ),
        "morgan_radius": cfg.morgan_radius,
        "morgan_nbits": cfg.morgan_nbits,
        "use_rdkit_fp": cfg.use_rdkit_fp,
        "cv_folds": cfg.cv_folds,
        "decision_threshold": 0.5,
        "scaler": "RobustScaler inside the sklearn Pipeline, fit on the training fold only",
        "xgboost": {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "scale_pos_weight": "set to the negative:positive ratio of that training set",
            "eval_metric": "logloss",
        },
        "docking_not_repeated": {
            "receptor": cfg.cyp3a4_pdbqt,
            "center": list(cfg.docking_center),
            "box_size": list(cfg.docking_box_size),
            "exhaustiveness": cfg.docking_exhaustiveness,
            "top_k_pairs": cfg.top_k_dock,
        },
        "shap": {
            "explainer": "shap.TreeExplainer on the fold's fitted booster",
            "rows_per_fold": SHAP_N,
            "computed_on": "a class-stratified sample of the held-out fold and of the training fold",
        },
        "permutation": {"n_repeats": N_PERM, "scoring": "roc_auc on the held-out fold"},
        "package_versions": versions,
        "sampling_audit": audit,
    }
    with open(out / "reproducibility.json", "w", encoding="utf-8") as fh:
        json.dump(repro, fh, indent=2)

    logger.info("\nValidation summary:\n" + sum_df[[
        "dataset", "split", "model", "n_folds", "roc_auc_mean", "roc_auc_std",
        "avg_precision_mean", "pooled_ece", "brier_mean",
    ]].to_string(index=False))
    logger.info(f"\nRevision analyses finished in {(time.time()-t_all)/60:.1f} min")
    logger.info(f"Outputs → {out}/")


if __name__ == "__main__":
    main()
