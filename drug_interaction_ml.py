#!/usr/bin/env python3
"""
Chemotherapy Drug-Drug Interaction (DDI) Prediction Pipeline
=============================================================
Objectives:
  1. Extract drug metadata, SMILES, and DDI pairs from DrugBank XML (v5.1)
  2. Engineer structural molecular features (fingerprints + physicochemical)
  3. Train and compare multiple ML classifiers via stratified cross-validation
  4. Identify key structural features driving interactions via SHAP
  5. Validate top ML predictions with AutoDock Vina molecular docking into CYP3A4

Stricter checks requested in revision (drug-disjoint, scaffold-disjoint,
temporal hold-out, calibration, sampling, held-out SHAP) are in
revision_analyses.py and run with:  python drug_interaction_ml.py --revision

Required packages:
  pip install lxml rdkit scikit-learn xgboost lightgbm shap matplotlib seaborn scipy pyarrow
Optional (docking):
  pip install vina meeko

DrugBank XML: full_database.xml (v5.1, exported 2024-03-14, ~1.5 GB)
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from lxml import etree
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Optional dependency guards
# ---------------------------------------------------------------------------

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_OK = True
except ImportError:
    PLOT_OK = False

try:
    from vina import Vina
    VINA_OK = True
    _VINA_MODE = "python"
except ImportError:
    VINA_OK = False
    _VINA_MODE = None

# Fall back to the standalone Vina CLI binary (Windows/Linux/macOS)
# Download from: https://github.com/ccsb-scripps/AutoDock-Vina/releases
_VINA_FALLBACK_DIRS = [
    r"C:\vina",
    r"C:\Program Files\AutoDock Vina",
    r"C:\Program Files (x86)\AutoDock Vina",
]
if not VINA_OK:
    _vina_exe = shutil.which("vina") or shutil.which("vina.exe")
    if not _vina_exe:
        for _d in _VINA_FALLBACK_DIRS:
            _cand = os.path.join(_d, "vina.exe")
            if os.path.exists(_cand):
                _vina_exe = _cand
                break
    if _vina_exe:
        VINA_OK = True
        _VINA_MODE = "cli"

try:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    MEEKO_OK = True
except ImportError:
    MEEKO_OK = False

# Open Babel CLI for SDF→PDBQT when meeko is absent
_OBABEL_FALLBACK_DIRS = [
    r"C:\Program Files\OpenBabel-3.1.1",
    r"C:\Program Files (x86)\OpenBabel-3.1.1",
    r"C:\OpenBabel",
]
_OBABEL_EXE = shutil.which("obabel") or shutil.which("obabel.exe")
if not _OBABEL_EXE:
    for _d in _OBABEL_FALLBACK_DIRS:
        _cand = os.path.join(_d, "obabel.exe")
        if os.path.exists(_cand):
            _OBABEL_EXE = _cand
            break

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


# ===========================================================================
# SECTION 1 — CONFIGURATION
# ===========================================================================

@dataclass
class Config:
    # --- I/O paths ---
    drugbank_xml: str = "full_database.xml"
    output_dir: str = "results"
    cache_dir: str = "cache"
    docking_dir: str = "docking"

    # --- Chemotherapy drug identification ---
    chemo_category_keywords: List[str] = field(default_factory=lambda: [
        "Antineoplastic",
        "Chemotherapy",
        "Cytotoxic",
        "Antimetabolite",
        "Alkylating Agent",
        "Topoisomerase",
        "Microtubule",
    ])
    chemo_atc_prefix: str = "L01"   # ATC L01 = antineoplastic agents

    # --- Feature engineering ---
    morgan_radius: int = 2
    morgan_nbits: int = 1024        # reduced from 2048 to limit memory
    rdkit_fp_nbits: int = 1024      # used only when use_rdkit_fp=True
    use_rdkit_fp: bool = False      # RDKit path FP adds 2×rdkit_fp_nbits dims;
                                    # disable to keep feature vector compact

    # --- Dataset construction ---
    neg_pos_ratio: float = 3.0      # negative : positive pair ratio
    max_pairs: int = 100_000        # cap total pairs (pos+neg); 0 = no cap
    random_seed: int = 42

    # --- ML training ---
    cv_folds: int = 5
    n_jobs: int = -1

    # --- Docking ---
    cyp3a4_pdbqt: str = "receptor_CYP3A4.pdbqt"   # prepared receptor file
    # CYP3A4 (1TQN) active-site centre: 5 Å above heme iron (FE at -15.85,-23.03,-11.29)
    # toward the substrate-access channel.  Box 26³ Å covers the full binding cavity.
    docking_center: Tuple[float, float, float] = (-15.9, -23.0, -6.3)
    docking_box_size: Tuple[float, float, float] = (26.0, 26.0, 26.0)
    docking_exhaustiveness: int = 8
    top_k_dock: int = 20            # number of predicted pairs to validate

    # --- Logging ---
    log_level: str = "INFO"


# ===========================================================================
# SECTION 2 — LOGGING & DIRECTORY SETUP
# ===========================================================================

def setup(config: Config) -> logging.Logger:
    for d in (config.output_dir, config.cache_dir, config.docking_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("DDI-ML")
    logger.setLevel(getattr(logging, config.log_level))
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s",
                                datefmt="%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        fh = logging.FileHandler(f"{config.output_dir}/run.log", mode="w",
                                  encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ===========================================================================
# SECTION 3 — PHASE 1: DATA EXTRACTION (DrugBank XML streaming parse)
# ===========================================================================

_NS = "http://www.drugbank.ca"

def _t(name: str) -> str:
    """Expand tag name with DrugBank namespace."""
    return f"{{{_NS}}}{name}"


def _text(elem: etree._Element, tag: str) -> str:
    child = elem.find(_t(tag))
    return (child.text or "").strip() if child is not None and child.text else ""


def _float_text(raw: str) -> Optional[float]:
    """Parse a numeric string that may have units (e.g. '4.64e-02 g/l')."""
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)
    return float(m.group()) if m else None


def _parse_properties(prop_parent: Optional[etree._Element]) -> Dict[str, Any]:
    """Extract kind→value pairs from a <calculated-properties> or <experimental-properties>."""
    out: Dict[str, Any] = {}
    if prop_parent is None:
        return out
    for prop in prop_parent.findall(_t("property")):
        kind_el = prop.find(_t("kind"))
        val_el = prop.find(_t("value"))
        if kind_el is not None and val_el is not None and kind_el.text:
            out[kind_el.text.strip()] = (val_el.text or "").strip()
    return out


def parse_drugbank(config: Config,
                   logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stream-parse DrugBank XML with lxml.etree.iterparse.

    Returns
    -------
    drugs_df       : one row per drug — id, name, type, SMILES, categories, …
    interactions_df: unique (drug1_id, drug2_id, description) DDI pairs
    """
    cache_d = Path(config.cache_dir) / "drugs.pkl"
    cache_i = Path(config.cache_dir) / "interactions.pkl"
    if cache_d.exists() and cache_i.exists():
        logger.info("Loading drug data from cache…")
        return pd.read_pickle(cache_d), pd.read_pickle(cache_i)

    logger.info(f"Streaming {config.drugbank_xml} ({Path(config.drugbank_xml).stat().st_size/1e9:.2f} GB)…")

    drugs: List[Dict] = []
    raw_ixns: List[Dict] = []

    ctx = etree.iterparse(
        config.drugbank_xml,
        events=("end",),
        tag=_t("drug"),
        recover=True,
    )

    n_parsed = 0
    t0 = time.time()

    for _event, elem in ctx:
        # ---- Only process top-level <drug> children of <drugbank> ----
        parent = elem.getparent()
        if parent is None or parent.tag != _t("drugbank"):
            elem.clear()
            continue

        drug_type = elem.get("type", "")

        # Primary DrugBank ID
        db_id = None
        for id_el in elem.findall(_t("drugbank-id")):
            if id_el.get("primary") == "true":
                db_id = (id_el.text or "").strip()
                break
        if not db_id:
            elem.clear()
            continue

        name = _text(elem, "name")

        # --- Categories ---
        categories: List[str] = []
        cats_el = elem.find(_t("categories"))
        if cats_el is not None:
            for cat in cats_el.findall(_t("category")):
                cat_text = cat.find(_t("category"))
                if cat_text is not None and cat_text.text:
                    categories.append(cat_text.text.strip())

        # --- ATC codes ---
        atc_codes: List[str] = []
        atcs_el = elem.find(_t("atc-codes"))
        if atcs_el is not None:
            for atc in atcs_el.findall(_t("atc-code")):
                code = atc.get("code", "")
                if code:
                    atc_codes.append(code)

        # --- SMILES, logP, MW from calculated (or experimental) properties ---
        smiles: Optional[str] = None
        logp: Optional[float] = None
        mw: Optional[float] = None

        for prop_tag in ("calculated-properties", "experimental-properties"):
            props = _parse_properties(elem.find(_t(prop_tag)))
            if smiles is None and "SMILES" in props:
                smiles = props["SMILES"] or None
            if logp is None and "logP" in props:
                logp = _float_text(props["logP"])
            if mw is None:
                for k in ("Molecular Weight", "Average Mass"):
                    if k in props:
                        mw = _float_text(props[k])
                        break

        # --- Approval groups ---
        groups: List[str] = []
        grps_el = elem.find(_t("groups"))
        if grps_el is not None:
            for g in grps_el.findall(_t("group")):
                if g.text:
                    groups.append(g.text.strip())

        # --- Drug-drug interactions ---
        ddi_el = elem.find(_t("drug-interactions"))
        n_ddi = 0
        if ddi_el is not None:
            for ddi in ddi_el.findall(_t("drug-interaction")):
                pid_el = ddi.find(_t("drugbank-id"))
                desc_el = ddi.find(_t("description"))
                pid = (pid_el.text or "").strip() if pid_el is not None else None
                desc = (desc_el.text or "").strip() if desc_el is not None else ""
                if pid:
                    raw_ixns.append({
                        "drug1_id": db_id,
                        "drug2_id": pid,
                        "description": desc,
                    })
                    n_ddi += 1

        # --- Is chemotherapy? ---
        cat_str = " ".join(categories).lower()
        is_chemo = (
            any(kw.lower() in cat_str for kw in config.chemo_category_keywords)
            or any(c.startswith(config.chemo_atc_prefix) for c in atc_codes)
        )

        drugs.append({
            "drugbank_id": db_id,
            "name": name,
            "drug_type": drug_type,
            "smiles": smiles,
            "categories": "|".join(categories),
            "atc_codes": "|".join(atc_codes),
            "groups": "|".join(groups),
            "molecular_weight": mw,
            "logp": logp,
            "is_chemo": is_chemo,
            "n_ddi": n_ddi,
        })

        elem.clear()
        n_parsed += 1
        if n_parsed % 2000 == 0:
            logger.info(f"  Parsed {n_parsed:,} drugs  ({time.time()-t0:.0f}s)…")

    logger.info(f"Extracted {n_parsed:,} drugs, {len(raw_ixns):,} raw DDI records "
                f"in {time.time()-t0:.1f}s")

    drugs_df = pd.DataFrame(drugs)

    # Deduplicate interactions: canonical (min_id, max_id) key
    ixns_df = pd.DataFrame(raw_ixns)
    if not ixns_df.empty:
        ixns_df[["drug1_id", "drug2_id"]] = pd.DataFrame(
            ixns_df.apply(lambda r: sorted([r["drug1_id"], r["drug2_id"]]), axis=1).tolist(),
            index=ixns_df.index,
        )
        ixns_df = (
            ixns_df.drop_duplicates(subset=["drug1_id", "drug2_id"])
            .reset_index(drop=True)
        )

    drugs_df.to_pickle(cache_d)
    ixns_df.to_pickle(cache_i)
    logger.info(f"Unique DDI pairs: {len(ixns_df):,}")
    return drugs_df, ixns_df


# ===========================================================================
# SECTION 4 — PHASE 2: MOLECULAR FEATURE ENGINEERING
# ===========================================================================

# Physicochemical descriptor list (name → callable(mol) → float)
_DESC_REGISTRY: Dict[str, Any] = {}   # filled at runtime

def _build_desc_registry() -> None:
    """Populate descriptor functions using RDKit; safe for non-RDKit environments."""
    if not RDKIT_OK:
        return
    global _DESC_REGISTRY
    _DESC_REGISTRY = {
        # Lipophilicity / solubility
        "MolWt":              Descriptors.MolWt,
        "ExactMolWt":         Descriptors.ExactMolWt,
        "MolLogP":            Descriptors.MolLogP,
        "MolMR":              Descriptors.MolMR,
        # Polarity / hydrogen bonding
        "TPSA":               Descriptors.TPSA,
        "NumHAcceptors":      rdMolDescriptors.CalcNumHBA,
        "NumHDonors":         rdMolDescriptors.CalcNumHBD,
        # Flexibility
        "NumRotatableBonds":  rdMolDescriptors.CalcNumRotatableBonds,
        # Ring systems
        "NumAromaticRings":   rdMolDescriptors.CalcNumAromaticRings,
        "NumAliphaticRings":  rdMolDescriptors.CalcNumAliphaticRings,
        "NumSaturatedRings":  rdMolDescriptors.CalcNumSaturatedRings,
        "NumRings":           rdMolDescriptors.CalcNumRings,
        # Atom counts
        "NumHeteroatoms":     rdMolDescriptors.CalcNumHeteroatoms,
        "HeavyAtomCount":     lambda m: float(m.GetNumHeavyAtoms()),
        "FractionCSP3":       rdMolDescriptors.CalcFractionCSP3,
        # Electronic
        "MaxPartialCharge":   Descriptors.MaxPartialCharge,
        "MinPartialCharge":   Descriptors.MinPartialCharge,
        # Topological / complexity
        "Chi0v":              Descriptors.Chi0v,
        "Chi1v":              Descriptors.Chi1v,
        "Chi2n":              Descriptors.Chi2n,
        "Chi3n":              Descriptors.Chi3n,
        "Kappa1":             Descriptors.Kappa1,
        "Kappa2":             Descriptors.Kappa2,
        "Kappa3":             Descriptors.Kappa3,
        "BalabanJ":           Descriptors.BalabanJ,
        "BertzCT":            Descriptors.BertzCT,
        # Surface area
        "LabuteASA":          rdMolDescriptors.CalcLabuteASA,
        "PEOE_VSA1":          Descriptors.PEOE_VSA1,
        "PEOE_VSA2":          Descriptors.PEOE_VSA2,
        "PEOE_VSA3":          Descriptors.PEOE_VSA3,
        "SMR_VSA1":           Descriptors.SMR_VSA1,
        "SlogP_VSA1":         Descriptors.SlogP_VSA1,
        # Stereochemistry
        "NumAtomStereoCenters":  rdMolDescriptors.CalcNumAtomStereoCenters,
        "NumSpiroAtoms":         rdMolDescriptors.CalcNumSpiroAtoms,
        "NumBridgeheadAtoms":    rdMolDescriptors.CalcNumBridgeheadAtoms,
        # Functional groups
        "NumAmideBonds":         rdMolDescriptors.CalcNumAmideBonds,
        "NumAromaticCarbocycles": rdMolDescriptors.CalcNumAromaticCarbocycles,
    }


def _safe_call(fn, mol, default: float = 0.0) -> float:
    try:
        v = fn(mol)
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


@dataclass
class DrugFeatures:
    morgan_fp: Optional[np.ndarray] = None    # shape (morgan_nbits,)
    maccs_fp: Optional[np.ndarray] = None     # shape (167,)
    rdkit_fp: Optional[np.ndarray] = None     # shape (rdkit_fp_nbits,)
    descriptors: Optional[np.ndarray] = None  # shape (n_descs,)
    desc_names: Optional[List[str]] = None
    valid: bool = False


def featurize_mol(smiles: str, cfg: Config) -> DrugFeatures:
    """Compute all molecular features from a SMILES string."""
    if not RDKIT_OK or not smiles:
        return DrugFeatures()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return DrugFeatures()

    feat = DrugFeatures(valid=True)

    # Morgan fingerprint
    gen = GetMorganGenerator(radius=cfg.morgan_radius, fpSize=cfg.morgan_nbits)
    feat.morgan_fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)

    # MACCS keys (167 bits)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros(167, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
    feat.maccs_fp = maccs_arr

    # RDKit path fingerprint
    rdk = Chem.RDKFingerprint(mol, fpSize=cfg.rdkit_fp_nbits)
    rdk_arr = np.zeros(cfg.rdkit_fp_nbits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(rdk, rdk_arr)
    feat.rdkit_fp = rdk_arr

    # Physicochemical descriptors
    vals = [_safe_call(fn, mol) for fn in _DESC_REGISTRY.values()]
    feat.descriptors = np.array(vals, dtype=np.float32)
    feat.desc_names = list(_DESC_REGISTRY.keys())

    return feat


def build_feature_cache(drugs_df: pd.DataFrame, cfg: Config,
                         logger: logging.Logger) -> Dict[str, DrugFeatures]:
    # Include key FP params in filename so cache is invalidated on config change
    cache_path = Path(cfg.cache_dir) / f"mol_features_m{cfg.morgan_nbits}_r{cfg.morgan_radius}.pkl"
    if cache_path.exists():
        logger.info("Loading molecular features from cache…")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Computing molecular features for all drugs…")
    out: Dict[str, DrugFeatures] = {}
    t0 = time.time()

    for i, row in drugs_df.iterrows():
        db_id = row["drugbank_id"]
        smiles = row.get("smiles") if pd.notna(row.get("smiles")) else None
        out[db_id] = featurize_mol(smiles or "", cfg)

        if (i + 1) % 1000 == 0:
            n_valid = sum(f.valid for f in out.values())
            logger.info(f"  {i+1:,}/{len(drugs_df):,} drugs featurized "
                        f"({n_valid:,} valid, {time.time()-t0:.0f}s)…")

    n_valid = sum(f.valid for f in out.values())
    logger.info(f"Featurization done: {n_valid:,}/{len(out):,} valid ({time.time()-t0:.1f}s)")

    with open(cache_path, "wb") as f:
        pickle.dump(out, f)
    return out


def _tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    ab = float(np.dot(a, b))
    denom = float(np.sum(a) + np.sum(b) - ab)
    return ab / denom if denom > 0 else 0.0


def pair_feature_vector(f1: DrugFeatures, f2: DrugFeatures,
                        cfg: Optional[Config] = None) -> Optional[np.ndarray]:
    """
    Construct a symmetric pair-level feature vector.

    Default layout (use_rdkit_fp=False):
      Morgan_d1 | Morgan_d2 | Morgan_AND
      MACCS_d1  | MACCS_d2  | MACCS_AND
      Desc_d1   | Desc_d2   | |Desc_d1 - Desc_d2| | Desc_d1 * Desc_d2
      Tanimoto_Morgan | Tanimoto_MACCS | Tanimoto_RDKit

    With use_rdkit_fp=True, RDKit_d1 | RDKit_d2 are inserted before descriptors.
    """
    if not (f1.valid and f2.valid):
        return None

    use_rdk = (cfg is not None and cfg.use_rdkit_fp)

    tanimoto_rdkit = _tanimoto(f1.rdkit_fp, f2.rdkit_fp) if (
        f1.rdkit_fp is not None and f2.rdkit_fp is not None
    ) else 0.0

    parts = [
        f1.morgan_fp, f2.morgan_fp, f1.morgan_fp * f2.morgan_fp,   # Morgan AND
        f1.maccs_fp,  f2.maccs_fp,  f1.maccs_fp  * f2.maccs_fp,   # MACCS AND
    ]
    if use_rdk:
        parts += [f1.rdkit_fp, f2.rdkit_fp]

    parts += [
        f1.descriptors, f2.descriptors,
        np.abs(f1.descriptors - f2.descriptors),
        f1.descriptors * f2.descriptors,
        np.array([
            _tanimoto(f1.morgan_fp, f2.morgan_fp),
            _tanimoto(f1.maccs_fp,  f2.maccs_fp),
            tanimoto_rdkit,
        ], dtype=np.float32),
    ]
    return np.concatenate(parts).astype(np.float32)


def feature_names(cfg: Config) -> List[str]:
    desc_keys = list(_DESC_REGISTRY.keys())
    names: List[str] = []
    for prefix, n in [("Morgan_d1", cfg.morgan_nbits),
                       ("Morgan_d2", cfg.morgan_nbits),
                       ("MorganAND", cfg.morgan_nbits)]:
        names += [f"{prefix}_{i}" for i in range(n)]
    for prefix, n in [("MACCS_d1", 167), ("MACCS_d2", 167), ("MACCSAND", 167)]:
        names += [f"{prefix}_{i}" for i in range(n)]
    if cfg.use_rdkit_fp:
        for prefix, n in [("RDKit_d1", cfg.rdkit_fp_nbits),
                           ("RDKit_d2", cfg.rdkit_fp_nbits)]:
            names += [f"{prefix}_{i}" for i in range(n)]
    names += [f"Desc_d1_{k}" for k in desc_keys]
    names += [f"Desc_d2_{k}" for k in desc_keys]
    names += [f"DescDiff_{k}" for k in desc_keys]
    names += [f"DescProd_{k}" for k in desc_keys]
    names += ["Tanimoto_Morgan", "Tanimoto_MACCS", "Tanimoto_RDKit"]
    return names


# ===========================================================================
# SECTION 5 — PHASE 3: DATASET CONSTRUCTION
# ===========================================================================

_INTERACTION_PATTERNS: List[Tuple[str, List[str]]] = [
    # Pharmacokinetic — matched first; precise enzyme/transporter keywords
    ("pharmacokinetic_CYP",
     ["cyp", "cytochrome", "metabolism", "metabolize", "oxidat", "glucuronid"]),
    ("pharmacokinetic_transport",
     ["pgp", "p-glycoprotein", "transporter", "absorption", "bioavailability", "excretion"]),
    ("pharmacokinetic_plasma_binding",
     ["protein binding", "plasma protein", "albumin", "displacement"]),
    # Organ-specific toxicity — before pharmacodynamic_synergy so that
    # descriptions like "additive myelosuppression" are classified as toxicity,
    # not synergy (the word "additive" appears in both contexts).
    ("toxicity_myelosuppression",
     ["myelosuppress", "bone marrow", "cytopenia", "neutropenia", "thrombocytopenia"]),
    ("toxicity_cardiotoxic",
     ["cardiotoxic", "qt interval", "torsade", "arrhythmia", "qt prolong"]),
    ("toxicity_nephrotoxic",
     ["nephrotoxic", "renal toxicit", "kidney damage"]),
    ("toxicity_hepatotoxic",
     ["hepatotoxic", "liver toxicit", "hepatitis"]),
    ("toxicity_neurotoxic",
     ["neurotoxic", "peripheral neuropathy", "neurotoxicity"]),
    ("bleeding_risk",
     ["bleeding", "hemorrhag", "anticoagulant", "antiplatelet"]),
    # Pharmacodynamic — broad keywords; placed last to avoid false positives
    ("pharmacodynamic_synergy",
     ["additive", "synergis", "potentiat", "enhance", "augment"]),
    ("pharmacodynamic_antagonism",
     ["antagonis", "reduce the therapeutic", "decrease the therapeutic", "counteract"]),
]


def categorise_ddi(description: str) -> str:
    dl = (description or "").lower()
    for label, keywords in _INTERACTION_PATTERNS:
        if any(kw in dl for kw in keywords):
            return label
    return "other"


def build_dataset(
    drugs_df: pd.DataFrame,
    ixns_df: pd.DataFrame,
    feat_cache: Dict[str, DrugFeatures],
    cfg: Config,
    logger: logging.Logger,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build (X, y, meta) for ML training.

    Positive examples  = known DDI pairs where ≥1 drug is chemotherapy
    Negative examples  = randomly sampled non-interacting pairs (cfg.neg_pos_ratio×)
    """
    id_to_name = dict(zip(drugs_df["drugbank_id"], drugs_df["name"]))
    valid_ids: Set[str] = {db_id for db_id, f in feat_cache.items() if f.valid}
    chemo_ids: Set[str] = set(drugs_df.loc[drugs_df["is_chemo"], "drugbank_id"])
    chemo_valid = chemo_ids & valid_ids

    logger.info(f"Valid-feature drugs: {len(valid_ids):,}")
    logger.info(f"Chemotherapy drugs with valid features: {len(chemo_valid):,}")

    # Filter DDIs: both partners must have features; at least one must be chemo
    mask = (
        ixns_df["drug1_id"].isin(valid_ids) &
        ixns_df["drug2_id"].isin(valid_ids) &
        (ixns_df["drug1_id"].isin(chemo_valid) | ixns_df["drug2_id"].isin(chemo_valid))
    )
    pos_ixns = ixns_df[mask].copy().reset_index(drop=True)
    pos_ixns["interaction_type"] = pos_ixns["description"].apply(categorise_ddi)
    logger.info(f"Positive DDI pairs: {len(pos_ixns):,}")

    pos_set: Set[Tuple[str, str]] = set(
        zip(pos_ixns["drug1_id"], pos_ixns["drug2_id"])
    )

    # --- Cap positives to stay within max_pairs budget ---
    rng = np.random.RandomState(cfg.random_seed)
    if cfg.max_pairs > 0:
        max_pos = int(cfg.max_pairs / (1.0 + cfg.neg_pos_ratio))
        if len(pos_set) > max_pos:
            logger.info(f"Subsampling positives: {len(pos_set):,} → {max_pos:,} "
                        f"(max_pairs={cfg.max_pairs:,})")
            pos_list = sorted(pos_set)          # deterministic order before shuffle
            chosen = rng.choice(len(pos_list), max_pos, replace=False)
            pos_set = {pos_list[i] for i in chosen}
            # Keep only metadata rows for chosen pairs
            pos_ixns = pos_ixns[
                pos_ixns.apply(lambda r: (r["drug1_id"], r["drug2_id"]) in pos_set, axis=1)
            ].reset_index(drop=True)

    # --- Negative sampling (random non-interacting pairs) ---
    pool = list(valid_ids)
    n_neg = int(len(pos_set) * cfg.neg_pos_ratio)
    neg_set: Set[Tuple[str, str]] = set()
    max_tries = n_neg * 30

    for _ in range(max_tries):
        if len(neg_set) >= n_neg:
            break
        i, j = rng.choice(len(pool), 2, replace=False)
        pair = tuple(sorted([pool[i], pool[j]]))
        if pair not in pos_set:
            neg_set.add(pair)

    logger.info(f"Negative pairs sampled: {len(neg_set):,}")

    # --- Build feature matrix ---
    rows_X: List[np.ndarray] = []
    rows_y: List[int] = []
    rows_meta: List[Dict] = []

    pos_desc = {
        (r["drug1_id"], r["drug2_id"]): (r["description"], r["interaction_type"])
        for _, r in pos_ixns.iterrows()
    }

    def _add(d1: str, d2: str, label: int,
             desc: str = "", itype: str = "") -> None:
        vec = pair_feature_vector(feat_cache[d1], feat_cache[d2], cfg)
        if vec is None:
            return
        rows_X.append(vec)
        rows_y.append(label)
        rows_meta.append({
            "drug1_id": d1, "drug2_id": d2,
            "drug1_name": id_to_name.get(d1, d1),
            "drug2_name": id_to_name.get(d2, d2),
            "label": label,
            "description": desc,
            "interaction_type": itype,
        })

    for d1, d2 in pos_set:
        desc, itype = pos_desc.get((d1, d2), ("", "other"))
        _add(d1, d2, 1, desc, itype)

    for d1, d2 in neg_set:
        _add(d1, d2, 0)

    if not rows_X:
        raise RuntimeError("No feature vectors could be constructed. Check SMILES coverage.")

    X = np.nan_to_num(np.vstack(rows_X), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(rows_y, dtype=np.int32)
    meta = pd.DataFrame(rows_meta)

    logger.info(
        f"Dataset: {X.shape[0]:,} pairs × {X.shape[1]:,} features | "
        f"Pos={int(y.sum()):,}  Neg={int((y==0).sum()):,}"
    )
    return X, y, meta


# ===========================================================================
# SECTION 6 — PHASE 4: ML MODELS
# ===========================================================================

def get_model_zoo(cfg: Config) -> Dict[str, Pipeline]:
    """Return all classifiers as sklearn Pipelines (scaler included)."""
    zoo: Dict[str, Pipeline] = {}

    zoo["LogisticRegression"] = Pipeline([
        ("scl", RobustScaler()),
        ("clf", LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced",
            solver="lbfgs", n_jobs=cfg.n_jobs, random_state=cfg.random_seed,
        )),
    ])

    zoo["RandomForest"] = Pipeline([
        ("scl", RobustScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            n_jobs=cfg.n_jobs, random_state=cfg.random_seed,
        )),
    ])

    # LinearSVC scales O(n) — safe for 100 K+ samples.
    # CalibratedClassifierCV adds Platt sigmoid to produce probabilities.
    zoo["LinearSVM"] = Pipeline([
        ("scl", RobustScaler()),
        ("clf", CalibratedClassifierCV(
            LinearSVC(
                C=0.1, max_iter=2000, class_weight="balanced",
                random_state=cfg.random_seed,
            ),
            cv=3, method="sigmoid",
        )),
    ])

    zoo["MLP"] = Pipeline([
        ("scl", RobustScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation="relu", solver="adam", alpha=1e-4,
            max_iter=300, early_stopping=True, validation_fraction=0.1,
            random_state=cfg.random_seed,
        )),
    ])

    if XGB_OK:
        zoo["XGBoost"] = Pipeline([
            ("scl", RobustScaler()),
            ("clf", xgb.XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                scale_pos_weight=cfg.neg_pos_ratio,
                eval_metric="logloss", verbosity=0,
                n_jobs=cfg.n_jobs, random_state=cfg.random_seed,
            )),
        ])

    if LGB_OK:
        zoo["LightGBM"] = Pipeline([
            ("scl", RobustScaler()),
            ("clf", lgb.LGBMClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                class_weight="balanced",
                n_jobs=cfg.n_jobs, random_state=cfg.random_seed, verbose=-1,
            )),
        ])

    return zoo


# ===========================================================================
# SECTION 7 — PHASE 5: CROSS-VALIDATION & MODEL COMPARISON
# ===========================================================================

def _cv_evaluate(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    name: str,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Stratified K-fold CV — returns per-fold metrics + OOF predictions."""
    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True,
                          random_state=cfg.random_seed)
    fold_rows: List[Dict] = []
    oof_prob = np.zeros(len(y))
    oof_pred = np.zeros(len(y), dtype=int)
    t0 = time.time()

    for k, (tr, va) in enumerate(skf.split(X, y)):
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[va])[:, 1]
        pred = model.predict(X[va])
        oof_prob[va] = prob
        oof_pred[va] = pred

        fold_rows.append({
            "fold":          k + 1,
            "roc_auc":       roc_auc_score(y[va], prob),
            "avg_precision": average_precision_score(y[va], prob),
            "f1":            f1_score(y[va], pred, zero_division=0),
            "precision":     precision_score(y[va], pred, zero_division=0),
            "recall":        recall_score(y[va], pred, zero_division=0),
            "mcc":           matthews_corrcoef(y[va], pred),
        })
        logger.info(f"    [{name}] fold {k+1}/{cfg.cv_folds}  "
                    f"AUC={fold_rows[-1]['roc_auc']:.4f}  "
                    f"AP={fold_rows[-1]['avg_precision']:.4f}  "
                    f"F1={fold_rows[-1]['f1']:.4f}  "
                    f"MCC={fold_rows[-1]['mcc']:.4f}")

    folds_df = pd.DataFrame(fold_rows)
    elapsed = time.time() - t0

    summary: Dict[str, Any] = {"model": name, "cv_time_s": round(elapsed, 1)}
    for col in ["roc_auc", "avg_precision", "f1", "precision", "recall", "mcc"]:
        summary[f"{col}_mean"] = float(folds_df[col].mean())
        summary[f"{col}_std"] = float(folds_df[col].std())

    return {
        "summary":  summary,
        "folds":    folds_df,
        "oof_prob": oof_prob,
        "oof_pred": oof_pred,
    }


def run_comparison(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    logger: logging.Logger,
    out: str,
) -> Tuple[Dict[str, Any], str, Pipeline]:
    zoo = get_model_zoo(cfg)
    results: Dict[str, Any] = {}

    logger.info(f"\n{'='*65}")
    logger.info(f"PHASE 5 — ML MODEL COMPARISON  ({cfg.cv_folds}-fold stratified CV)")
    logger.info(f"{'='*65}")

    for name, model in zoo.items():
        logger.info(f"\n  ▶ {name}")
        results[name] = _cv_evaluate(model, X, y, cfg, name, logger)

    summary_df = (
        pd.DataFrame([r["summary"] for r in results.values()])
        .sort_values("roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    logger.info(f"\n{'='*65}")
    logger.info("MODEL RANKING (sorted by ROC-AUC)")
    logger.info(f"{'='*65}")
    logger.info("\n" + summary_df[[
        "model", "roc_auc_mean", "roc_auc_std",
        "avg_precision_mean", "f1_mean", "mcc_mean",
    ]].to_string(index=False))
    summary_df.to_csv(f"{out}/model_comparison.csv", index=False)

    best_name = summary_df.iloc[0]["model"]
    logger.info(f"\nBest model: {best_name}  "
                f"(AUC={summary_df.iloc[0]['roc_auc_mean']:.4f} "
                f"± {summary_df.iloc[0]['roc_auc_std']:.4f})")

    # Refit best model on full data
    best_model = zoo[best_name]
    best_model.fit(X, y)
    with open(f"{out}/best_model_{best_name}.pkl", "wb") as f:
        pickle.dump(best_model, f)

    return results, best_name, best_model


# ===========================================================================
# SECTION 8 — PHASE 6: VISUALISATION
# ===========================================================================

def plot_comparison(
    results: Dict[str, Any],
    y: np.ndarray,
    out: str,
    logger: logging.Logger,
) -> None:
    if not PLOT_OK:
        logger.warning("matplotlib unavailable — skipping visualisation")
        return

    names = list(results.keys())
    palette = sns.color_palette("husl", len(names))
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(
        "ML Model Comparison — Chemotherapy DDI Prediction",
        fontsize=16, fontweight="bold",
    )

    # (0,0) ROC-AUC bar
    ax = axes[0, 0]
    means = [results[n]["summary"]["roc_auc_mean"] for n in names]
    stds  = [results[n]["summary"]["roc_auc_std"]  for n in names]
    ax.bar(names, means, yerr=stds, capsize=4, color=palette)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("ROC-AUC (mean ± std, 5-fold CV)")
    ax.set_ylabel("AUC")
    ax.tick_params(axis="x", rotation=25)

    # (0,1) ROC curves (OOF)
    ax = axes[0, 1]
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(y, results[n]["oof_prob"])
        auc = results[n]["summary"]["roc_auc_mean"]
        ax.plot(fpr, tpr, label=f"{n} ({auc:.3f})", color=palette[i], lw=1.5)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves (out-of-fold)")
    ax.legend(fontsize=7)

    # (0,2) PR curves (OOF)
    ax = axes[0, 2]
    for i, n in enumerate(names):
        p, r, _ = precision_recall_curve(y, results[n]["oof_prob"])
        ap = results[n]["summary"]["avg_precision_mean"]
        ax.plot(r, p, label=f"{n} (AP={ap:.3f})", color=palette[i], lw=1.5)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves (out-of-fold)")
    ax.legend(fontsize=7)

    # (1,0) multi-metric grouped bar
    ax = axes[1, 0]
    metrics = ["roc_auc_mean", "avg_precision_mean", "f1_mean", "mcc_mean"]
    labels  = ["ROC-AUC", "Avg-Precision", "F1", "MCC"]
    x = np.arange(len(names))
    w = 0.2
    for j, (m, lbl) in enumerate(zip(metrics, labels)):
        vals = [results[n]["summary"][m] for n in names]
        ax.bar(x + j * w, vals, w, label=lbl)
    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-Metric Comparison")
    ax.legend(fontsize=8)

    # (1,1) training time
    ax = axes[1, 1]
    times = [results[n]["summary"]["cv_time_s"] for n in names]
    ax.bar(names, times, color=sns.color_palette("Set2", len(names)))
    ax.set_title("Total CV Time (s)")
    ax.set_ylabel("Seconds")
    ax.tick_params(axis="x", rotation=25)

    # (1,2) confusion matrix of best model
    best = max(names, key=lambda n: results[n]["summary"]["roc_auc_mean"])
    ax = axes[1, 2]
    cm = confusion_matrix(y, results[best]["oof_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["No-DDI", "DDI"],
        yticklabels=["No-DDI", "DDI"],
    )
    ax.set_title(f"Confusion Matrix — {best}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")

    plt.tight_layout()
    path = f"{out}/model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


def plot_interaction_types(
    meta: pd.DataFrame, out: str, logger: logging.Logger
) -> None:
    if not PLOT_OK:
        return
    pos = meta[meta["label"] == 1]
    if "interaction_type" not in pos.columns or pos.empty:
        return

    counts = pos["interaction_type"].value_counts()
    counts.to_csv(f"{out}/interaction_type_counts.csv")

    fig, ax = plt.subplots(figsize=(12, 5))
    counts.plot(kind="bar", ax=ax, color=sns.color_palette("tab10", len(counts)))
    ax.set_title("DDI Interaction-Type Distribution (positive pairs)")
    ax.set_xlabel("Interaction Type")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=40)
    plt.tight_layout()
    plt.savefig(f"{out}/interaction_types.png", dpi=130, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {out}/interaction_types.png")

    logger.info("\nInteraction-type distribution:\n" + counts.to_string())


# ===========================================================================
# SECTION 9 — PHASE 7: SHAP FEATURE IMPORTANCE
# ===========================================================================

def analyse_shap(
    best_model: Pipeline,
    best_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    logger: logging.Logger,
    out: str,
) -> None:
    logger.info(f"\n{'='*65}")
    logger.info("PHASE 7 — SHAP FEATURE IMPORTANCE")
    logger.info(f"{'='*65}")

    feat_names = feature_names(cfg)
    n = X.shape[1]
    if len(feat_names) < n:
        feat_names += [f"feat_{i}" for i in range(len(feat_names), n)]
    feat_names = feat_names[:n]

    rng = np.random.RandomState(cfg.random_seed)
    max_samp = min(2000, X.shape[0])
    idx = rng.choice(X.shape[0], max_samp, replace=False)
    X_samp = X[idx]

    scaler = best_model.named_steps.get("scl")
    clf = best_model.named_steps["clf"]
    X_sc = scaler.transform(X_samp) if scaler else X_samp

    shap_vals: Optional[np.ndarray] = None

    if SHAP_OK:
        try:
            if best_name in ("RandomForest", "XGBoost", "LightGBM"):
                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(X_sc)
                shap_vals = sv[1] if isinstance(sv, list) else sv
            else:
                bg = shap.sample(X_sc, min(100, X_sc.shape[0]))
                explainer = shap.KernelExplainer(clf.predict_proba, bg)
                sv = explainer.shap_values(X_sc[:200])
                shap_vals = sv[1] if isinstance(sv, list) else sv
            logger.info("SHAP values computed successfully")
        except Exception as e:
            logger.warning(f"SHAP failed ({e}) — using permutation importance")

    if shap_vals is None:
        # Permutation importance fallback
        perm = permutation_importance(
            best_model, X_samp, y[idx],
            n_repeats=10, scoring="roc_auc",
            random_state=cfg.random_seed, n_jobs=cfg.n_jobs,
        )
        importance = perm.importances_mean
        imp_df = pd.DataFrame({
            "feature": feat_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
        imp_df.to_csv(f"{out}/permutation_importance.csv", index=False)
        logger.info("Top 20 features (permutation importance):")
        logger.info(imp_df.head(20).to_string(index=False))
        return

    importance = np.abs(shap_vals).mean(axis=0)
    top_k = 50
    top_idx = np.argsort(importance)[-top_k:][::-1]
    imp_df = pd.DataFrame({
        "feature":      [feat_names[i] for i in top_idx],
        "mean_abs_shap": importance[top_idx],
    })
    imp_df.to_csv(f"{out}/shap_importance.csv", index=False)

    def _category(name: str) -> str:
        if name.startswith("Morgan"):    return "Morgan FP"
        if name.startswith("MACCS"):     return "MACCS Keys"
        if name.startswith("RDKit"):     return "RDKit Path FP"
        if name.startswith("Desc"):      return "Physicochemical"
        if name.startswith("Tanimoto"):  return "Tanimoto Sim."
        return "Other"

    all_imp_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": importance,
    })
    all_imp_df["category"] = all_imp_df["feature"].apply(_category)
    cat_imp = all_imp_df.groupby("category")["mean_abs_shap"].sum().sort_values(ascending=False)
    cat_imp.to_csv(f"{out}/shap_category_importance.csv")

    logger.info("\nTop 20 features by SHAP:")
    logger.info(imp_df.head(20).to_string(index=False))
    logger.info("\nFeature importance by category:")
    logger.info(cat_imp.to_string())

    if PLOT_OK:
        fig, axes = plt.subplots(1, 2, figsize=(20, 9))
        fig.suptitle(f"SHAP Feature Importance — {best_name}", fontsize=14, fontweight="bold")

        ax = axes[0]
        top30 = imp_df.head(30)
        colors = ["#e74c3c" if _category(f) == "Physicochemical" else
                  "#3498db" if _category(f).endswith("FP") else
                  "#2ecc71" for f in top30["feature"]]
        ax.barh(range(30), top30["mean_abs_shap"].values[::-1], color=colors[::-1])
        ax.set_yticks(range(30))
        ax.set_yticklabels(top30["feature"].values[::-1], fontsize=7)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Top 30 Features")

        ax = axes[1]
        palette = sns.color_palette("Set2", len(cat_imp))
        ax.barh(cat_imp.index[::-1], cat_imp.values[::-1], color=palette[::-1])
        ax.set_xlabel("Total |SHAP| importance")
        ax.set_title("Importance by Feature Category")

        plt.tight_layout()
        plt.savefig(f"{out}/shap_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved: {out}/shap_importance.png")


# ===========================================================================
# SECTION 10 — PHASE 8: STATISTICAL COMPARISON
# ===========================================================================

def statistical_comparison(
    results: Dict[str, Any], logger: logging.Logger, out: str
) -> None:
    logger.info(f"\n{'='*65}")
    logger.info("PHASE 8 — STATISTICAL COMPARISON (Wilcoxon signed-rank)")
    logger.info(f"{'='*65}")

    best = max(results, key=lambda n: results[n]["summary"]["roc_auc_mean"])
    best_aucs = results[best]["folds"]["roc_auc"].values
    rows: List[Dict] = []

    for name, res in results.items():
        if name == best:
            continue
        other_aucs = res["folds"]["roc_auc"].values
        try:
            stat, p = stats.wilcoxon(best_aucs, other_aucs)
        except Exception:
            stat, p = float("nan"), float("nan")
        rows.append({
            "model_A":       best,
            "model_B":       name,
            "AUC_A":         round(float(best_aucs.mean()), 4),
            "AUC_B":         round(float(other_aucs.mean()), 4),
            "delta":         round(float(best_aucs.mean() - other_aucs.mean()), 4),
            "wilcoxon_stat": round(float(stat), 3),
            "p_value":       round(float(p), 4),
            "significant":   bool(p < 0.05),
        })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(f"{out}/wilcoxon_comparison.csv", index=False)
        logger.info("\n" + df.to_string(index=False))


# ===========================================================================
# SECTION 11 — PHASE 9: MOLECULAR DOCKING VALIDATION
# ===========================================================================

def _gen_3d_sdf(smiles: str, name: str, out_dir: str) -> Optional[str]:
    """Generate MMFF-optimised 3-D SDF for a SMILES string."""
    if not RDKIT_OK:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
            return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    safe = re.sub(r"[^\w]", "_", name)[:35]
    path = os.path.join(out_dir, f"{safe}.sdf")
    w = Chem.SDWriter(path)
    w.write(mol)
    w.close()
    return path


def _sdf_to_pdbqt(sdf_path: str, mol: Any) -> Optional[str]:
    """
    Convert an SDF file to PDBQT using meeko (preferred) or Open Babel CLI.

    Priority:
      1. meeko Python package  — most accurate torsion-tree handling
      2. obabel CLI            — requires Open Babel installed and on PATH
                                 (conda install -c conda-forge openbabel)
    """
    pdbqt_path = sdf_path.replace(".sdf", ".pdbqt")

    # --- meeko ---
    if MEEKO_OK:
        try:
            prep = MoleculePreparation()
            setup = prep.prepare(mol)[0]
            pdbqt_str, _, _ = PDBQTWriterLegacy.write_string(setup)
            with open(pdbqt_path, "w") as f:
                f.write(pdbqt_str)
            return pdbqt_path
        except Exception:
            pass

    # --- obabel CLI ---
    # RDKit already wrote 3D coords into the SDF; omit --gen3d (slow re-embedding).
    # -h adds polar hydrogens needed for Gasteiger charges.
    if _OBABEL_EXE:
        try:
            subprocess.run(
                [_OBABEL_EXE, sdf_path, "-O", pdbqt_path, "-h"],
                capture_output=True, text=True, timeout=60,
            )
            if Path(pdbqt_path).exists() and Path(pdbqt_path).stat().st_size > 0:
                return pdbqt_path
        except Exception:
            pass

    return None


def _parse_vina_output(text: str) -> Optional[float]:
    """
    Extract best-pose affinity from Vina stdout (v1.2+).

    Vina 1.2 prints a table to stdout:
      mode |   affinity | dist from best mode
           | (kcal/mol) | rmsd l.b.| rmsd u.b.
      -----+------------+----------+----------
         1         -7.3       0.000       0.000
    The first data line (mode=1) holds the best score in column 2.
    """
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].lstrip().isdigit():
            try:
                return float(parts[1])
            except (IndexError, ValueError):
                pass
    return None


def _dock_with_cli(
    pdbqt_path: str,
    receptor_pdbqt: str,
    cfg: Config,
) -> Optional[float]:
    """Run Vina 1.2 CLI and return best-pose affinity (kcal/mol), or None on failure."""
    base = os.path.splitext(pdbqt_path)[0]
    out_pdbqt = f"{base}_docked.pdbqt"
    cx, cy, cz = cfg.docking_center
    sx, sy, sz = cfg.docking_box_size

    # --log was removed in Vina 1.2; results are printed to stdout
    cmd = [
        _vina_exe,
        "--receptor", receptor_pdbqt,
        "--ligand",   pdbqt_path,
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x",   str(sx), "--size_y",   str(sy), "--size_z",   str(sz),
        "--exhaustiveness", str(cfg.docking_exhaustiveness),
        "--num_modes", "5",
        "--out", out_pdbqt,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180,
        )
        output = result.stdout + result.stderr
        return _parse_vina_output(output)
    except Exception:
        return None


def run_docking(
    best_model: Pipeline,
    X: np.ndarray,
    meta: pd.DataFrame,
    drugs_df: pd.DataFrame,
    cfg: Config,
    logger: logging.Logger,
    out: str,
) -> None:
    """
    Molecular docking validation strategy
    ======================================
    Many chemotherapy DDIs are pharmacokinetic, mediated by CYP3A4 (the main
    hepatic drug-metabolising enzyme).  We validate top ML-predicted pairs by
    docking each drug into CYP3A4's active site (PDB 1TQN).

    A strong binding affinity (≤ −7 kcal/mol) suggests the drug can occupy
    the CYP3A4 active site, supporting the hypothesis that it either inhibits
    or competes with co-administered drugs for metabolic clearance.

    Setup instructions
    ------------------
    1. Download CYP3A4 apo structure:
         wget https://files.rcsb.org/download/1TQN.pdb -O CYP3A4_1TQN.pdb
    2. Prepare receptor (remove water/ligand, add H, minimise):
         python prepare_receptor4.py -r CYP3A4_1TQN.pdb -o receptor_CYP3A4.pdbqt -A hydrogens
       (ADFRsuite or MGL-Tools required)
    3. Install Python packages:  pip install vina meeko
    """
    logger.info(f"\n{'='*65}")
    logger.info("PHASE 9 — MOLECULAR DOCKING VALIDATION (CYP3A4)")
    logger.info(f"{'='*65}")

    id_to_smiles = dict(zip(drugs_df["drugbank_id"], drugs_df["smiles"]))
    id_to_name   = dict(zip(drugs_df["drugbank_id"], drugs_df["name"]))

    # Score all samples with the best model
    probs = best_model.predict_proba(X)[:, 1]
    meta = meta.copy()
    meta["pred_prob"] = probs

    # Select top-K pairs: prioritise pharmacokinetic + high probability
    pos_meta = meta[meta["label"] == 1].copy()
    target_types = {"pharmacokinetic_CYP", "pharmacokinetic_transport"}
    pk_mask = pos_meta["interaction_type"].isin(target_types)
    top_pairs = pd.concat([
        pos_meta[pk_mask].nlargest(cfg.top_k_dock // 2, "pred_prob"),
        pos_meta[~pk_mask].nlargest(cfg.top_k_dock // 2, "pred_prob"),
    ]).drop_duplicates(subset=["drug1_id", "drug2_id"])

    # Collect unique drugs to dock
    drug_ids_to_dock: Set[str] = set()
    for _, row in top_pairs.iterrows():
        drug_ids_to_dock.update([row["drug1_id"], row["drug2_id"]])

    logger.info(f"Selected {len(top_pairs)} pairs → {len(drug_ids_to_dock)} unique drugs to dock")

    # --- Generate 3-D structures ---
    sdf_map: Dict[str, str] = {}
    for drug_id in drug_ids_to_dock:
        smiles = id_to_smiles.get(drug_id)
        name   = id_to_name.get(drug_id, drug_id)
        if not smiles or pd.isna(smiles):
            continue
        sdf = _gen_3d_sdf(smiles, name, cfg.docking_dir)
        if sdf:
            sdf_map[drug_id] = sdf

    logger.info(f"3-D structures generated: {len(sdf_map)}/{len(drug_ids_to_dock)}")

    # --- Gate: need Vina (Python API or CLI) and a prepared receptor ---
    if not VINA_OK:
        logger.warning(
            "AutoDock Vina not found (neither Python package nor CLI binary).\n"
            "  Windows binary: https://github.com/ccsb-scripps/AutoDock-Vina/releases\n"
            "  After installing, add vina.exe to your PATH and re-run.\n"
            f"SDF structures written to: {cfg.docking_dir}/\n"
            "A ready-to-run shell script is also generated below."
        )
        _write_docking_script(top_pairs, sdf_map, cfg, out, logger)
        return

    if not os.path.exists(cfg.cyp3a4_pdbqt):
        logger.warning(
            f"Receptor PDBQT not found: {cfg.cyp3a4_pdbqt}\n"
            "Prepare it with:\n"
            "  1. Download: https://files.rcsb.org/download/1TQN.pdb\n"
            "  2. python prepare_receptor4.py -r 1TQN.pdb -o receptor_CYP3A4.pdbqt -A hydrogens\n"
            "     (needs ADFRsuite: https://ccsb.scripps.edu/adfr/downloads/)\n"
            f"SDF structures are ready in: {cfg.docking_dir}/"
        )
        _write_docking_script(top_pairs, sdf_map, cfg, out, logger)
        return

    logger.info(f"Running AutoDock Vina docking (mode={_VINA_MODE})…")
    dock_rows: List[Dict] = []

    for drug_id, sdf_path in sdf_map.items():
        name = id_to_name.get(drug_id, drug_id)

        mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
        if mol is None:
            continue

        pdbqt_path = _sdf_to_pdbqt(sdf_path, mol)
        if pdbqt_path is None:
            logger.warning(f"  PDBQT conversion failed for {name} "
                           "(install meeko or Open Babel)")
            continue

        best_aff: Optional[float] = None
        try:
            if _VINA_MODE == "python":
                v = Vina(sf_name="vina", verbosity=0)
                v.set_receptor(cfg.cyp3a4_pdbqt)
                v.set_ligand_from_file(pdbqt_path)
                v.compute_vina_maps(
                    center=list(cfg.docking_center),
                    box_size=list(cfg.docking_box_size),
                )
                v.dock(exhaustiveness=cfg.docking_exhaustiveness, n_poses=5)
                best_aff = v.energies(n_poses=1)[0][0]
            else:  # "cli"
                best_aff = _dock_with_cli(pdbqt_path, cfg.cyp3a4_pdbqt, cfg)
        except Exception as e:
            logger.warning(f"  Docking failed for {name}: {e}")
            continue

        if best_aff is None:
            logger.warning(f"  No affinity returned for {name}")
            continue

        pair_rows = top_pairs[
            (top_pairs["drug1_id"] == drug_id) | (top_pairs["drug2_id"] == drug_id)
        ]
        for _, pr in pair_rows.iterrows():
            dock_rows.append({
                "drug_id":               drug_id,
                "drug_name":             name,
                "partner_name":          pr["drug2_name"] if pr["drug1_id"] == drug_id
                                         else pr["drug1_name"],
                "pred_prob":             round(float(pr["pred_prob"]), 4),
                "true_label":            int(pr["label"]),
                "interaction_type":      pr["interaction_type"],
                "docking_affinity_kcal": round(float(best_aff), 3),
            })
        logger.info(f"  {name:<35} → {best_aff:.2f} kcal/mol")

    if dock_rows:
        dock_df = pd.DataFrame(dock_rows)
        dock_df.to_csv(f"{out}/docking_results.csv", index=False)
        logger.info(f"\nDocking results saved to: {out}/docking_results.csv")
        _plot_docking(dock_df, out, logger)
        _docking_concordance(dock_df, logger)
    else:
        logger.warning("No docking results obtained.")


def _write_docking_script(
    top_pairs: pd.DataFrame,
    sdf_map: Dict[str, str],
    cfg: Config,
    out: str,
    logger: logging.Logger,
) -> None:
    """Write a shell script for running docking manually with the Vina CLI."""
    cx, cy, cz = cfg.docking_center
    sx, sy, sz = cfg.docking_box_size
    obabel = _OBABEL_EXE or "obabel"
    vina   = _vina_exe   if VINA_OK and _VINA_MODE == "cli" else "vina"

    lines = ["#!/bin/bash", "# Auto-generated docking script — CYP3A4 (1TQN)", ""]
    for sdf_path in sdf_map.values():
        base = os.path.splitext(sdf_path)[0]
        lines.append(f'{obabel} "{sdf_path}" -O "{base}.pdbqt" --gen3d -h')
        lines.append(
            f'{vina} --receptor "{cfg.cyp3a4_pdbqt}" --ligand "{base}.pdbqt" '
            f"--center_x {cx} --center_y {cy} --center_z {cz} "
            f"--size_x {sx} --size_y {sy} --size_z {sz} "
            f"--exhaustiveness {cfg.docking_exhaustiveness} "
            f'--out "{base}_docked.pdbqt"'
        )
        lines.append("")

    script_path = f"{cfg.docking_dir}/run_docking.sh"
    Path(script_path).write_text("\n".join(lines))
    logger.info(f"Docking script written: {script_path}")


def _docking_concordance(dock_df: pd.DataFrame, logger: logging.Logger) -> None:
    """Report concordance between ML probability and docking affinity."""
    if dock_df.empty:
        return
    corr, pval = stats.spearmanr(
        dock_df["pred_prob"],
        -dock_df["docking_affinity_kcal"],  # more negative = stronger binding
    )
    logger.info(
        f"\nConcordance ML vs. Docking  →  "
        f"Spearman r={corr:.3f}  p={pval:.4f}"
    )
    strong = dock_df[dock_df["docking_affinity_kcal"] <= -7.0]
    logger.info(
        f"Drugs with strong CYP3A4 binding (≤ −7 kcal/mol): {len(strong)} / {len(dock_df)}"
    )


def _plot_docking(dock_df: pd.DataFrame, out: str, logger: logging.Logger) -> None:
    if not PLOT_OK or dock_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Molecular Docking Validation — CYP3A4", fontsize=13, fontweight="bold")

    ax = axes[0]
    sc = ax.scatter(
        dock_df["pred_prob"],
        dock_df["docking_affinity_kcal"],
        c=dock_df["true_label"].map({0: "#e74c3c", 1: "#2ecc71"}),
        s=60, alpha=0.8, edgecolors="k", linewidths=0.4,
    )
    ax.axhline(-7.0, color="red", ls="--", lw=1, label="−7 kcal/mol threshold")
    ax.set_xlabel("ML Predicted Probability")
    ax.set_ylabel("Docking Affinity (kcal/mol)")
    ax.set_title("ML Score vs. Docking Affinity")
    ax.legend()

    ax = axes[1]
    top10 = dock_df.drop_duplicates("drug_name").nsmallest(10, "docking_affinity_kcal")
    palette = sns.color_palette("coolwarm_r", len(top10))
    ax.barh(top10["drug_name"], top10["docking_affinity_kcal"], color=palette)
    ax.axvline(-7.0, color="red", ls="--", lw=1)
    ax.set_xlabel("Docking Affinity (kcal/mol)")
    ax.set_title("Top 10 Drugs — CYP3A4 Binding Affinity")

    plt.tight_layout()
    path = f"{out}/docking_results.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


# ===========================================================================
# SECTION 12 — CHEMO DRUG ANALYSIS
# ===========================================================================

def chemo_drug_report(
    drugs_df: pd.DataFrame,
    ixns_df: pd.DataFrame,
    logger: logging.Logger,
    out: str,
) -> None:
    """Summarise chemotherapy drugs and their interaction partners."""
    chemo = drugs_df[drugs_df["is_chemo"]].copy()
    chemo_ids = set(chemo["drugbank_id"])

    partner_counts = (
        pd.concat([
            ixns_df[ixns_df["drug1_id"].isin(chemo_ids)][["drug1_id"]].rename(columns={"drug1_id": "drug_id"}),
            ixns_df[ixns_df["drug2_id"].isin(chemo_ids)][["drug2_id"]].rename(columns={"drug2_id": "drug_id"}),
        ])
        .value_counts("drug_id")
        .reset_index(name="n_interactions")
    )

    chemo_report = (
        chemo[["drugbank_id", "name", "atc_codes", "groups", "molecular_weight", "logp"]]
        .merge(partner_counts.rename(columns={"drug_id": "drugbank_id"}),
               on="drugbank_id", how="left")
        .sort_values("n_interactions", ascending=False)
        .reset_index(drop=True)
    )
    chemo_report["n_interactions"] = chemo_report["n_interactions"].fillna(0).astype(int)
    chemo_report.to_csv(f"{out}/chemo_drugs_report.csv", index=False)

    logger.info(f"\nChemotherapy drugs found: {len(chemo_report):,}")
    logger.info("Top 15 by interaction count:")
    logger.info(chemo_report[["name", "atc_codes", "n_interactions"]].head(15).to_string(index=False))


# ===========================================================================
# SECTION 13 — MAIN PIPELINE
# ===========================================================================

def main() -> None:
    cfg = Config()
    logger = setup(cfg)

    logger.info("=" * 65)
    logger.info("DDI-ML  |  Chemotherapy Drug Interaction Prediction Pipeline")
    logger.info("=" * 65)
    logger.info(
        f"RDKit={RDKIT_OK}  XGBoost={XGB_OK}  LightGBM={LGB_OK}  "
        f"SHAP={SHAP_OK}  Vina={VINA_OK}  Meeko={MEEKO_OK}"
    )

    if not RDKIT_OK:
        logger.error("RDKit is required.  Install: pip install rdkit")
        sys.exit(1)

    _build_desc_registry()

    t_pipeline = time.time()

    # ── Phase 1: Data extraction ──────────────────────────────────────────
    logger.info(f"\n{'─'*65}")
    logger.info("PHASE 1 — DATA EXTRACTION")
    logger.info(f"{'─'*65}")
    drugs_df, ixns_df = parse_drugbank(cfg, logger)

    chemo_summary = drugs_df[drugs_df["is_chemo"]]
    logger.info(f"Total drugs parsed       : {len(drugs_df):,}")
    logger.info(f"Chemotherapy drugs       : {len(chemo_summary):,}")
    logger.info(f"Unique DDI pairs         : {len(ixns_df):,}")

    drugs_df.to_csv(f"{cfg.output_dir}/all_drugs.csv", index=False)
    ixns_df.to_csv(f"{cfg.output_dir}/all_interactions.csv", index=False)

    chemo_drug_report(drugs_df, ixns_df, logger, cfg.output_dir)

    # ── Phase 2: Molecular featurisation ─────────────────────────────────
    logger.info(f"\n{'─'*65}")
    logger.info("PHASE 2 — MOLECULAR FEATURE ENGINEERING")
    logger.info(f"{'─'*65}")
    feat_cache = build_feature_cache(drugs_df, cfg, logger)

    # ── Phase 3: Dataset construction ────────────────────────────────────
    logger.info(f"\n{'─'*65}")
    logger.info("PHASE 3 — DATASET CONSTRUCTION")
    logger.info(f"{'─'*65}")
    X, y, meta = build_dataset(drugs_df, ixns_df, feat_cache, cfg, logger)
    meta.to_csv(f"{cfg.output_dir}/dataset_meta.csv", index=False)

    plot_interaction_types(meta, cfg.output_dir, logger)

    # ── Phases 4+5: ML training & comparison ─────────────────────────────
    results, best_name, best_model = run_comparison(X, y, cfg, logger, cfg.output_dir)
    plot_comparison(results, y, cfg.output_dir, logger)

    # ── Phase 6: Classification report on OOF predictions ────────────────
    best_preds = results[best_name]["oof_pred"]
    logger.info(f"\nClassification report — {best_name} (OOF):")
    logger.info(classification_report(y, best_preds, target_names=["No-DDI", "DDI"]))

    # ── Phase 7: SHAP feature importance ─────────────────────────────────
    analyse_shap(best_model, best_name, X, y, cfg, logger, cfg.output_dir)

    # ── Phase 8: Statistical model comparison ────────────────────────────
    statistical_comparison(results, logger, cfg.output_dir)

    # ── Phase 9: Molecular docking validation ────────────────────────────
    run_docking(best_model, X, meta, drugs_df, cfg, logger, cfg.output_dir)

    # ── Summary JSON ──────────────────────────────────────────────────────
    summary = {
        "timestamp":          time.strftime("%Y-%m-%d %H:%M:%S"),
        "drugbank_version":   "5.1 (2024-03-14)",
        "n_drugs":            int(len(drugs_df)),
        "n_chemo_drugs":      int(len(chemo_summary)),
        "n_unique_ddi_pairs": int(len(ixns_df)),
        "dataset_positives":  int(y.sum()),
        "dataset_negatives":  int((y == 0).sum()),
        "feature_vector_dim": int(X.shape[1]),
        "best_model":         best_name,
        "model_results": {
            name: {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in res["summary"].items()}
            for name, res in results.items()
        },
    }
    with open(f"{cfg.output_dir}/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t_pipeline
    logger.info(f"\n{'='*65}")
    logger.info(f"Pipeline complete — {elapsed/60:.1f} min")
    logger.info(f"All outputs → {cfg.output_dir}/")
    logger.info(f"{'='*65}")


if __name__ == "__main__":
    if "--revision" in sys.argv:
        from revision_analyses import main as revision_main
        revision_main()
    else:
        main()
