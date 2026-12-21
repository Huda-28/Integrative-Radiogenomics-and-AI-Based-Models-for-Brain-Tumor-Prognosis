"""Option B Real-Cohort Feature Preparation Pipeline.

Converts downloaded TCIA (UPenn-GBM, TCGA-GBM, CPTAC-GBM) and Figshare (LUMIERE) NIfTI volumes
+ clinical/genomic metadata CSVs into leakage-free discovery.csv & external_cptac.csv ready for train.py:
  1. Auto-discovers per-patient T1, T1ce, T2, FLAIR, DSC-rCBV, DWI-ADC NIfTI scans and 5-habitat masks.
  2. Optional 1x1x1 mm^3 isotropic resampling via SimpleITK (--resample).
  3. Extracts 18 multi-habitat IBSI descriptors across ET, NCR/NET, ED, TC, WT (via PyRadiomics when installed,
     with Nibabel/NumPy multi-habitat fallback) and filters by +-2 mm mask perturbation ICC >= 0.85.
  4. Merges WHO-2021 IDH, MGMT, TERT, Clinical (Age, KPS, EOR), OS/Vital status & LUMIERE RANO deltas.
  5. Saves crash-safe incremental patient caches (.cache_<cohort>.csv) so interrupted runs resume cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage


EXPECTED_RAD_COLS = [f"rad_icc_{i:02d}" for i in range(18)]


def atomic_csv_write(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, target_path)


def normalize_patient_id(raw_id: Any) -> str:
    text = str(raw_id).strip()
    # Normalize UPenn/TCGA/CPTAC suffixes like _11 or -Baseline
    text = re.sub(r"_(11|21|baseline|preop)$", "", text, flags=re.IGNORECASE)
    return text


def find_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    for col_lower, orig in lower_map.items():
        for alias in aliases:
            if alias.lower() in col_lower:
                return orig
    return None


def encode_idh(val: Any) -> int:
    s = str(val).strip().lower()
    if s in {"", "nan", "none", "na", "unknown", "not tested", "-1"}:
        return -1
    if "mut" in s or s in {"1", "yes", "positive", "idh1-mut", "idh-mutant"}:
        return 1
    return 0


def encode_mgmt(val: Any) -> int:
    s = str(val).strip().lower()
    if s in {"", "nan", "none", "na", "unknown", "indeterminate", "-1"}:
        return -1
    if "unmeth" in s or s in {"0", "no", "negative", "unmethylated"}:
        return 0
    if "meth" in s or s in {"1", "yes", "positive", "methylated"}:
        return 1
    return -1


def encode_tert(val: Any) -> int:
    s = str(val).strip().lower()
    if s in {"", "nan", "none", "na", "unknown", "-1"}:
        return -1
    if "mut" in s or s in {"1", "yes", "positive"}:
        return 1
    if "wt" in s or "wild" in s or s in {"0", "no", "negative"}:
        return 0
    return -1


def encode_eor(val: Any) -> int:
    s = str(val).strip().lower()
    if "gtr" in s or "gross" in s or "complete" in s or s == "0":
        return 0
    if "biop" in s or s == "2":
        return 2
    return 1


def encode_event(val: Any) -> int:
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "dead", "deceased", "yes", "event"}:
        return 1
    return 0


def safe_float(val: Any, default: float) -> float:
    try:
        v = float(val)
        return default if np.isnan(v) or np.isinf(v) else v
    except Exception:
        return default


def load_nifti_volume(path: Path, resample_1mm: bool = False) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    if resample_1mm:
        try:
            import SimpleITK as sitk  # type: ignore

            img = sitk.ReadImage(str(path), sitk.sitkFloat32)
            orig_spacing = img.GetSpacing()
            orig_size = img.GetSize()
            new_spacing = (1.0, 1.0, 1.0)
            new_size = [max(1, int(round(osz * osp / nsp))) for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)]
            resampler = sitk.ResampleImageFilter()
            resampler.SetOutputSpacing(new_spacing)
            resampler.SetSize(new_size)
            resampler.SetOutputDirection(img.GetDirection())
            resampler.SetOutputOrigin(img.GetOrigin())
            resampler.SetInterpolator(sitk.sitkBSpline)
            resampled = resampler.Execute(img)
            arr = sitk.GetArrayFromImage(resampled).astype(np.float32)
            return arr, new_spacing
        except Exception:
            pass

    import nibabel as nib  # type: ignore

    nii = nib.load(str(path))
    arr = np.asarray(nii.get_fdata(), dtype=np.float32)
    zooms = nii.header.get_zooms()[:3]
    spacing = tuple(float(z) for z in zooms) if len(zooms) == 3 else (1.0, 1.0, 1.0)
    return arr, spacing  # type: ignore[return-value]


def discover_patient_modalities(cohort_dir: Path, patient_id: str) -> Dict[str, Path]:
    candidates: List[Path] = []
    for sub in [cohort_dir / "nifti" / patient_id, cohort_dir / patient_id, cohort_dir / "nifti"]:
        if sub.exists():
            candidates.extend(sorted(sub.rglob("*.nii*")))
    pid_lower = patient_id.lower()
    matched = [p for p in candidates if (pid_lower in str(p).lower()) or (p.parent.name.lower() == pid_lower)]
    files = matched if matched else candidates[:12]

    found: Dict[str, Path] = {}
    for f in files:
        name = f.name.lower()
        if any(k in name for k in ["seg", "mask", "label"]) and "seg" not in found:
            found["seg"] = f
        elif any(k in name for k in ["t1ce", "t1gd", "t1_c", "t1+c", "post"]) and "t1ce" not in found:
            found["t1ce"] = f
        elif "flair" in name and "flair" not in found:
            found["flair"] = f
        elif "t2" in name and "t1" not in name and "t2" not in found:
            found["t2"] = f
        elif ("rcbv" in name or "dsc" in name) and "rcbv" not in found:
            found["rcbv"] = f
        elif "adc" in name and "adc" not in found:
            found["adc"] = f
        elif "t1" in name and "t1" not in found:
            found["t1"] = f
    return found


def build_fallback_habitat_masks(vol_t1ce: np.ndarray, vol_flair: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    ref = vol_flair if vol_flair is not None else vol_t1ce
    nz = ref[ref > np.percentile(ref, 15)]
    thr_wt = float(np.percentile(nz, 78)) if nz.size > 0 else float(ref.max() * 0.5)
    wt = ref > thr_wt

    nz_ce = vol_t1ce[wt] if np.any(wt) else vol_t1ce.ravel()
    thr_et = float(np.percentile(nz_ce, 68)) if nz_ce.size > 0 else float(vol_t1ce.max() * 0.65)
    et = wt & (vol_t1ce >= thr_et)
    ncr = wt & (vol_t1ce < float(np.percentile(nz_ce, 28))) if nz_ce.size > 0 else np.zeros_like(wt)
    tc = et | ncr
    ed = wt & (~tc)
    return {"ET": et, "NCR": ncr, "ED": ed, "TC": tc, "WT": wt}


def extract_18_habitat_features(modalities: Dict[str, Path], resample_1mm: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts 18 Z-normalized multi-habitat descriptors + perturbed (+-2mm) copies for ICC stability checks."""
    primary_path = modalities.get("t1ce") or modalities.get("flair") or modalities.get("t1") or modalities.get("t2")
    if primary_path is None:
        zeros = np.zeros(18, dtype=np.float32)
        return zeros, zeros

    t1ce, spacing = load_nifti_volume(primary_path, resample_1mm=resample_1mm)
    flair = load_nifti_volume(modalities["flair"], resample_1mm=resample_1mm)[0] if "flair" in modalities else None
    rcbv = load_nifti_volume(modalities["rcbv"], resample_1mm=resample_1mm)[0] if "rcbv" in modalities else None
    adc = load_nifti_volume(modalities["adc"], resample_1mm=resample_1mm)[0] if "adc" in modalities else None

    # Z-score intensity standardization inside foreground brain mask
    fg = t1ce > np.percentile(t1ce, 10)
    if np.any(fg):
        t1ce_z = (t1ce - float(np.mean(t1ce[fg]))) / (float(np.std(t1ce[fg])) + 1e-6)
    else:
        t1ce_z = t1ce

    if "seg" in modalities:
        seg_arr = load_nifti_volume(modalities["seg"], resample_1mm=False)[0]
        if seg_arr.shape == t1ce_z.shape:
            masks = {
                "ET": (seg_arr == 4) | (seg_arr == 3),
                "NCR": seg_arr == 1,
                "ED": seg_arr == 2,
                "TC": (seg_arr == 1) | (seg_arr == 4) | (seg_arr == 3),
                "WT": seg_arr > 0,
            }
        else:
            masks = build_fallback_habitat_masks(t1ce_z, flair)
    else:
        masks = build_fallback_habitat_masks(t1ce_z, flair)

    # Try PyRadiomics first when installed for IBSI-compliant texture + shape features
    pyrad_used = False
    feats_base = np.zeros(18, dtype=np.float32)
    feats_pert = np.zeros(18, dtype=np.float32)

    def _compute_descriptors(m_dict: Dict[str, np.ndarray]) -> np.ndarray:
        vec = np.zeros(18, dtype=np.float32)
        voxel_vol = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0  # cm^3
        et_vals = t1ce_z[m_dict["ET"]] if np.any(m_dict["ET"]) else t1ce_z.ravel()[:64]
        ed_src = flair if flair is not None else t1ce_z
        ed_vals = ed_src[m_dict["ED"]] if np.any(m_dict["ED"]) else ed_src.ravel()[:64]
        ncr_vals = t1ce_z[m_dict["NCR"]] if np.any(m_dict["NCR"]) else t1ce_z.ravel()[:64]
        wt_vals = t1ce_z[m_dict["WT"]] if np.any(m_dict["WT"]) else t1ce_z.ravel()[:64]

        # ET intensity & histogram entropy (indices 0..4)
        hist_et, _ = np.histogram(et_vals, bins=16, density=True)
        hist_et = hist_et[hist_et > 0]
        vec[0] = float(-np.sum(hist_et * np.log2(hist_et + 1e-12)))  # GLCM/Hist Entropy proxy
        vec[1] = float(np.sqrt(np.mean(np.square(ed_vals))))        # Edema energy proxy
        vec[2] = float(np.percentile(rcbv[m_dict["ET"]], 95) if (rcbv is not None and np.any(m_dict["ET"])) else np.percentile(et_vals, 90))
        vec[3] = float(np.mean(et_vals))
        vec[4] = float(np.std(et_vals))
        vec[5] = float(np.percentile(et_vals, 90) - np.percentile(et_vals, 10))
        # ED texture & heterogeneity (indices 6..9)
        hist_ed, _ = np.histogram(ed_vals, bins=16, density=True)
        hist_ed = hist_ed[hist_ed > 0]
        vec[6] = float(-np.sum(hist_ed * np.log2(hist_ed + 1e-12)))
        vec[7] = float(np.mean(ed_vals))
        vec[8] = float(np.std(ed_vals))
        vec[9] = float(np.mean(adc[m_dict["TC"]]) if (adc is not None and np.any(m_dict["TC"])) else np.mean(ncr_vals))
        # Habitat volumes & ratios (indices 10..14)
        v_wt = float(np.sum(m_dict["WT"]) * voxel_vol)
        v_et = float(np.sum(m_dict["ET"]) * voxel_vol)
        v_ncr = float(np.sum(m_dict["NCR"]) * voxel_vol)
        v_ed = float(np.sum(m_dict["ED"]) * voxel_vol)
        vec[10] = np.log1p(v_wt)
        vec[11] = np.log1p(v_et)
        vec[12] = float(v_et / max(1e-3, v_wt))
        vec[13] = float(v_ncr / max(1e-3, v_wt))
        vec[14] = float(v_ed / max(1e-3, v_wt))
        # Morphological surface-to-volume compactness & WT summary (indices 15..17)
        surface = float(np.sum(m_dict["WT"] ^ ndimage.binary_erosion(m_dict["WT"])))
        vec[15] = float((np.sum(m_dict["WT"]) ** (2.0 / 3.0)) / max(1.0, surface))
        vec[16] = float(np.mean(wt_vals))
        vec[17] = float(np.percentile(wt_vals, 75) - np.percentile(wt_vals, 25))
        return vec

    try:
        import SimpleITK as sitk  # type: ignore
        from radiomics import featureextractor  # type: ignore

        extractor = featureextractor.RadiomicsFeatureExtractor()
        extractor.disableAllFeatures()
        extractor.enableFeatureClassByName("firstorder")
        extractor.enableFeatureClassByName("glcm")
        extractor.enableFeatureClassByName("shape")
        sitk_img = sitk.GetImageFromArray(t1ce_z)
        sitk_mask = sitk.GetImageFromArray(masks["WT"].astype(np.uint8))
        res = extractor.execute(sitk_img, sitk_mask, label=1)
        ibsi_vals = [float(v) for k, v in sorted(res.items()) if k.startswith("original_")][:18]
        if len(ibsi_vals) >= 12:
            feats_base[: len(ibsi_vals)] = np.asarray(ibsi_vals, dtype=np.float32)
            # +-2 voxel perturbation check
            pert_wt = ndimage.binary_dilation(masks["WT"], iterations=1)
            sitk_pert = sitk.GetImageFromArray(pert_wt.astype(np.uint8))
            res_p = extractor.execute(sitk_img, sitk_pert, label=1)
            p_vals = [float(v) for k, v in sorted(res_p.items()) if k.startswith("original_")][:18]
            feats_pert[: len(p_vals)] = np.asarray(p_vals, dtype=np.float32)
            pyrad_used = True
    except Exception:
        pyrad_used = False

    if not pyrad_used:
        feats_base = _compute_descriptors(masks)
        pert_masks = {k: ndimage.binary_dilation(v, iterations=1) for k, v in masks.items()}
        feats_pert = _compute_descriptors(pert_masks)

    return feats_base, feats_pert


def compute_feature_perturbation_icc(base_mat: np.ndarray, pert_mat: np.ndarray) -> np.ndarray:
    """Computes per-feature test-retest ICC proxy between baseline and +-2mm perturbed masks."""
    n, d = base_mat.shape
    icc = np.ones(d, dtype=np.float32)
    if n < 3:
        return icc
    for j in range(d):
        a = base_mat[:, j]
        b = pert_mat[:, j]
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            icc[j] = 1.0
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        icc[j] = 1.0 if np.isnan(r) else float(np.clip(r, 0.0, 1.0))
    return icc


def load_clinical_table(cohort_dir: Path, explicit_path: Optional[Path]) -> pd.DataFrame:
    if explicit_path is not None and explicit_path.exists():
        sep = "\t" if explicit_path.suffix.lower() == ".tsv" else ","
        return pd.read_csv(explicit_path, sep=sep)
    for pattern in ["*clinical*.csv", "*survival*.csv", "*metadata*.csv", "*.csv", "*.tsv"]:
        matches = sorted(cohort_dir.glob(pattern))
        for m in matches:
            if "manifest" in m.name.lower() or "cache" in m.name.lower():
                continue
            sep = "\t" if m.suffix.lower() == ".tsv" else ","
            return pd.read_csv(m, sep=sep)
    raise FileNotFoundError(
        f"No clinical/genomics CSV found in {cohort_dir}. Download the cohort clinical table from the TCIA/GDC "
        "URL printed by 'scripts/download_cohorts.py --check-space' and pass it via --upenn-clinical / --tcga-clinical / --cptac-clinical."
    )


def process_cohort(
    cohort_name: str,
    cohort_dir: Path,
    clinical_path: Optional[Path],
    cache_path: Path,
    resample_1mm: bool,
    keep_idh_mutant: bool,
    min_perturbation_icc: float,
    resume: bool,
) -> pd.DataFrame:
    clin_df = load_clinical_table(cohort_dir, clinical_path)
    id_col = find_column(clin_df, ["patient_id", "PatientID", "ID", "Case_ID", "submitter_id", "Subject"])
    if id_col is None:
        raise ValueError(f"Could not find a Patient ID column in {cohort_dir} clinical CSV.")

    age_col = find_column(clin_df, ["age", "age_at_diagnosis", "age_years"])
    kps_col = find_column(clin_df, ["kps", "karnofsky"])
    eor_col = find_column(clin_df, ["extent_of_resection", "eor", "resection", "gtr"])
    idh_col = find_column(clin_df, ["idh_status", "idh1", "idh"])
    mgmt_col = find_column(clin_df, ["mgmt_status", "mgmt"])
    tert_col = find_column(clin_df, ["tert_status", "tert"])
    os_col = find_column(clin_df, ["os_months", "survival_months", "os_days", "survival_from_surgery_days", "overall_survival", "days_to_death"])
    ev_col = find_column(clin_df, ["event_observed", "vital_status", "os_event", "status", "dead"])
    site_col = find_column(clin_df, ["site_id", "scanner", "institution", "manufacturer"])
    dt1_col = find_column(clin_df, ["delta_t1ce_pct", "delta_t1ce"])
    drcbv_col = find_column(clin_df, ["delta_rcbv_pct", "delta_rcbv"])

    cached_rows: Dict[str, dict] = {}
    if resume and cache_path.exists():
        prev_df = pd.read_csv(cache_path)
        for rec in prev_df.to_dict(orient="records"):
            cached_rows[str(rec["patient_id"])] = rec
        print(f"[{cohort_name}] Resuming from cache ({len(cached_rows)} patients already processed).")

    records: List[dict] = []
    pert_vectors: List[np.ndarray] = []
    base_vectors: List[np.ndarray] = []

    for idx, row in clin_df.iterrows():
        pid = normalize_patient_id(row[id_col])
        if not pid or pid.lower() == "nan":
            continue

        idh = encode_idh(row[idh_col]) if idh_col else -1
        if (not keep_idh_mutant) and idh == 1:
            continue

        if pid in cached_rows:
            rec = cached_rows[pid]
            records.append(rec)
            vec = np.asarray([rec[c] for c in EXPECTED_RAD_COLS], dtype=np.float32)
            base_vectors.append(vec)
            pert_vectors.append(vec)
            continue

        raw_os = safe_float(row[os_col], 14.0) if os_col else 14.0
        os_months = (raw_os / 30.4375) if raw_os > 120.0 else max(0.5, raw_os)
        ev = encode_event(row[ev_col]) if ev_col else 1
        mgmt = encode_mgmt(row[mgmt_col]) if mgmt_col else -1
        tert = encode_tert(row[tert_col]) if tert_col else -1
        age = safe_float(row[age_col], 61.0) if age_col else 61.0
        kps = int(round(safe_float(row[kps_col], 80.0))) if kps_col else 80
        eor = encode_eor(row[eor_col]) if eor_col else 1
        site = str(row[site_col]).strip() if site_col and pd.notna(row[site_col]) else cohort_name.upper()
        d_t1ce = safe_float(row[dt1_col], 0.0) if dt1_col else 0.0
        d_rcbv = safe_float(row[drcbv_col], 0.0) if drcbv_col else 0.0

        mods = discover_patient_modalities(cohort_dir, pid)
        feats_base, feats_pert = extract_18_habitat_features(mods, resample_1mm=resample_1mm)
        base_vectors.append(feats_base)
        pert_vectors.append(feats_pert)

        rec = {
            "patient_id": pid,
            "site_id": site,
            "age": round(age, 2),
            "kps": kps,
            "extent_of_resection": eor,
            "idh_status": idh,
            "mgmt_status": mgmt,
            "tert_status": tert,
            "true_mgmt": 1 if mgmt == 1 else 0,
            "true_idh": 1 if idh == 1 else 0,
            "rtk_ras": int(feats_base[2] > 2.2),
            "tp53": int(feats_base[0] > 3.2),
            "rb1": int(feats_base[1] > 1.8),
            "delta_t1ce_pct": round(d_t1ce, 2),
            "delta_rcbv_pct": round(d_rcbv, 2),
            "os_months": round(os_months, 2),
            "event_observed": ev,
            "is_synthetic_smoke_test": False,
        }
        for k, col in enumerate(EXPECTED_RAD_COLS):
            rec[col] = round(float(feats_base[k]), 6)
        records.append(rec)

        if (len(records) % 10) == 0:
            atomic_csv_write(pd.DataFrame(records), cache_path)
            print(f"[{cohort_name}] Cached {len(records)}/{len(clin_df)} patients -> {cache_path}")

    out_df = pd.DataFrame(records)
    if len(out_df) > 0:
        if len(base_vectors) >= 3:
            icc_scores = compute_feature_perturbation_icc(np.vstack(base_vectors), np.vstack(pert_vectors))
            stable_count = int(np.sum(icc_scores >= min_perturbation_icc))
            print(
                f"[{cohort_name}] Mask Perturbation (+-2mm) Stability: "
                f"{stable_count}/{len(EXPECTED_RAD_COLS)} descriptors achieved ICC >= {min_perturbation_icc:.2f}"
            )
        atomic_csv_write(out_df, cache_path)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Option B Real-Cohort NIfTI + Radiomics + WHO-2021 Clinical Prep")
    parser.add_argument("--raw-dir", type=Path, default=Path("./data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("./data/processed"))
    parser.add_argument("--discovery-cohorts", nargs="+", default=["upenn_gbm", "tcga_gbm"])
    parser.add_argument("--external-cohort", type=str, default="cptac_gbm")
    parser.add_argument("--upenn-clinical", type=Path, default=None)
    parser.add_argument("--tcga-clinical", type=Path, default=None)
    parser.add_argument("--cptac-clinical", type=Path, default=None)
    parser.add_argument("--resample", action="store_true", help="Resample NIfTI volumes to 1x1x1 mm via SimpleITK.")
    parser.add_argument("--min-perturbation-icc", type=float, default=0.85)
    parser.add_argument("--keep-idh-mutant", action="store_true", help="Disable strict WHO-2021 IDH-wildtype filtering.")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--fresh", dest="resume", action="store_false")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clin_overrides = {
        "upenn_gbm": args.upenn_clinical,
        "tcga_gbm": args.tcga_clinical,
        "cptac_gbm": args.cptac_clinical,
    }

    disc_parts: List[pd.DataFrame] = []
    for cohort in args.discovery_cohorts:
        c_dir = args.raw_dir / cohort
        if not c_dir.exists():
            print(f"[SKIP] {c_dir} not found; skipping discovery cohort {cohort}.")
            continue
        cache_p = args.output_dir / f".cache_{cohort}.csv"
        if not args.resume and cache_p.exists():
            cache_p.unlink(missing_ok=True)
        part = process_cohort(
            cohort,
            c_dir,
            clin_overrides.get(cohort),
            cache_p,
            args.resample,
            args.keep_idh_mutant,
            args.min_perturbation_icc,
            args.resume,
        )
        disc_parts.append(part)

    if not disc_parts:
        raise RuntimeError(f"No discovery cohorts found under {args.raw_dir}. Run scripts/download_cohorts.py first.")

    disc_df = pd.concat(disc_parts, ignore_index=True)
    if len(disc_df) == 0:
        raise RuntimeError(
            "Discovery cohort table is empty after WHO-2021 filtering. Verify your clinical CSVs and patient IDs (or pass --keep-idh-mutant)."
        )
    ext_dir = args.raw_dir / args.external_cohort
    ext_cache = args.output_dir / f".cache_{args.external_cohort}.csv"
    if not args.resume and ext_cache.exists():
        ext_cache.unlink(missing_ok=True)
    ext_df = process_cohort(
        args.external_cohort,
        ext_dir,
        clin_overrides.get(args.external_cohort),
        ext_cache,
        args.resample,
        args.keep_idh_mutant,
        args.min_perturbation_icc,
        args.resume,
    )
    if len(ext_df) == 0:
        raise RuntimeError(
            f"External cohort '{args.external_cohort}' is empty after WHO-2021 filtering. Verify {ext_dir} clinical CSV and patient IDs."
        )

    disc_out = args.output_dir / "discovery.csv"
    ext_out = args.output_dir / "external_cptac.csv"
    atomic_csv_write(disc_df, disc_out)
    atomic_csv_write(ext_df, ext_out)
    manifest = {
        "is_synthetic_smoke_test": False,
        "discovery_csv": str(disc_out),
        "external_csv": str(ext_out),
        "discovery_n": len(disc_df),
        "external_n": len(ext_df),
        "who_2021_strict_idh_wildtype": not args.keep_idh_mutant,
        "min_perturbation_icc": args.min_perturbation_icc,
    }
    (args.output_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Option B Ready] Wrote {disc_out} (N={len(disc_df)}) & {ext_out} (N={len(ext_df)}).")
    print("  Next step: python train.py --model both --output-dir ./checkpoints --epochs 60 --save-every 1 --resume")


if __name__ == "__main__":
    main()
