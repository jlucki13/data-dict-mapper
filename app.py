import io
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st


# ----------------------------
# Core similarity helpers
# ----------------------------

def normalize_colname(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\W_]+", " ", s)  # underscores/punct -> space
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_value(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    s = str(v).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def name_similarity(a: str, b: str) -> float:
    a_n = normalize_colname(a)
    b_n = normalize_colname(b)
    if not a_n and not b_n:
        return 0.0
    return SequenceMatcher(None, a_n, b_n).ratio()

def jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    inter = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return inter / union if union else 0.0

def safe_pct(x: float) -> float:
    return max(0.0, min(100.0, x * 100.0))

def coerce_dtype_label(series: pd.Series) -> str:
    dt = series.dtype
    if pd.api.types.is_bool_dtype(dt):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(dt):
        return "datetime"
    if pd.api.types.is_integer_dtype(dt):
        return "integer"
    if pd.api.types.is_float_dtype(dt):
        return "float"
    return "string"

def normalize_dtype_text(x: Any) -> str:
    """Map common dictionary datatypes into our labels."""
    s = normalize_colname("" if x is None else str(x))
    if not s:
        return "string"
    # common patterns
    if any(k in s for k in ["int", "integer", "smallint", "bigint"]):
        return "integer"
    if any(k in s for k in ["float", "double", "decimal", "numeric", "number", "real"]):
        return "float"
    if any(k in s for k in ["date", "datetime", "timestamp", "time"]):
        return "datetime"
    if any(k in s for k in ["bool", "boolean", "bit"]):
        return "boolean"
    # char/varchar/string/text
    return "string"

def type_compatibility(t: str, s: str) -> float:
    if t == s:
        return 1.0
    numeric = {"integer", "float"}
    if t in numeric and s in numeric:
        return 0.85
    if (t == "datetime" and s == "string") or (t == "string" and s == "datetime"):
        return 0.6
    if (t == "boolean" and s == "string") or (t == "string" and s == "boolean"):
        return 0.6
    return 0.2

def length_compatibility(target_max_len: Optional[int], source_max_len: Optional[int]) -> float:
    if target_max_len is None or source_max_len is None:
        return 0.7  # unknown -> neutral-ish
    if target_max_len == 0 and source_max_len == 0:
        return 1.0
    bigger = max(target_max_len, source_max_len, 1)
    smaller = min(target_max_len, source_max_len)
    return smaller / bigger


# ----------------------------
# Profiles
# ----------------------------

@dataclass
class FieldProfile:
    field: str
    dtype: str
    max_len: Optional[int]
    null_pct: float
    distinct_count: int
    sample_values: List[str]
    # optional: where it came from
    mode: str  # "dataset" or "dictionary"


def profile_dataframe_as_dataset(df: pd.DataFrame, sample_size: int = 200) -> Dict[str, FieldProfile]:
    """Interpret columns as fields and profile from data values."""
    profiles: Dict[str, FieldProfile] = {}

    for col in df.columns:
        ser = df[col]
        non_null = ser.dropna()

        dtype_label = coerce_dtype_label(ser)

        max_len = None
        if dtype_label == "string":
            if not non_null.empty:
                lens = non_null.astype(str).map(len)
                max_len = int(lens.max()) if not lens.empty else 0
            else:
                max_len = 0

        null_pct = float(ser.isna().mean())
        distinct_count = int(non_null.nunique(dropna=True))

        if non_null.empty:
            sample_values = []
        else:
            samp = non_null.sample(min(sample_size, len(non_null)), random_state=42)
            sample_values = [normalize_value(v) for v in samp.tolist() if normalize_value(v)]

        profiles[str(col)] = FieldProfile(
            field=str(col),
            dtype=dtype_label,
            max_len=max_len,
            null_pct=null_pct,
            distinct_count=distinct_count,
            sample_values=sample_values,
            mode="dataset",
        )

    return profiles


# Heuristics for dictionary-table mode (rows = fields)
FIELD_COL_CANDIDATES = [
    "field", "field name", "field_name", "column", "column name", "column_name",
    "attribute", "attribute name", "attribute_name", "name"
]
DTYPE_COL_CANDIDATES = ["type", "data type", "datatype", "data_type"]
LEN_COL_CANDIDATES = ["length", "max length", "max_length", "len", "size", "precision"]

def find_best_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = [str(c) for c in df.columns]
    norm_map = {normalize_colname(c): c for c in cols}
    for cand in candidates:
        key = normalize_colname(cand)
        if key in norm_map:
            return norm_map[key]
    return None

def is_dictionary_table(df: pd.DataFrame) -> bool:
    """Auto-detect if df looks like a data dictionary table (rows=fields)."""
    field_col = find_best_column(df, FIELD_COL_CANDIDATES)
    # if there's a field name column and it has enough non-null unique values, treat as dictionary
    if not field_col:
        return False
    ser = df[field_col].dropna()
    if ser.empty:
        return False
    # if most entries look like field names (unique-ish), likely dictionary
    unique_ratio = ser.nunique() / max(len(ser), 1)
    return unique_ratio > 0.4  # heuristic

def profile_dataframe_as_dictionary(df: pd.DataFrame) -> Dict[str, FieldProfile]:
    """Interpret rows as fields using dictionary metadata columns."""
    field_col = find_best_column(df, FIELD_COL_CANDIDATES)
    dtype_col = find_best_column(df, DTYPE_COL_CANDIDATES)
    len_col = find_best_column(df, LEN_COL_CANDIDATES)

    if not field_col:
        raise ValueError("Dictionary mode detected but no field-name column was found.")

    # build profiles per row/field
    profiles: Dict[str, FieldProfile] = {}
    for _, row in df.iterrows():
        fname = row.get(field_col, None)
        fname = "" if pd.isna(fname) else str(fname).strip()
        if not fname:
            continue

        dtype = normalize_dtype_text(row.get(dtype_col, None)) if dtype_col else "string"

        max_len = None
        if len_col:
            raw = row.get(len_col, None)
            try:
                if raw is None or (isinstance(raw, float) and math.isnan(raw)) or str(raw).strip() == "":
                    max_len = None
                else:
                    # handle "10", "10.0", "varchar(50)" etc.
                    m = re.search(r"(\d+)", str(raw))
                    max_len = int(m.group(1)) if m else None
            except Exception:
                max_len = None

        profiles[fname] = FieldProfile(
            field=fname,
            dtype=dtype,
            max_len=max_len,
            null_pct=0.0,           # not knowable from dictionary alone
            distinct_count=0,        # not knowable from dictionary alone
            sample_values=[],        # dictionary doesn't have actual values
            mode="dictionary",
        )
    return profiles


# ----------------------------
# Matching
# ----------------------------

def value_similarity(target_vals: List[str], source_vals: List[str], cap: int = 200) -> float:
    if not target_vals or not source_vals:
        return 0.0
    a = set(target_vals[:cap])
    b = set(source_vals[:cap])
    return jaccard_similarity(a, b)

def compute_match_score(
    t: FieldProfile,
    s: FieldProfile,
    w_name: float = 0.65,
    w_value: float = 0.10,
    w_type: float = 0.17,
    w_len: float = 0.08,
) -> Tuple[float, Dict[str, float]]:
    """
    Note: If either side is dictionary-mode, value similarity is often 0,
    so we weight name/type/length higher by default.
    """
    ns = name_similarity(t.field, s.field)
    vs = value_similarity(t.sample_values, s.sample_values)
    ts = type_compatibility(t.dtype, s.dtype)
    ls = length_compatibility(t.max_len, s.max_len)

    score = (w_name * ns) + (w_value * vs) + (w_type * ts) + (w_len * ls)
    breakdown = {"name_sim": ns, "value_sim": vs, "type_sim": ts, "len_sim": ls}
    return score, breakdown

def find_best_matches(
    target_profiles: Dict[str, FieldProfile],
    source_profiles: Dict[str, FieldProfile],
    threshold: float = 0.55,
    weights: Tuple[float, float, float, float] = (0.65, 0.10, 0.17, 0.08),
) -> pd.DataFrame:
    w_name, w_value, w_type, w_len = weights
    rows = []
    source_fields = list(source_profiles.keys())

    for _, t_prof in target_profiles.items():
        best = None
        for s_field in source_fields:
            s_prof = source_profiles[s_field]
            score, breakdown = compute_match_score(t_prof, s_prof, w_name, w_value, w_type, w_len)
            if best is None or score > best[0]:
                best = (score, s_field, breakdown)

        score, s_field, breakdown = best
        s_prof = source_profiles[s_field]
        matched = score >= threshold
        best_source_field = s_field if matched else "NO MATCH"

        rows.append({
            "target_field": t_prof.field,
            "best_source_field": best_source_field,
            "match_pct": round(safe_pct(score), 2),

            "name_similarity_pct": round(safe_pct(breakdown["name_sim"]), 2),
            "value_similarity_pct": round(safe_pct(breakdown["value_sim"]), 2),
            "type_compatibility_pct": round(safe_pct(breakdown["type_sim"]), 2),
            "length_compatibility_pct": round(safe_pct(breakdown["len_sim"]), 2),

            "target_dtype": t_prof.dtype,
            "source_dtype": s_prof.dtype if matched else None,
            "dtype_diff": (t_prof.dtype != s_prof.dtype) if matched else None,

            "target_max_len": t_prof.max_len,
            "source_max_len": s_prof.max_len if matched else None,
            "max_len_diff": (t_prof.max_len != s_prof.max_len) if matched else None,

            "target_null_pct": round(t_prof.null_pct * 100.0, 2) if t_prof.mode == "dataset" else None,
            "source_null_pct": round(s_prof.null_pct * 100.0, 2) if (matched and s_prof.mode == "dataset") else None,

            "target_distinct": t_prof.distinct_count if t_prof.mode == "dataset" else None,
            "source_distinct": s_prof.distinct_count if (matched and s_prof.mode == "dataset") else None,

            "target_mode": t_prof.mode,
            "source_mode": s_prof.mode if matched else None,
        })

    return pd.DataFrame(rows).sort_values(["match_pct", "target_field"], ascending=[False, True])


def schema_table(profiles: Dict[str, FieldProfile], label: str) -> pd.DataFrame:
    rows = []
    for p in profiles.values():
        rows.append({
            "dictionary": label,
            "mode": p.mode,
            "field": p.field,
            "dtype": p.dtype,
            "max_len": p.max_len,
            "null_pct": round(p.null_pct * 100.0, 2) if p.mode == "dataset" else None,
            "distinct_count": p.distinct_count if p.mode == "dataset" else None,
            "sample_values": ", ".join([v for v in p.sample_values[:15] if v]) if p.mode == "dataset" else None,
        })
    return pd.DataFrame(rows).sort_values(["dictionary", "field"])


# ----------------------------
# Unmapped lists + output
# ----------------------------

def build_unmapped_lists(
    mapping_df: pd.DataFrame,
    target_profiles: Dict[str, FieldProfile],
    source_profiles: Dict[str, FieldProfile],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unmapped_target = mapping_df.loc[mapping_df["best_source_field"] == "NO MATCH", ["target_field", "match_pct"]].copy()
    unmapped_target = unmapped_target.sort_values(["match_pct", "target_field"], ascending=[True, True])

    matched_sources = set(mapping_df.loc[mapping_df["best_source_field"] != "NO MATCH", "best_source_field"].astype(str))
    all_sources = set(source_profiles.keys())
    unmapped_source_fields = sorted(list(all_sources - matched_sources))
    unmapped_source = pd.DataFrame({"source_field": unmapped_source_fields})

    return unmapped_target, unmapped_source

def build_excel_bytes(
    mapping_df: pd.DataFrame,
    schemas_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    unmapped_target_df: pd.DataFrame,
    unmapped_source_df: pd.DataFrame,
) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
        mapping_df.to_excel(writer, index=False, sheet_name="Mapping")
        schemas_df.to_excel(writer, index=False, sheet_name="Schemas")
        unmapped_target_df.to_excel(writer, index=False, sheet_name="Unmapped_Target")
        unmapped_source_df.to_excel(writer, index=False, sheet_name="Unmapped_Source")
    buffer.seek(0)
    return buffer.read()


# ----------------------------
# Loading uploads
# ----------------------------

def load_uploaded_file(uploaded_file, delimiter: Optional[str], sheet_name: Optional[Any]) -> pd.DataFrame:
    if uploaded_file is None:
        raise ValueError("Missing file.")
    name = uploaded_file.name.lower()
    ext = "." + name.split(".")[-1] if "." in name else ""

    if ext in [".xlsx", ".xls", ".xlsm"]:
        return pd.read_excel(uploaded_file, sheet_name=sheet_name if sheet_name is not None else 0)

    if ext == ".csv":
        return pd.read_csv(uploaded_file)

    if ext in [".txt", ".tsv", ".dat"]:
        delim = delimiter if delimiter else "\t"
        return pd.read_csv(uploaded_file, delimiter=delim)

    raise ValueError(f"Unsupported file type: {ext}. Use CSV/XLSX/TXT.")


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(page_title="Data Dictionary Mapper", layout="wide")
st.title("Data Dictionary Mapper")
st.write("Upload a **target** and **source** file. The app supports both **datasets** (columns=fields) and **data dictionary tables** (rows=fields).")

with st.sidebar:
    st.header("Inputs")
    target_file = st.file_uploader("Upload Target (CSV/XLSX/TXT)", type=["csv", "xlsx", "xls", "xlsm", "txt", "tsv", "dat"])
    source_file = st.file_uploader("Upload Source (CSV/XLSX/TXT)", type=["csv", "xlsx", "xls", "xlsm", "txt", "tsv", "dat"])

    st.divider()
    st.header("Parsing Options")
    delimiter = st.text_input("TXT delimiter (leave blank for tab)", value="").strip() or None

    target_sheet_raw = st.text_input("Target Excel sheet (name or index; blank=first)", value="").strip()
    source_sheet_raw = st.text_input("Source Excel sheet (name or index; blank=first)", value="").strip()

    def parse_sheet(x: str) -> Optional[Any]:
        if not x:
            return None
        return int(x) if x.isdigit() else x

    target_sheet = parse_sheet(target_sheet_raw)
    source_sheet = parse_sheet(source_sheet_raw)

    st.divider()
    st.header("Matching Options")
    sample_size = st.slider("Sample size per field (dataset mode only)", min_value=25, max_value=1000, value=200, step=25)
    threshold = st.slider("Match threshold", min_value=0.0, max_value=1.0, value=0.55, step=0.01)

    st.caption("Weights (should sum to ~1.0)")
    # Defaults favor dictionary-table matching (name/type/len)
    w_name = st.slider("Name similarity weight", 0.0, 1.0, 0.65, 0.01)
    w_value = st.slider("Value similarity weight", 0.0, 1.0, 0.10, 0.01)
    w_type = st.slider("Type compatibility weight", 0.0, 1.0, 0.17, 0.01)
    w_len = st.slider("Length compatibility weight", 0.0, 1.0, 0.08, 0.01)

    run_btn = st.button("Generate Mapping", type="primary")


def preview_df(df: pd.DataFrame, label: str):
    st.subheader(f"{label} Preview")
    st.caption(f"{len(df):,} rows × {len(df.columns):,} columns")
    st.dataframe(df.head(50), use_container_width=True)


if run_btn:
    try:
        # Load raw tables
        t_df = load_uploaded_file(target_file, delimiter, target_sheet)
        s_df = load_uploaded_file(source_file, delimiter, source_sheet)

        # Make columns strings
        t_df.columns = pd.Index([str(c) for c in t_df.columns])
        s_df.columns = pd.Index([str(c) for c in s_df.columns])

        # Detect modes
        t_is_dict = is_dictionary_table(t_df)
        s_is_dict = is_dictionary_table(s_df)

        st.info(
            f"Detected modes — Target: **{'dictionary-table (rows=fields)' if t_is_dict else 'dataset (columns=fields)'}**, "
            f"Source: **{'dictionary-table (rows=fields)' if s_is_dict else 'dataset (columns=fields)'}**"
        )

        colA, colB = st.columns(2)
        with colA:
            preview_df(t_df, "Target")
        with colB:
            preview_df(s_df, "Source")

        with st.spinner("Profiling fields and computing matches..."):
            # Profile depending on mode
            t_profiles = profile_dataframe_as_dictionary(t_df) if t_is_dict else profile_dataframe_as_dataset(t_df, sample_size=sample_size)
            s_profiles = profile_dataframe_as_dictionary(s_df) if s_is_dict else profile_dataframe_as_dataset(s_df, sample_size=sample_size)

            mapping_df = find_best_matches(
                t_profiles,
                s_profiles,
                threshold=threshold,
                weights=(w_name, w_value, w_type, w_len),
            )

            schemas_df = pd.concat(
                [schema_table(t_profiles, "target"), schema_table(s_profiles, "source")],
                ignore_index=True
            )

            unmapped_target_df, unmapped_source_df = build_unmapped_lists(mapping_df, t_profiles, s_profiles)

            summary_df = pd.DataFrame([{
                "target_mode": "dictionary" if t_is_dict else "dataset",
                "source_mode": "dictionary" if s_is_dict else "dataset",
                "total_target_fields": int(len(mapping_df)),
                "matched_fields": int((mapping_df["best_source_field"] != "NO MATCH").sum()),
                "unmatched_target_fields": int(len(unmapped_target_df)),
                "unmatched_source_fields": int(len(unmapped_source_df)),
                "avg_match_pct_all": round(float(mapping_df["match_pct"].mean()), 2) if len(mapping_df) else 0.0,
                "avg_match_pct_matched": round(
                    float(mapping_df.loc[mapping_df["best_source_field"] != "NO MATCH", "match_pct"].mean()), 2
                ) if (mapping_df["best_source_field"] != "NO MATCH").any() else 0.0,
                "threshold": float(threshold),
                "weights": f"name={w_name:.2f}, value={w_value:.2f}, type={w_type:.2f}, len={w_len:.2f}",
            }])

            excel_bytes = build_excel_bytes(mapping_df, schemas_df, summary_df, unmapped_target_df, unmapped_source_df)

        st.divider()
        st.subheader("Mapping Results")
        st.dataframe(mapping_df, use_container_width=True)

        st.subheader("Unmapped Fields")
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Unmapped Target Fields (NO MATCH)")
            st.dataframe(unmapped_target_df, use_container_width=True)
        with c2:
            st.caption("Unmapped Source Fields (not matched by any target)")
            st.dataframe(unmapped_source_df, use_container_width=True)

        st.download_button(
            label="Download mapping workbook (mapping.xlsx)",
            data=excel_bytes,
            file_name="mapping.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
else:
    st.info("Upload both files, then click **Generate Mapping**.")

