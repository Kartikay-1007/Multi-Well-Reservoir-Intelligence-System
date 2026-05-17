# =========================================================
# GOVERNED SUBSURFACE INTERPRETATION ASSISTANT
# FINAL STABLE VERSION
# =========================================================

import os
import re
import json
import numpy as np
import pandas as pd

try:
    import lasio
except ImportError:
    lasio = None

try:
    import ollama
except ImportError:
    ollama = None

# =========================================================
# CONFIG
# =========================================================

MODEL_NAME = "phi3:mini"

DEFAULT_FOLDER_PATH = r"C:\Users\KGoel\Downloads\Well_Logs_Sample_Data"
folder_path = os.environ.get(
    "WELL_LOG_FOLDER",
    DEFAULT_FOLDER_PATH
)

CACHE_VERSION = "zone-cache-v2"
CACHE_PATH = "final_df_cache.pkl"
CACHE_METADATA_PATH = "final_df_cache_metadata.json"

UNSUPPORTED_MESSAGE = (
    "Unsupported query. "
    "Please use supported analytical capabilities."
)

RESTRICTED_MESSAGE = (
    "Final engineering, drilling, and production decisions "
    "require human review."
)

CAPABILITY_PRIORITY = [
    "restricted",
    "analytics",
    "filter_zones",
    "retrieve_zones",
    "compare_wells",
    "interpretation"
]

CAPABILITY_REGISTRY = {
    "restricted": {
        "entities": [
            "drill",
            "drilling",
            "production",
            "produce",
            "recommend",
            "ranking",
            "rank wells",
            "should we"
        ],
        "response_type": "error"
    },
    "analytics": {
        "entities": [
            "porosity distribution",
            "permeability distribution",
            "inclination distribution",
            "trajectory distribution",
            "fluid distribution",
            "quality distribution",
            "exposure distribution",
            "distribution",
            "statistics",
            "stats"
        ],
        "response_type": "analytics_table"
    },
    "filter_zones": {
        "entities": [
            "good zones",
            "poor zones",
            "poor quality",
            "human interpretation",
            "high permeability",
            "high porosity",
            "vertical wells",
            "deviated wells",
            "horizontal wells"
        ],
        "response_type": "table"
    },
    "retrieve_zones": {
        "entities": [
            "zones",
            "intervals"
        ],
        "response_type": "table"
    },
    "compare_wells": {
        "entities": [
            "compare",
            "compare wells",
            "comparison",
            "difference",
            "vs",
            "versus"
        ],
        "response_type": "well_comparison"
    },
    "interpretation": {
        "entities": [
            "interpret well",
            "analyze well",
            "summarize well",
            "reservoir trend",
            "fluid distribution",
            "quality distribution",
            "exposure trend",
            "reservoir quality"
        ],
        "response_type": "llm"
    }
}

FILTER_RULES = [
    {
        "name": "good_zones",
        "terms": ["good"],
        "subjects": ["zone", "interval"],
        "operation": "equals",
        "column": "quality",
        "value": "Good"
    },
    {
        "name": "moderate_zones",
        "terms": ["moderate"],
        "subjects": ["zone", "interval", "quality"],
        "operation": "equals",
        "column": "quality",
        "value": "Moderate"
    },
    {
        "name": "poor_zones",
        "terms": ["poor"],
        "subjects": ["zone", "interval", "quality"],
        "operation": "equals",
        "column": "quality",
        "value": "Poor"
    },
    {
        "name": "human_review",
        "terms": ["human", "interpretation"],
        "operation": "contains",
        "column": "decision",
        "value": "Human"
    },
    {
        "name": "human_review_required",
        "terms": ["review"],
        "subjects": ["zone", "interval", "human"],
        "operation": "contains",
        "column": "decision",
        "value": "Human"
    },
    {
        "name": "high_permeability",
        "terms": ["high", "permeability"],
        "operation": "top_n",
        "column": "perm",
        "ascending": False,
        "limit": 10
    },
    {
        "name": "high_porosity",
        "terms": ["high", "porosity"],
        "operation": "top_n",
        "column": "phi",
        "ascending": False,
        "limit": 10
    },
    {
        "name": "hydrocarbon_zones",
        "terms": ["hydrocarbon"],
        "subjects": ["zone", "interval", "fluid"],
        "operation": "equals",
        "column": "fluid",
        "value": "Hydrocarbon"
    },
    {
        "name": "water_bearing_zones",
        "terms": ["water"],
        "subjects": ["zone", "interval", "fluid", "bearing"],
        "operation": "equals",
        "column": "fluid",
        "value": "Water-bearing"
    },
    {
        "name": "transition_zones",
        "terms": ["transition"],
        "subjects": ["zone", "interval", "fluid"],
        "operation": "equals",
        "column": "fluid",
        "value": "Transition zone"
    },
    {
        "name": "high_exposure_zones",
        "terms": ["high", "exposure"],
        "operation": "equals",
        "column": "exposure",
        "value": "High"
    },
    {
        "name": "moderate_exposure_zones",
        "terms": ["moderate", "exposure"],
        "operation": "equals",
        "column": "exposure",
        "value": "Moderate"
    },
    {
        "name": "low_exposure_zones",
        "terms": ["low", "exposure"],
        "operation": "equals",
        "column": "exposure",
        "value": "Low"
    },
    {
        "name": "vertical_wells",
        "terms": ["vertical"],
        "subjects": ["well"],
        "operation": "equals",
        "column": "well_type",
        "value": "Vertical",
        "columns": ["well_name"]
    },
    {
        "name": "deviated_wells",
        "terms": ["deviated"],
        "subjects": ["well"],
        "operation": "equals",
        "column": "well_type",
        "value": "Deviated",
        "columns": ["well_name"]
    },
    {
        "name": "horizontal_wells",
        "terms": ["horizontal"],
        "subjects": ["well"],
        "operation": "equals",
        "column": "well_type",
        "value": "Horizontal",
        "columns": ["well_name"]
    }
]

TABLE_COLUMNS = [
    "well_name",
    "depth_min",
    "depth_max",
    "quality",
    "fluid",
    "perm",
    "phi",
    "well_type",
    "inclination",
    "azimuth",
    "tvd",
    "exposure",
    "decision"
]

SUMMARY_COLUMNS = [
    "quality",
    "fluid",
    "decision",
    "well_type"
]

ANALYTIC_METRICS = {
    "porosity": "phi",
    "permeability": "perm",
    "inclination": "inclination",
    "azimuth": "azimuth",
    "tvd": "tvd"
}

ANALYTIC_CATEGORIES = {
    "quality": "quality",
    "fluid": "fluid",
    "exposure": "exposure",
    "trajectory": "well_type",
    "well_type": "well_type"
}

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def build_response(
    response_type,
    data=None,
    message="",
    confidence=1.0,
    status="success",
    capability="unsupported"
):

    return {
        "status": status,
        "capability": capability,
        "response_type": response_type,
        "data": data,
        "message": message,
        "confidence": confidence
    }


def tokenize(text):

    raw_tokens = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    tokens = set(raw_tokens)

    tokens.update(
        token[:-1]
        for token in raw_tokens
        if token.endswith("s") and len(token) > 3
    )

    normalized_tokens = {
        "dev": "deviated",
        "deviation": "deviated",
        "vert": "vertical",
        "vrt": "vertical",
        "hz": "horizontal",
        "horiz": "horizontal",
        "horz": "horizontal",
        "perm": "permeability",
        "poro": "porosity",
        "phi": "porosity",
        "hc": "hydrocarbon",
        "waterbearing": "water",
        "dist": "distribution",
        "trend": "distribution",
        "trends": "distribution",
        "statistical": "statistics",
        "avg": "average",
        "best": "high",
        "highest": "high",
        "higher": "high",
        "top": "high",
        "maximum": "high",
        "max": "high",
        "lowest": "low",
        "lower": "low",
        "minimum": "low",
        "min": "low"
    }

    tokens.update(
        normalized_tokens[token]
        for token in raw_tokens
        if token in normalized_tokens
    )

    return tokens


def entity_tokens(entity):

    return tokenize(entity)


def entity_match(entity, query_tokens):

    tokens = entity_tokens(entity)

    if len(tokens) == 0:
        return False

    return tokens.issubset(query_tokens)


def any_entity_match(entities, query_tokens):

    return any(
        entity_match(entity, query_tokens)
        for entity in entities
    )


def restricted_query_matches(query, query_tokens):

    if any_entity_match(
        CAPABILITY_REGISTRY["restricted"]["entities"],
        query_tokens
    ):
        return True

    analytical_subjects = {
        "zone",
        "interval",
        "porosity",
        "permeability",
        "fluid",
        "quality",
        "exposure"
    }

    if (
        "best" in query_tokens
        and "well" in query_tokens
        and len(analytical_subjects.intersection(query_tokens)) == 0
    ):
        return True

    return False


def analytics_query_matches(query_tokens):

    narration_terms = {
        "summarize",
        "summary",
        "interpret",
        "analyze",
        "explain",
        "describe"
    }

    if len(narration_terms.intersection(query_tokens)) > 0:
        return False

    analytics_terms = {
        "distribution",
        "trend",
        "trends",
        "statistics",
        "statistic",
        "stats",
        "stat",
        "trend",
        "trends",
        "average",
        "mean",
        "median"
    }

    analytic_subjects = set(ANALYTIC_METRICS).union(
        set(ANALYTIC_CATEGORIES)
    )

    return (
        len(analytics_terms.intersection(query_tokens)) > 0
        and len(analytic_subjects.intersection(query_tokens)) > 0
    )


def extract_wells(query, df):

    requested_wells = extract_requested_wells(query)

    valid_wells = set(df["well_name"].unique())

    return [
        w for w in requested_wells
        if w in valid_wells
    ]


def extract_requested_wells(query):

    return re.findall(
        r"\b[A-Z]\d+\b",
        query.upper()
    )


def get_invalid_wells(query, df):

    requested_wells = extract_requested_wells(query)

    valid_wells = set(df["well_name"].unique())

    return [
        w for w in requested_wells
        if w not in valid_wells
    ]


def invalid_well_response(invalid_wells):

    return build_response(
        response_type="error",
        data=None,
        message=(
            "No matching records found for requested well(s): "
            f"{', '.join(invalid_wells)}."
        ),
        confidence=0.0,
        status="invalid_well",
        capability="well_validation"
    )


def scope_to_wells(df, wells):

    if len(wells) == 0:
        return df

    return df[
        df["well_name"].isin(wells)
    ]


def classify_intent(query):

    query_tokens = tokenize(query)

    for capability in CAPABILITY_PRIORITY:

        if capability == "restricted":

            if restricted_query_matches(query, query_tokens):
                return capability

            continue

        if capability == "analytics":

            if analytics_query_matches(query_tokens):
                return capability

            continue

        if capability == "filter_zones":

            if any(
                filter_rule_matches(rule, query_tokens)
                for rule in FILTER_RULES
            ):
                return capability

            continue

        capability_config = CAPABILITY_REGISTRY[capability]

        if any_entity_match(
            capability_config["entities"],
            query_tokens
        ):

            return capability

    return "unsupported"

# =========================================================
# DATA LOADING
# =========================================================

def load_deviation(file_path):

    dev_df = pd.read_csv(
        file_path,
        sep=r"\s+",
        comment="#"
    )

    dev_df = dev_df.rename(columns={
        "MD": "depth",
        "TVD": "tvd",
        "INCL": "inclination",
        "AZIM": "azimuth"
    })

    return dev_df[
        [
            "depth",
            "tvd",
            "inclination",
            "azimuth"
        ]
    ]

# =========================================================
# INTERPRETATION LOGIC
# =========================================================

def classify_exposure(incl):

    if incl > 60:
        return "High"

    elif incl > 30:
        return "Moderate"

    return "Low"


def classify_well(incl):

    if incl > 60:
        return "Horizontal"

    elif incl > 30:
        return "Deviated"

    return "Vertical"


def detect_fluid(row):

    if row["rt"] > 5 and row["gr"] < 80:
        return "Hydrocarbon"

    elif row["rt"] > 2:
        return "Transition zone"

    return "Water-bearing"


def classify_reservoir_quality(row):

    if row["phi"] > 0.0025 and row["perm"] > 0.0015:
        return "Good"

    elif row["phi"] > 0.002:
        return "Moderate"

    return "Poor"


def validate_row(row):

    issues = []

    if pd.isna(row["gr"]):
        issues.append("Missing GR")

    if pd.isna(row["rt"]) or row["rt"] <= 0:
        issues.append("Invalid RT")

    if pd.isna(row["phi"]) or row["phi"] <= 0:
        issues.append("Invalid PHI")

    if len(issues) == 0:

        return (
            "Auto interpretation",
            1.0,
            "None"
        )

    elif len(issues) <= 2:

        return (
            "Use with caution",
            0.7,
            ", ".join(issues)
        )

    return (
        "Human interpretation required",
        0.4,
        ", ".join(issues)
    )


# =========================================================
# PROCESS WELL
# =========================================================

def process_well(file_path):

    if lasio is None:
        raise ImportError(
            "lasio is required to process LAS files. "
            "Install it with `pip install lasio`, or provide a valid "
            "processed cache."
        )

    well_name = os.path.splitext(
        os.path.basename(file_path)
    )[0]

    dev_path = os.path.join(
        os.path.dirname(file_path),
        f"{well_name}.dev"
    )

    if not os.path.exists(dev_path):

        print(f"No deviation file for {well_name}")

        return None

    las = lasio.read(file_path)

    df = las.df().reset_index()

    dev_df = load_deviation(dev_path)

    rename_map = {

        "DEPT": "depth",
        "DEPTH": "depth",

        "GR": "gr",
        "GAMMA": "gr",

        "RT": "rt",
        "RESISTIVITY": "rt",

        "PHI": "phi",
        "POROSITY": "phi",

        "PERM": "perm",

        "LITH": "lith"
    }

    df = df.rename(columns={
        k: v
        for k, v in rename_map.items()
        if k in df.columns
    })

    df = df.replace(-999.25, np.nan)

    df = df.dropna(
        subset=["gr", "rt", "phi"]
    )

    df = pd.merge_asof(
        df.sort_values("depth"),
        dev_df.sort_values("depth"),
        on="depth",
        direction="nearest"
    )

    df["zone_id"] = df.index // 20

    zone_df = df.groupby("zone_id").agg({

        "depth": ["min", "max"],
        "gr": "mean",
        "rt": "mean",
        "phi": "mean",
        "perm": "mean",
        "inclination": "mean",
        "azimuth": "mean",
        "tvd": "mean"

    }).reset_index()

    zone_df.columns = [

        "zone_id",
        "depth_min",
        "depth_max",
        "gr",
        "rt",
        "phi",
        "perm",
        "inclination",
        "azimuth",
        "tvd"
    ]

    zone_df["fluid"] = zone_df.apply(
        detect_fluid,
        axis=1
    )

    zone_df["quality"] = zone_df.apply(
        classify_reservoir_quality,
        axis=1
    )

    zone_df["exposure"] = zone_df[
        "inclination"
    ].apply(classify_exposure)

    zone_df["well_type"] = zone_df[
        "inclination"
    ].apply(classify_well)

    zone_df[
        [
            "decision",
            "confidence",
            "issues"
        ]
    ] = zone_df.apply(
        lambda row: pd.Series(
            validate_row(row)
        ),
        axis=1
    )

    zone_df["well_name"] = well_name

    return zone_df


# =========================================================
# LOAD ALL WELLS WITH CACHE
# =========================================================

def list_source_files(folder_path):

    source_files = []

    if not os.path.isdir(folder_path):
        return source_files

    for file in sorted(os.listdir(folder_path)):

        path = os.path.join(folder_path, file)

        if not os.path.isfile(path):
            continue

        source_files.append(path)

    return source_files


def build_source_signature(folder_path):

    signature = {
        "cache_version": CACHE_VERSION,
        "folder_path": folder_path,
        "files": []
    }

    for path in list_source_files(folder_path):

        stat = os.stat(path)

        signature["files"].append({
            "name": os.path.basename(path),
            "size": int(stat.st_size),
            "modified_ns": int(stat.st_mtime_ns)
        })

    return signature


def load_cache_metadata():

    if not os.path.exists(CACHE_METADATA_PATH):
        return None

    with open(CACHE_METADATA_PATH, "r") as file:
        return json.load(file)


def save_cache_metadata(signature):

    with open(CACHE_METADATA_PATH, "w") as file:
        json.dump(
            signature,
            file,
            indent=2
        )


def cache_is_valid(current_signature):

    if not os.path.exists(CACHE_PATH):
        return False

    cached_signature = load_cache_metadata()

    return cached_signature == current_signature


def build_final_dataframe(folder_path):

    all_wells = []

    if not os.path.isdir(folder_path):
        return pd.DataFrame()

    for file in os.listdir(folder_path):

        if file.endswith(".dev"):
            continue

        path = os.path.join(folder_path, file)

        if not os.path.isfile(path):
            continue

        well_data = process_well(path)

        if well_data is not None:
            all_wells.append(well_data)

    if len(all_wells) == 0:
        return pd.DataFrame()

    return pd.concat(
        all_wells,
        ignore_index=True
    )


def load_final_dataframe(folder_path):

    if not os.path.isdir(folder_path):

        if os.path.exists(CACHE_PATH):
            print(
                "Source folder not found. "
                "Loading processed well data from cache..."
            )
            return pd.read_pickle(CACHE_PATH)

        print(
            "Source folder not found and no processed cache is available."
        )
        return pd.DataFrame()

    current_signature = build_source_signature(folder_path)

    if cache_is_valid(current_signature):
        print("Loading processed well data from cache...")
        return pd.read_pickle(CACHE_PATH)

    print("Building processed well data from LAS/deviation files...")

    df = build_final_dataframe(folder_path)

    df.to_pickle(CACHE_PATH)
    save_cache_metadata(current_signature)

    print("Processed well data cache updated.")

    return df


final_df = load_final_dataframe(folder_path)

# =========================================================
# FILTER ENGINE
# =========================================================

def apply_filter_rule(df, rule, project=True):

    operation = rule["operation"]
    column = rule["column"]

    if column not in df.columns:
        return pd.DataFrame()

    if operation == "equals":
        result = df[
            df[column].astype(str).str.casefold()
            == str(rule["value"]).casefold()
        ]

    elif operation == "contains":
        result = df[
            df[column].astype(str).str.contains(
                str(rule["value"]),
                case=False,
                na=False
            )
        ]

    elif operation == "top_n":
        result = (
            df.sort_values(
                by=column,
                ascending=rule.get("ascending", False)
            )
            .head(rule.get("limit", 10))
        )

    else:
        return pd.DataFrame()

    columns = rule.get("columns")

    if project and columns is not None:
        available_columns = [
            c for c in columns
            if c in result.columns
        ]

        return result[available_columns].drop_duplicates()

    return result


def filter_rule_matches(rule, query_tokens):

    if "entities" in rule and any_entity_match(
        rule["entities"],
        query_tokens
    ):
        return True

    required_terms = set(rule.get("terms", []))

    if not required_terms.issubset(query_tokens):
        return False

    subjects = set(rule.get("subjects", []))

    if len(subjects) == 0:
        return True

    return len(subjects.intersection(query_tokens)) > 0


def apply_categorical_group(df, rules):

    column = rules[0]["column"]

    if column not in df.columns:
        return pd.DataFrame()

    values = {
        str(rule["value"]).casefold()
        for rule in rules
    }

    return df[
        df[column]
        .astype(str)
        .str.casefold()
        .isin(values)
    ]


def project_filter_result(result, matched_rules):

    if any(
        "columns" not in rule
        for rule in matched_rules
    ):
        return result

    projection_sets = [
        tuple(rule["columns"])
        for rule in matched_rules
        if "columns" in rule
    ]

    if len(projection_sets) == 0:
        return result

    if len(set(projection_sets)) != 1:
        return result

    available_columns = [
        c for c in projection_sets[0]
        if c in result.columns
    ]

    if len(available_columns) == 0:
        return result

    return result[available_columns].drop_duplicates()


def trajectory_query_matches(query_tokens):

    return len(
        {
            "trajectory",
            "inclination",
            "azimuth",
            "tvd"
        }.intersection(query_tokens)
    ) > 0


def apply_matched_filter_rules(scoped_df, matched_rules):

    result = scoped_df
    categorical_groups = {}
    ranking_rules = []
    other_rules = []

    for rule in matched_rules:

        if rule["operation"] == "top_n":
            ranking_rules.append(rule)
            continue

        if rule["operation"] == "equals":
            categorical_groups.setdefault(
                rule["column"],
                []
            ).append(rule)
            continue

        other_rules.append(rule)

    for rules in categorical_groups.values():

        result = apply_categorical_group(
            result,
            rules
        )

    for rule in other_rules:

        result = apply_filter_rule(
            result,
            rule,
            project=False
        )

    for rule in ranking_rules:

        result = apply_filter_rule(
            result,
            rule,
            project=False
        )

    return result


def get_matched_filter_rules(query_tokens):

    return [
        rule for rule in FILTER_RULES
        if filter_rule_matches(
            rule,
            query_tokens
        )
    ]


def execute_filter_query(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return pd.DataFrame()

    query_tokens = tokenize(query)
    wells = extract_wells(query, df)
    scoped_df = scope_to_wells(df, wells)

    matched_rules = get_matched_filter_rules(query_tokens)

    if len(matched_rules) == 0:
        return pd.DataFrame()

    result = apply_matched_filter_rules(
        scoped_df,
        matched_rules
    )

    if trajectory_query_matches(query_tokens):
        return result

    return project_filter_result(
        result,
        matched_rules
    )


def execute_filter_capability(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return invalid_well_response(invalid_wells)

    return build_response(
        response_type="table",
        data=execute_filter_query(query, df),
        message="Filter results",
        capability="filter_zones"
    )

# =========================================================
# SUMMARIZATION
# =========================================================

def summarize_well(df):

    summary = {}

    summary["well_name"] = str(
        df["well_name"].iloc[0]
    )

    summary["total_intervals"] = int(
        len(df)
    )

    summary["avg_phi"] = round(
        float(df["phi"].mean()),
        5
    )

    summary["avg_perm"] = round(
        float(df["perm"].mean()),
        5
    )

    summary["good_zones"] = int(
        len(
            df[
                df["quality"] == "Good"
            ]
        )
    )

    summary["moderate_zones"] = int(
        len(
            df[
                df["quality"] == "Moderate"
            ]
        )
    )

    summary["poor_zones"] = int(
        len(
            df[
                df["quality"] == "Poor"
            ]
        )
    )

    summary["dominant_fluid"] = str(
        df["fluid"]
        .mode()[0]
    )

    summary["dominant_exposure"] = str(
        df["exposure"]
        .mode()[0]
    )

    top_intervals = (
        df.sort_values(
            by="perm",
            ascending=False
        )
        .head(3)
    )

    summary["top_intervals"] = []

    for _, row in top_intervals.iterrows():

        summary["top_intervals"].append({

            "depth": (
                f"{round(row['depth_min'],2)}"
                f"-"
                f"{round(row['depth_max'],2)} m"
            ),

            "quality": str(row["quality"]),

            "fluid": str(row["fluid"]),

            "perm": round(
                float(row["perm"]),
                5
            ),

            "phi": round(
                float(row["phi"]),
                5
            )
        })

    return summary


def summarize_multiple_wells(df):

    summaries = []

    for well in df["well_name"].unique():

        well_df = df[
            df["well_name"] == well
        ]

        summaries.append(
            summarize_well(well_df)
        )

    return summaries


def summarize_category_by_well(df, column):

    summaries = []

    for well in df["well_name"].unique():

        well_df = df[
            df["well_name"] == well
        ]

        counts = (
            well_df[column]
            .value_counts()
            .to_dict()
        )

        percentages = {
            key: round(
                value / len(well_df) * 100,
                2
            )
            for key, value in counts.items()
        }

        summaries.append({
            "well_name": str(well),
            "total_zones": int(len(well_df)),
            f"{column}_counts": counts,
            f"{column}_percentages": percentages,
            f"dominant_{column}": str(
                well_df[column].mode()[0]
            )
        })

    return summaries


def summarize_exposure_trend_facts(df):

    rows = []

    for well in df["well_name"].unique():

        well_df = df[
            df["well_name"] == well
        ]

        percentages = (
            well_df["exposure"]
            .value_counts(normalize=True)
            .mul(100)
            .round(1)
            .to_dict()
        )

        rows.append({
            "well": str(well),
            "dominant": str(well_df["exposure"].mode()[0]),
            "high_pct": float(percentages.get("High", 0.0)),
            "moderate_pct": float(percentages.get("Moderate", 0.0)),
            "low_pct": float(percentages.get("Low", 0.0))
        })

    dominant_counts = {}

    for row in rows:
        dominant_counts[row["dominant"]] = (
            dominant_counts.get(row["dominant"], 0) + 1
        )

    high_exposure_wells = [
        f"{row['well']} ({row['high_pct']}% High)"
        for row in rows
        if row["high_pct"] > 0
    ]

    low_dominant_wells = [
        row["well"]
        for row in rows
        if row["dominant"] == "Low"
    ]

    moderate_dominant_wells = [
        row["well"]
        for row in rows
        if row["dominant"] == "Moderate"
    ]

    return {
        "term_definition": "Exposure is trajectory/reservoir exposure class only; it is not fluid or hydrocarbon presence.",
        "total_wells": int(len(rows)),
        "dominant_exposure_counts": dominant_counts,
        "moderate_dominant_wells": moderate_dominant_wells,
        "low_dominant_wells": low_dominant_wells,
        "wells_with_high_exposure_zones": high_exposure_wells
    }


def summarize_trajectory_by_well(df):

    summaries = []

    for well in df["well_name"].unique():

        well_df = df[
            df["well_name"] == well
        ]

        summaries.append({
            "well_name": str(well),
            "total_zones": int(len(well_df)),
            "avg_inclination": round(
                float(well_df["inclination"].mean()),
                3
            ),
            "max_inclination": round(
                float(well_df["inclination"].max()),
                3
            ),
            "avg_tvd": round(
                float(well_df["tvd"].mean()),
                3
            ),
            "well_type_counts": (
                well_df["well_type"]
                .value_counts()
                .to_dict()
            )
        })

    return summaries


def build_llm_summary(query, df):

    query_tokens = tokenize(query)

    if "exposure" in query_tokens:
        return {
            "summary_focus": "exposure trends",
            "facts": summarize_exposure_trend_facts(df)
        }

    if "fluid" in query_tokens:
        return {
            "summary_focus": "fluid distribution",
            "wells": summarize_category_by_well(
                df,
                "fluid"
            )
        }

    if "quality" in query_tokens:
        return {
            "summary_focus": "reservoir quality",
            "wells": summarize_category_by_well(
                df,
                "quality"
            )
        }

    if "trajectory" in query_tokens:
        return {
            "summary_focus": "trajectory",
            "wells": summarize_trajectory_by_well(df)
        }

    if df["well_name"].nunique() == 1:
        return summarize_well(df)

    return summarize_multiple_wells(df)


# =========================================================
# COMPARISON ENGINE
# =========================================================

def compare_wells(df, wells):

    comparison = []

    for well in wells:

        well_df = df[
            df["well_name"] == well
        ]

        comparison.append({

            "well_name": well,

            "avg_phi": round(
                float(
                    well_df["phi"].mean()
                ),
                5
            ),

            "avg_perm": round(
                float(
                    well_df["perm"].mean()
                ),
                5
            ),

            "good_zones": int(
                len(
                    well_df[
                        well_df["quality"] == "Good"
                    ]
                )
            ),

            "dominant_fluid": str(
                well_df["fluid"]
                .mode()[0]
            ),

            "dominant_exposure": str(
                well_df["exposure"]
                .mode()[0]
            )
        })

    return comparison


# =========================================================
# EXECUTION ENGINE
# =========================================================

def extract_analytic_columns(query_tokens):

    metrics = [
        column for token, column in ANALYTIC_METRICS.items()
        if token in query_tokens
    ]

    if "trajectory" in query_tokens:
        metrics.extend([
            "inclination",
            "azimuth",
            "tvd"
        ])

    categories = [
        column for token, column in ANALYTIC_CATEGORIES.items()
        if token in query_tokens and token != "trajectory"
    ]

    return list(dict.fromkeys(metrics)), list(dict.fromkeys(categories))


def scope_query_rows(query, df):

    query_tokens = tokenize(query)
    wells = extract_wells(query, df)
    scoped_df = scope_to_wells(df, wells)
    matched_rules = get_matched_filter_rules(query_tokens)

    if len(matched_rules) == 0:
        return scoped_df

    return apply_matched_filter_rules(
        scoped_df,
        matched_rules
    )


def choose_group_columns(query_tokens, scoped_df):

    if "well_name" in scoped_df.columns:

        scoped_wells = scoped_df["well_name"].nunique()

        if (
            scoped_wells > 1
            and (
                "across" in query_tokens
                or "between" in query_tokens
                or "compare" in query_tokens
            )
        ):
            return ["well_name"]

    if (
        "across" in query_tokens
        and "well" in query_tokens
        and "well_name" in scoped_df.columns
        and scoped_df["well_name"].nunique() > 1
    ):
        return ["well_name"]

    if (
        "well" in query_tokens
        and "well_name" in scoped_df.columns
        and not {
            "vertical",
            "deviated",
            "horizontal"
        }.intersection(query_tokens)
    ):
        return ["well_name"]

    if {
        "vertical",
        "deviated",
        "horizontal",
        "trajectory"
    }.intersection(query_tokens) and "well_type" in scoped_df.columns:
        return ["well_type"]

    return []


def build_numeric_distribution(df, metric_columns, group_columns):

    rows = []

    if len(group_columns) > 0:
        grouped = df.groupby(group_columns, dropna=False)
    else:
        grouped = [("All", df)]

    for group_key, group_df in grouped:

        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        group_values = dict(zip(group_columns, group_key))

        if len(group_columns) == 0:
            group_values["group"] = "All"

        for column in metric_columns:

            if column not in group_df.columns:
                continue

            series = group_df[column].dropna()

            if len(series) == 0:
                continue

            row = dict(group_values)
            row.update({
                "metric": column,
                "samples": int(series.count()),
                "average": round(float(series.mean()), 6),
                "minimum": round(float(series.min()), 6),
                "p25_lower_quartile": round(float(series.quantile(0.25)), 6),
                "median": round(float(series.median()), 6),
                "p75_upper_quartile": round(float(series.quantile(0.75)), 6),
                "maximum": round(float(series.max()), 6),
                "variability_std": round(float(series.std()), 6)
            })
            rows.append(row)

    return pd.DataFrame(rows)


def build_categorical_distribution(df, category_columns, group_columns):

    rows = []

    if len(group_columns) > 0:
        grouped = df.groupby(group_columns, dropna=False)
    else:
        grouped = [("All", df)]

    for group_key, group_df in grouped:

        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        group_values = dict(zip(group_columns, group_key))

        if len(group_columns) == 0:
            group_values["group"] = "All"

        for column in category_columns:

            if column not in group_df.columns:
                continue

            counts = group_df[column].value_counts(dropna=False)

            for value, count in counts.items():
                row = dict(group_values)
                row.update({
                    "category": column,
                    "value": str(value),
                    "count": int(count),
                    "percent": round(
                        float(count / len(group_df) * 100),
                        2
                    )
                })
                rows.append(row)

    return pd.DataFrame(rows)


def execute_analytics_query(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return invalid_well_response(invalid_wells)

    query_tokens = tokenize(query)
    scoped_df = scope_query_rows(query, df)
    metric_columns, category_columns = extract_analytic_columns(query_tokens)
    group_columns = choose_group_columns(query_tokens, scoped_df)

    if len(scoped_df) == 0:
        result = pd.DataFrame()
    elif len(metric_columns) > 0:
        result = build_numeric_distribution(
            scoped_df,
            metric_columns,
            group_columns
        )
    else:
        result = build_categorical_distribution(
            scoped_df,
            category_columns,
            group_columns
        )

    return build_response(
        response_type="analytics_table",
        data=result,
        message="Deterministic analytics distribution",
        capability="analytics"
    )


def execute_zone_retrieval(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return pd.DataFrame()

    wells = extract_wells(query, df)

    return scope_to_wells(
        df,
        wells
    )


def execute_retrieval_capability(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return invalid_well_response(invalid_wells)

    return build_response(
        response_type="table",
        data=execute_zone_retrieval(query, df),
        message="Zone retrieval",
        capability="retrieve_zones"
    )


def execute_comparison_query(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return invalid_well_response(invalid_wells)

    wells = extract_wells(
        query,
        df
    )

    if len(wells) < 2:

        return build_response(
            response_type="error",
            message="Please specify at least two wells.",
            capability="compare_wells"
        )

    filtered_df = scope_to_wells(
        df,
        wells
    )

    return build_response(
        response_type="well_comparison",
        data=compare_wells(
            filtered_df,
            wells
        ),
        message="Well comparison",
        capability="compare_wells"
    )


def execute_interpretation_query(query, df):

    invalid_wells = get_invalid_wells(query, df)

    if len(invalid_wells) > 0:
        return invalid_well_response(invalid_wells)

    wells = extract_wells(
        query,
        df
    )

    filtered_df = scope_to_wells(
        df,
        wells
    )

    summary = build_llm_summary(
        query,
        filtered_df
    )

    return build_response(
        response_type="llm",
        data=summary,
        message="Interpretation summary",
        capability="interpretation"
    )


CAPABILITY_EXECUTORS = {
    "analytics": execute_analytics_query,
    "filter_zones": execute_filter_capability,
    "retrieve_zones": execute_retrieval_capability,
    "compare_wells": execute_comparison_query,
    "interpretation": execute_interpretation_query
}


def orchestrate(query, df):

    capability = classify_intent(query)

    if capability == "restricted":

        return build_response(
            response_type="error",
            data=None,
            message=RESTRICTED_MESSAGE,
            capability="restricted"
        )

    if capability == "unsupported":

        return build_response(
            response_type="error",
            data=None,
            message=UNSUPPORTED_MESSAGE,
            confidence=0.0,
            status="unsupported",
            capability="unsupported"
        )

    executor = CAPABILITY_EXECUTORS[capability]

    return executor(
        query,
        df
    )


# =========================================================
# FORMATTER
# =========================================================

def format_table(data):

    if data is None or len(data) == 0:
        return "No matching records found."

    cols = [
        c for c in TABLE_COLUMNS
        if c in data.columns
    ]

    if len(cols) == 0:
        cols = list(data.columns)

    table = (
        data[cols]
        .head(20)
        .to_string(index=False)
    )

    summary = []

    for column in SUMMARY_COLUMNS:

        if column in data.columns:

            counts = (
                data[column]
                .value_counts()
                .to_dict()
            )

            summary.append(
                f"{column.title()} Distribution: {counts}"
            )

    if len(summary) == 0:
        return table

    return (
        f"{table}\n\n"
        f"Summary:\n"
        f"{chr(10).join(summary)}"
    )


def format_well_comparison(data):

    lines = [
        "Well Comparison Results\n"
    ]

    for item in data:

        lines.append(
            f"Well: {item['well_name']}\n"
            f"Average Porosity: {item['avg_phi']}\n"
            f"Average Permeability: {item['avg_perm']}\n"
            f"Good Zones: {item['good_zones']}\n"
            f"Dominant Fluid: {item['dominant_fluid']}\n"
            f"Dominant Exposure: {item['dominant_exposure']}\n"
        )

    return "\n".join(lines)


def format_analytics_table(data):

    if data is None or len(data) == 0:
        return "No matching records found."

    display_data = data.copy()

    metric_names = {
        "phi": "Porosity (PHI)",
        "perm": "Permeability",
        "inclination": "Inclination (deg)",
        "azimuth": "Azimuth (deg)",
        "tvd": "True Vertical Depth (TVD)"
    }

    group_columns = [
        c for c in [
            "well_name",
            "well_type",
            "group"
        ]
        if c in display_data.columns
    ]

    if "metric" in display_data.columns:

        rows = []

        for _, row in display_data.iterrows():

            formatted_row = {}

            for column in group_columns:
                formatted_row[column] = row[column]

            formatted_row.update({
                "Measurement": metric_names.get(
                    row["metric"],
                    row["metric"]
                ),
                "Zones Used": int(row["samples"]),
                "Average": row["average"],
                "Observed Range": (
                    f"{row['minimum']} to {row['maximum']}"
                ),
                "Typical Range": (
                    f"{row['p25_lower_quartile']} to "
                    f"{row['p75_upper_quartile']}"
                ),
                "Median": row["median"],
                "Variability": row["variability_std"]
            })

            rows.append(formatted_row)

        return pd.DataFrame(rows).to_string(index=False)

    if "category" in display_data.columns:

        display_data = display_data.rename(columns={
            "category": "Category",
            "value": "Result",
            "count": "Zones Used",
            "percent": "Percent"
        })

        return display_data.to_string(index=False)

    return display_data.to_string(index=False)


def format_response(response):

    response_type = response["response_type"]

    if response_type == "table":
        return format_table(response["data"])

    if response_type == "well_comparison":
        return format_well_comparison(response["data"])

    if response_type == "analytics_table":
        return format_analytics_table(response["data"])

    if response_type == "error":
        return response["message"]

    return str(response["data"])

# =========================================================
# LLM ENGINE
# =========================================================

def deterministic_narration_fallback(summary):

    if not isinstance(summary, dict):
        return None

    if summary.get("summary_focus") == "exposure trends":

        facts = summary["facts"]

        dominant_counts = facts["dominant_exposure_counts"]
        high_wells = facts["wells_with_high_exposure_zones"]
        low_wells = facts["low_dominant_wells"]

        return (
            "Observed Trend:\n"
            f"- Exposure is predominantly Moderate across "
            f"{dominant_counts.get('Moderate', 0)} of "
            f"{facts['total_wells']} wells; Low is dominant in "
            f"{dominant_counts.get('Low', 0)} wells.\n"
            "Key Wells:\n"
            f"- High-exposure zones occur in {', '.join(high_wells)}; "
            f"Low-dominant wells are {', '.join(low_wells)}.\n"
            "Governance Note:\n"
            "- This is a governed interpretation summary from "
            "structured exposure classes; it is not a drilling or "
            "production recommendation."
        )

    return None


def llm_response_is_safe(content, summary):

    if not isinstance(summary, dict):
        return True

    if summary.get("summary_focus") != "exposure trends":
        return True

    lower_content = content.lower()

    if "hydrocarbon" in lower_content or "fluid" in lower_content:
        return False

    facts = summary["facts"]

    required_terms = [
        str(facts["total_wells"]),
        "moderate",
        "low",
        "b4",
        "c4"
    ]

    return all(
        term in lower_content
        for term in required_terms
    )


def run_llm(query, summary):

    if ollama is None:
        fallback = deterministic_narration_fallback(summary)

        if fallback is not None:
            return fallback

        return (
            "LLM narration is unavailable because the ollama "
            "Python package is not installed in this environment."
        )

    context = json.dumps(
        summary,
        separators=(",", ":"),
        default=str
    )

    prompt = f"""
Rewrite deterministic JSON facts as a concise governed petroleum summary.

STRICT RULES:
- Use ONLY provided facts
- DO NOT invent wells
- DO NOT invent intervals
- DO NOT recommend drilling
- DO NOT recommend production
- DO NOT rank wells
- Use cautious language:
  - "interpreted as"
  - "suggests"
  - "may indicate"
- Keep response under 90 words
- Exposure means trajectory/reservoir exposure only, not hydrocarbon or fluid
- Preserve numbers, labels, and well names exactly
- Do not add wells, categories, or percentages
- DO NOT analyze row-by-row

Return ONLY this format, max one bullet per section:

Observed Trend:
- ...
Key Wells:
- ...
Governance Note:
- ...

Facts:
{context}

Question:
{query}
"""

    print("Sending summarized context to LLM...")

    try:
        response = ollama.chat(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            options={
                "temperature": 0,
                "num_predict": 70,
                "num_ctx": 1024,
                "num_thread": 8
            }
        )

    except Exception as error:

        fallback = deterministic_narration_fallback(summary)

        if fallback is not None:
            return fallback

        return (
            "LLM narration is unavailable in this environment. "
            f"Details: {error}"
        )

    print("LLM response received")

    content = response["message"]["content"]

    if not llm_response_is_safe(content, summary):

        fallback = deterministic_narration_fallback(summary)

        if fallback is not None:
            return fallback

    return content


# =========================================================
# MAIN ENTRYPOINT
# =========================================================

def ask_llm(query):

    response = orchestrate(
        query,
        final_df
    )

    # -------------------------
    # LLM ROUTE
    # -------------------------
    if response["response_type"] == "llm":

        return run_llm(
            query,
            response["data"]
        )

    # -------------------------
    # DETERMINISTIC ROUTE
    # -------------------------
    return format_response(response)


# =========================================================
# STREAMLIT UI
# =========================================================

def render_streamlit_app():

    import streamlit as st

    st.set_page_config(
        page_title="Governed Subsurface Interpretation Assistant",
        layout="wide"
    )

    st.title("Governed Subsurface Interpretation Assistant")
    st.caption(
        "Deterministic well-log analytics with controlled AI narration."
    )

    if final_df is None or len(final_df) == 0:
        st.error(
            "No processed well data is available. Provide LAS/deviation "
            "files through WELL_LOG_FOLDER or include a valid "
            "final_df_cache.pkl cache."
        )
        return

    with st.sidebar:
        st.header("Data")
        st.metric("Zones", len(final_df))
        st.metric("Wells", final_df["well_name"].nunique())

        if "well_type" in final_df.columns:
            st.write("Well Types")
            st.dataframe(
                final_df["well_type"]
                .value_counts()
                .rename_axis("well_type")
                .reset_index(name="zones"),
                use_container_width=True,
                hide_index=True
            )

        st.header("Governance")
        st.write(
            "Filtering, retrieval, comparison, and analytics are "
            "deterministic pandas operations."
        )
        st.write(
            "LLM narration is only used for governed interpretation "
            "summaries."
        )

    examples = [
        "Which wells are horizontal?",
        "trajectory of dev and hz wells",
        "porosity distribution in dev and vert wells",
        "trajectory distribution across A10, C2 and C3",
        "Compare A10 and C4",
        "Summarize reservoir exposure trends across wells",
        "Analyze well A10",
        "Should we drill A10?"
    ]

    if "query_text" not in st.session_state:
        st.session_state.query_text = examples[0]

    st.subheader("Query")

    cols = st.columns(4)

    for index, example in enumerate(examples):
        with cols[index % 4]:
            if st.button(
                example,
                key=f"example_{index}",
                use_container_width=True
            ):
                st.session_state.query_text = example

    query = st.text_area(
        "Ask a governed subsurface question",
        key="query_text",
        height=90
    )

    run_query = st.button(
        "Run Query",
        type="primary",
        use_container_width=True
    )

    if not run_query:
        return

    if query.strip() == "":
        st.warning("Enter a query first.")
        return

    response = orchestrate(
        query,
        final_df
    )

    st.subheader("Result")

    route_cols = st.columns(3)
    route_cols[0].metric("Capability", response["capability"])
    route_cols[1].metric("Response Type", response["response_type"])
    route_cols[2].metric("Status", response["status"])

    response_type = response["response_type"]

    if response_type == "error":
        st.warning(response["message"])
        return

    if response_type in ["table", "analytics_table"]:
        data = response["data"]

        if data is None or len(data) == 0:
            st.info("No matching records found.")
            return

        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Formatted text"):
            st.text(format_response(response))

        return

    if response_type == "well_comparison":
        st.text(format_response(response))
        return

    if response_type == "llm":
        with st.spinner("Generating governed narration..."):
            st.markdown(
                run_llm(
                    query,
                    response["data"]
                )
            )
        return

    st.text(format_response(response))


if __name__ == "__main__":

    try:
        render_streamlit_app()

    except ModuleNotFoundError as error:
        print(
            "Streamlit UI dependencies are not installed. "
            f"Missing package: {error.name}"
        )


