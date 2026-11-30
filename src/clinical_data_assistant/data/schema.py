"""Column definitions for the patient table: names, types and allowed values."""

ID_COLUMN: str = "patient_id"

COPD_TARGET: str = "chronic_obstructive_pulmonary_disease"
ALT_TARGET: str = "alanine_aminotransferase"
TARGETS: tuple[str, ...] = (COPD_TARGET, ALT_TARGET)

INTEGER_COLUMNS: tuple[str, ...] = ("age", "medication_count", "days_hospitalized")
FLOAT_COLUMNS: tuple[str, ...] = (
    "bmi",
    "last_lab_glucose",
    "albumin_globulin_ratio",
    ALT_TARGET,
)
BINARY_COLUMNS: tuple[str, ...] = ("readmitted", "urban")

# Ordered categories go from lowest to highest. "None" is a real value, not missing data.
ORDERED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "exercise_frequency": ("None", "Low", "Moderate", "High"),
    "diet_quality": ("Poor", "Average", "Good"),
    "income_bracket": ("Low", "Middle", "High"),
    "education_level": ("None", "Primary", "Secondary", "Tertiary"),
}
NOMINAL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "sex": ("Female", "Male"),
    "smoker": ("No", "Yes"),
    "diagnosis_code": ("D1", "D2", "D3", "D4", "D5"),
    COPD_TARGET: ("A", "B", "C", "D"),
}

COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    "age",
    "sex",
    "bmi",
    "smoker",
    "diagnosis_code",
    "medication_count",
    "days_hospitalized",
    "readmitted",
    "last_lab_glucose",
    "exercise_frequency",
    "diet_quality",
    "income_bracket",
    "education_level",
    "urban",
    "albumin_globulin_ratio",
    COPD_TARGET,
    ALT_TARGET,
)
FEATURES: tuple[str, ...] = tuple(c for c in COLUMNS if c != ID_COLUMN and c not in TARGETS)

# Columns whose values are codes users write literally ("D3", COPD class "C"). Anything that
# uses one of these values (a query filter, an extracted feature) must find it in the user's words.
LITERAL_COLUMNS: frozenset[str] = frozenset({"diagnosis_code", COPD_TARGET})
