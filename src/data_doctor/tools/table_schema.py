"""Describe a queryable table: its columns, their kind and their allowed values."""

from dataclasses import dataclass
from typing import Literal

from data_doctor.data.schema import (
    ALT_TARGET,
    BINARY_COLUMNS,
    COPD_TARGET,
    FEATURES,
    INTEGER_COLUMNS,
    NOMINAL_CATEGORIES,
    ORDERED_CATEGORIES,
)

ColumnKind = Literal["numeric", "categorical"]
CategoryValue = str | int


@dataclass(frozen=True)
class Column:
    """One column of a table, as the query planner sees it."""

    name: str
    kind: ColumnKind
    description: str
    values: tuple[CategoryValue, ...] = ()
    whole_number: bool = False  # numeric columns that only hold integers (e.g. age)
    literal: bool = False  # categorical values users type as-is (codes like "D3" or class "C")


@dataclass(frozen=True)
class TableSchema:
    """A table the query tool can run on."""

    name: str
    description: str
    columns: tuple[Column, ...]

    def column(self, name: str) -> Column:
        """Look up a column by name.

        Raises:
            KeyError: If the table has no such column.
        """
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(f"No column {name!r} in the {self.name} table")


PATIENT_COLUMN_DESCRIPTIONS: dict[str, str] = {
    "age": "age in years",
    "sex": "sex",
    "bmi": "body mass index",
    "smoker": "whether the patient smokes",
    "diagnosis_code": "diagnosis code (codes only, no disease names)",
    "medication_count": "number of medications the patient takes",
    "days_hospitalized": "days in hospital",
    "readmitted": "1 if the patient was readmitted, 0 if not",
    "last_lab_glucose": "latest glucose lab result",
    "exercise_frequency": "how often the patient exercises",
    "diet_quality": "diet quality",
    "income_bracket": "income bracket",
    "education_level": "highest education level",
    "urban": "1 if the patient lives in a city, 0 if not",
    "albumin_globulin_ratio": "albumin/globulin ratio lab result",
    COPD_TARGET: "COPD class",
    ALT_TARGET: "ALT (alanine aminotransferase) liver enzyme lab result",
}


# Columns whose values are codes users write literally; a query may only use a code they wrote.
LITERAL_COLUMNS: frozenset[str] = frozenset({"diagnosis_code", COPD_TARGET})


def patient_table_schema() -> TableSchema:
    """The patient table: every feature and both targets, with their allowed values."""
    columns = []
    for name in (*FEATURES, COPD_TARGET, ALT_TARGET):
        description = PATIENT_COLUMN_DESCRIPTIONS[name]
        categories = ORDERED_CATEGORIES.get(name) or NOMINAL_CATEGORIES.get(name)
        if name in BINARY_COLUMNS:
            columns.append(Column(name, "categorical", description, (0, 1)))
        elif categories:
            literal = name in LITERAL_COLUMNS
            columns.append(Column(name, "categorical", description, categories, literal=literal))
        else:
            whole = name in INTEGER_COLUMNS
            columns.append(Column(name, "numeric", description, whole_number=whole))
    return TableSchema(
        name="patient",
        description="one row per patient (10,000 patients)",
        columns=tuple(columns),
    )
