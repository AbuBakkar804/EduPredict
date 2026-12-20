"""
codebook.py - human-readable meanings of the coded columns.

The UCI dropout dataset stores most categorical variables as integer codes
(for example Course = 9500 means "Nursing"). The labels below follow the
variable descriptions published with the dataset on the UCI repository.
Codes without a label here are shown as "Code <n>".
"""

# Original UCI column name -> short snake_case name used inside the project
DROPOUT_RENAME = {
    "Marital status": "marital_status",
    "Application mode": "application_mode",
    "Application order": "application_order",
    "Course": "course",
    "Daytime/evening attendance": "daytime_attendance",
    "Previous qualification": "previous_qualification",
    "Previous qualification (grade)": "previous_qualification_grade",
    "Nacionality": "nationality",
    "Mother's qualification": "mother_qualification",
    "Father's qualification": "father_qualification",
    "Mother's occupation": "mother_occupation",
    "Father's occupation": "father_occupation",
    "Admission grade": "admission_grade",
    "Displaced": "displaced",
    "Educational special needs": "educational_special_needs",
    "Debtor": "debtor",
    "Tuition fees up to date": "tuition_fees_up_to_date",
    "Gender": "gender",
    "Scholarship holder": "scholarship_holder",
    "Age at enrollment": "age_at_enrollment",
    "International": "international",
    "Curricular units 1st sem (credited)": "cu1_credited",
    "Curricular units 1st sem (enrolled)": "cu1_enrolled",
    "Curricular units 1st sem (evaluations)": "cu1_evaluations",
    "Curricular units 1st sem (approved)": "cu1_approved",
    "Curricular units 1st sem (grade)": "cu1_grade",
    "Curricular units 1st sem (without evaluations)": "cu1_without_evaluations",
    "Curricular units 2nd sem (credited)": "cu2_credited",
    "Curricular units 2nd sem (enrolled)": "cu2_enrolled",
    "Curricular units 2nd sem (evaluations)": "cu2_evaluations",
    "Curricular units 2nd sem (approved)": "cu2_approved",
    "Curricular units 2nd sem (grade)": "cu2_grade",
    "Curricular units 2nd sem (without evaluations)": "cu2_without_evaluations",
    "Unemployment rate": "unemployment_rate",
    "Inflation rate": "inflation_rate",
    "GDP": "gdp",
    "Target": "target",
}

# Short name -> readable label (used in charts, forms and reports)
FEATURE_LABELS = {v: k for k, v in DROPOUT_RENAME.items()}
FEATURE_LABELS.update({
    "nationality": "Nationality",
    "daytime_attendance": "Daytime/evening attendance (1 = daytime)",
    "gender": "Gender (1 = male)",
    "target": "Academic status",
    # shorter names for the curricular-unit columns
    **{f"cu{n}_{k}": f"{sem} sem: units {k.replace('_', ' ')}" for n, sem in ((1, "1st"), (2, "2nd"))
       for k in ("credited", "enrolled", "evaluations", "approved", "without_evaluations")},
    "cu1_grade": "1st sem: grade (0–20)",
    "cu2_grade": "2nd sem: grade (0–20)",
    "previous_qualification_grade": "Previous qualification grade",
    # engineered features
    "cu1_approval_rate": "1st sem approval rate",
    "cu2_approval_rate": "2nd sem approval rate",
    "total_approved": "Total units approved (year 1)",
    "total_enrolled": "Total units enrolled (year 1)",
    "overall_approval_rate": "Overall approval rate (year 1)",
    "avg_grade": "Average semester grade (0–20)",
    "grade_trend": "Grade change 1st → 2nd sem",
    "age_group": "Age group",
})

COURSES = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

MARITAL_STATUS = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced",
                  5: "Facto union", 6: "Legally separated"}

APPLICATION_MODES = {
    1: "1st phase - general contingent",
    2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores)",
    7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira)",
    17: "2nd phase - general contingent",
    18: "3rd phase - general contingent",
    26: "Ordinance No. 533-A/99, item b2 (different plan)",
    27: "Ordinance No. 533-A/99, item b3 (other institution)",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Technological specialization diploma holders",
    51: "Change of institution/course",
    53: "Short cycle diploma holders",
    57: "Change of institution/course (international)",
}

QUALIFICATIONS = {
    1: "Secondary education (12th year)",
    2: "Higher education - bachelor's",
    3: "Higher education - degree",
    4: "Higher education - master's",
    5: "Higher education - doctorate",
    6: "Frequency of higher education",
    9: "12th year - not completed",
    10: "11th year - not completed",
    11: "7th year (old)",
    12: "Other - 11th year",
    13: "2nd year complementary high school",
    14: "10th year",
    15: "10th year - not completed",
    18: "General commerce course",
    19: "Basic education 3rd cycle (9th-11th year)",
    20: "Complementary high school course",
    22: "Technical-professional course",
    25: "Complementary high school - not concluded",
    26: "7th year of schooling",
    27: "2nd cycle of general high school",
    29: "9th year - not completed",
    30: "8th year",
    31: "General course of administration and commerce",
    33: "Supplementary accounting and administration",
    34: "Unknown",
    35: "Can't read or write",
    36: "Can read without having a 4th year",
    37: "Basic education 1st cycle (4th/5th year)",
    38: "Basic education 2nd cycle (6th-8th year)",
    39: "Technological specialization course",
    40: "Higher education - degree (1st cycle)",
    41: "Specialized higher studies course",
    42: "Professional higher technical course",
    43: "Higher education - master's (2nd cycle)",
    44: "Higher education - doctorate (3rd cycle)",
}

OCCUPATIONS = {
    0: "Student",
    1: "Legislative/executive bodies, directors, managers",
    2: "Intellectual and scientific activities",
    3: "Intermediate-level technicians",
    4: "Administrative staff",
    5: "Personal services, security, sellers",
    6: "Farmers and skilled agriculture/fishery workers",
    7: "Skilled industry and construction workers",
    8: "Machine operators and assembly workers",
    9: "Unskilled workers",
    10: "Armed forces",
    90: "Other situation",
    99: "(blank)",
}

NATIONALITIES = {
    1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian", 13: "Dutch",
    14: "English", 17: "Lithuanian", 21: "Angolan", 22: "Cape Verdean",
    24: "Guinean", 25: "Mozambican", 26: "Santomean", 32: "Turkish",
    41: "Brazilian", 62: "Romanian", 100: "Moldovan", 101: "Mexican",
    103: "Ukrainian", 105: "Russian", 108: "Cuban", 109: "Colombian",
}

YES_NO = {0: "No", 1: "Yes"}
GENDER = {0: "Female", 1: "Male"}
ATTENDANCE = {0: "Evening", 1: "Daytime"}

# Which codebook applies to which column
CODE_MAPS = {
    "course": COURSES,
    "marital_status": MARITAL_STATUS,
    "application_mode": APPLICATION_MODES,
    "previous_qualification": QUALIFICATIONS,
    "mother_qualification": QUALIFICATIONS,
    "father_qualification": QUALIFICATIONS,
    "mother_occupation": OCCUPATIONS,
    "father_occupation": OCCUPATIONS,
    "nationality": NATIONALITIES,
    "gender": GENDER,
    "daytime_attendance": ATTENDANCE,
    "scholarship_holder": YES_NO,
    "debtor": YES_NO,
    "tuition_fees_up_to_date": YES_NO,
    "displaced": YES_NO,
    "educational_special_needs": YES_NO,
    "international": YES_NO,
}


def decode(column: str, code) -> str:
    """Return the readable label for one coded value."""
    mapping = CODE_MAPS.get(column)
    if mapping is None:
        return str(code)
    try:
        return mapping.get(int(code), f"Code {int(code)}")
    except (TypeError, ValueError):
        return str(code)


def fmt_value(column: str, value) -> str:
    """Readable value: decoded label for coded columns, rounded number otherwise."""
    if column in CODE_MAPS:
        return decode(column, value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if "rate" in column and 0 <= v <= 1 and column not in ("unemployment_rate", "inflation_rate"):
        return f"{v:.0%}"
    return f"{v:.0f}" if v.is_integer() else f"{v:.2f}"


def label(column: str) -> str:
    """Readable name of a column (falls back to the column name itself)."""
    return FEATURE_LABELS.get(column, PERFORMANCE_LABELS.get(column, column.replace("_", " ").capitalize()))


# ----------------------------------------------------------------------------
# Secondary dataset: UCI Student Performance (Portuguese secondary schools)
# ----------------------------------------------------------------------------
PERFORMANCE_LABELS = {
    "school": "School (GP / MS)",
    "sex": "Sex",
    "age": "Age",
    "address": "Address (U urban / R rural)",
    "famsize": "Family size (LE3 / GT3)",
    "Pstatus": "Parents' cohabitation (T together / A apart)",
    "Medu": "Mother's education (0-4)",
    "Fedu": "Father's education (0-4)",
    "Mjob": "Mother's job",
    "Fjob": "Father's job",
    "reason": "Reason for choosing school",
    "guardian": "Guardian",
    "traveltime": "Home-to-school travel time (1-4)",
    "studytime": "Weekly study time (1-4)",
    "failures": "Past class failures",
    "schoolsup": "Extra educational support",
    "famsup": "Family educational support",
    "paid": "Extra paid classes",
    "activities": "Extra-curricular activities",
    "nursery": "Attended nursery school",
    "higher": "Wants higher education",
    "internet": "Internet access at home",
    "romantic": "In a romantic relationship",
    "famrel": "Family relationship quality (1-5)",
    "freetime": "Free time after school (1-5)",
    "goout": "Going out with friends (1-5)",
    "Dalc": "Workday alcohol use (1-5)",
    "Walc": "Weekend alcohol use (1-5)",
    "health": "Current health status (1-5)",
    "absences": "School absences",
    "G1": "1st period grade (0-20)",
    "G2": "2nd period grade (0-20)",
    "G3": "Final grade (0-20)",
    "subject": "Subject",
    "pass_fail": "Pass (G3 ≥ 10)",
    "grade_band": "Final grade band",
    "parent_edu": "Parents' education (sum)",
    "alcohol_index": "Alcohol use index (avg)",
}

STUDYTIME = {1: "< 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "> 10 hours"}
TRAVELTIME = {1: "< 15 min", 2: "15-30 min", 3: "30-60 min", 4: "> 1 hour"}
PARENT_EDU = {0: "None", 1: "Primary (4th grade)", 2: "5th-9th grade", 3: "Secondary", 4: "Higher"}
