# Dataset Description

EduPredict uses two public datasets from the UCI Machine Learning Repository. They are **not combined**: they
describe different students (higher education vs secondary school), have different columns and different targets.

---

## A. Predict Students' Dropout and Academic Success (UCI #697) – primary dataset

- **Citation:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and
  Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- **Licence:** CC BY 4.0 · **File:** `data.csv` (`;` separated) inside `predict_students_dropout_and_academic_success.zip`
- **Origin:** a Portuguese higher-education institution (polytechnic), students enrolled between 2008/09 and 2018/19
  in 17 undergraduate degrees (agronomy, design, education, nursing, journalism, management, social service, technologies…).
- **Size:** 4,424 students × 36 features + target. No missing values, no duplicate rows.
- **Target (`Target`):** Graduate 2,209 (49.9%) · Dropout 1,421 (32.1%) · Enrolled 794 (17.9%).
  "Enrolled" means still studying at the end of the normal course duration.

### Feature groups

| Group | Features (project names) | Type |
|---|---|---|
| Demographic | `marital_status`, `nationality`, `gender` (1 = male), `age_at_enrollment`, `international`, `displaced`, `educational_special_needs` | coded / binary / numeric |
| Application | `application_mode`, `application_order` (0 = first choice), `course`, `daytime_attendance` (1 = daytime) | coded / numeric |
| Prior education | `previous_qualification`, `previous_qualification_grade` (0–200), `admission_grade` (0–200) | coded / numeric |
| Family | `mother_qualification`, `father_qualification`, `mother_occupation`, `father_occupation` | coded |
| Financial | `debtor`, `tuition_fees_up_to_date`, `scholarship_holder` | binary |
| 1st-year results | `cu{1,2}_credited`, `_enrolled`, `_evaluations`, `_approved`, `_grade` (0–20, mean of approved units), `_without_evaluations` | numeric |
| Macro-economic | `unemployment_rate`, `inflation_rate`, `gdp` (national values for the enrolment year) | numeric |

Integer codes are translated in `src/codebook.py` (e.g. course 9500 = Nursing).

### Data-quality notes
- One header in the original file ends with a tab (`Daytime/evening attendance\t`); the loader strips it.
- `Nacionality` is misspelled in the source; it is renamed to `nationality`.
- 676 students approved no unit in year 1; their semester grade is 0 (no approved units), which is consistent with
  the dataset definition and is kept.
- In every row, approved ≤ enrolled and grade = 0 whenever approved = 0 – these rules are enforced for new records.
- IQR outliers exist (e.g. mature students, very high grades). They are real and kept.

### Engineered features
`cu1_approval_rate`, `cu2_approval_rate`, `total_enrolled`, `total_approved`, `overall_approval_rate`, `avg_grade`,
`grade_trend`, `age_group` (see `src/feature_engineering.py`).

---

## B. Student Performance (UCI #320) – secondary dataset

- **Citation:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5TG7T. Original study: Cortez, P. & Silva, A. (2008). *Using Data Mining to Predict
  Secondary School Student Performance.* Proc. FUBUTEC 2008, 5–12.
- **Licence:** CC BY 4.0 · **Files:** `student-mat.csv` (395 rows), `student-por.csv` (649 rows) inside `student.zip`
  inside `student_performance.zip`.
- **Origin:** two Portuguese secondary schools (Gabriel Pereira "GP", Mousinho da Silveira "MS"), 2005–06.
- **Columns:** 30 attributes + G1, G2, G3 (0–20). No missing values.
- **Overlap:** 382 students appear in both subjects (per the dataset notes); rows are therefore student–subject records.

| Group | Attributes |
|---|---|
| Demographic | `school`, `sex`, `age` (15–22), `address` (U/R), `famsize`, `Pstatus` |
| Family | `Medu`, `Fedu` (0–4), `Mjob`, `Fjob`, `guardian`, `famrel` (1–5), `famsup` |
| School | `reason`, `traveltime` (1–4), `studytime` (1–4), `failures`, `schoolsup`, `paid`, `activities`, `nursery`, `higher`, `absences` |
| Social / health | `internet`, `romantic`, `freetime`, `goout`, `Dalc`, `Walc` (1–5), `health` (1–5) |
| Grades | `G1` (1st period), `G2` (2nd period), `G3` (final – target) |

Notes: some records have G3 = 0 although G2 > 0 (students who did not sit the final exam). `absences` is the only
attendance-type variable available in either dataset.

Derived columns (analysis only): `pass_fail` (G3 ≥ 10), `grade_band`, `parent_edu`, `alcohol_index`.
