# Complete Beginner-to-Expert Guide: Smart Expense Tracker & ML Classification Assistant

This guide walks through every part of `Copy_of_expense_tracker.ipynb` from scratch. It explains the big picture and architecture, walks module by module through the code, traces end-to-end execution flows, and covers machine learning concepts, libraries, a glossary, viva Q&A, and current limitations.

---

## 1. Project Overview & Overall Architecture

### What Problem Does This Project Solve?
Imagine keeping track of personal expenses (like `"Uber ride to office, ₹250"` or `"Zomato order for pasta, ₹847.39"`) in a spreadsheet (`expenses.csv`). Over time, two things get tedious:
1. **Manual categorization:** Labeling every transaction as `Food`, `Travel`, `Shopping`, or `Utilities`.
2. **Answering questions quickly:** Finding out *"How much did I spend on food in November?"*, *"Compare October and November"*, or *"Which category was highest in January 2026?"* without writing spreadsheet formulas.

Originally, this notebook tried to solve that using a heavy 4-billion-parameter Large Language Model (`Qwen/Qwen3.5-4B`) requiring a GPU. As documented in **Cell 0**, that caused installation conflicts, slow execution, and unsafe behavior (for example, saving an unknown expense like `"gym membership"` even when the classifier warned `low_confidence=True`).

This refactored notebook solves the same problem **100% locally on a regular CPU** using:
- **Pandas + Python tools** for exact math, filtering, validation, and CSV storage.
- **Traditional Machine Learning (`scikit-learn`)** for expense text classification and user intent detection.
- **Regular expressions (regex) + deterministic rules** for extracting dates, amounts, months, and enforcing safety checks.
- **Jupyter/Colab widgets (`ipywidgets`)** for a chat interface.

### Complete High-Level Workflow & Architecture

Think of the system like a **restaurant**:
- **UI (Cells 16–17)** is the **waiter**: takes your order in plain English and brings back a formatted reply/table.
- **Assistant `agent()` (Cell 12)** is the **floor manager**: figures out *what* you want (intent), extracts key details like month/year/amount (slots), enforces safety rules, and calls the right specialist.
- **Expense Classifier `CLASSIFIER_MODEL` (Cells 8–10)** is the **categorization specialist**: reads an expense description and predicts `Food`, `Travel`, `Shopping`, or `Utilities` along with a confidence score.
- **Expense Tools & Storage (Cells 2, 6)** are the **kitchen & ledger**: validate inputs, read/cache `expenses.csv`, compute totals, and safely write new rows back to disk.

```text
+-------------------------------------------------------------------------+
| 1. PRESENTATION LAYER (Cells 16-17: ipywidgets Chat UI)                 |
|    User types query -> build_chatbot_ui() -> calls agent()              |
|    Receives text/Markdown table -> _format_bot_html() escapes & renders |
+-----------------------------------+-------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 2. ORCHESTRATION / NLP LAYER (Cell 12: agent())                         |
|    a) Check pending_add confirmation state                              |
|    b) _predict_intent() -> Regex guards + INTENT_CLASSIFIER (TF-IDF+LR) |
|    c) Slot extractors -> _extract_months_and_years(), _parse_add_slots()|
|    d) Out-of-scope guard -> blocks non-expense questions                |
+-----------+---------------------------------------+---------------------+
            |                                       |
            v                                       v
+-------------------------------+     +-----------------------------------+
| 3. ML CLASSIFIER (Cells 8-10) |     | 4. DATA & TOOL LAYER (Cells 2, 6) |
| classify_expense(desc)        |     | get_expenses, calculate_spending, |
| -> clean_expense_text()       |     | compare_months,                   |
| -> FeatureUnion (word + char  |     | get_category_breakdown,           |
|    + DomainLexicalTransformer)|     | get_highest_category, add_expense |
| -> Soft-Voting Ensemble       |     | -> validate_*() -> load/save CSV  |
|    (LogReg + MultinomialNB)   |     | -> _DF_CACHE (mtime_ns cache)     |
+-------------------------------+     +-----------------+-----------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      | 5. STORAGE (expenses.csv &        |
                                      |    expense_classifier.joblib)     |
                                      +-----------------------------------+
```

### Data Flow at a Glance
1. **Startup (Cells 1–2):** Libraries load; if `expenses.csv` does not exist yet, 1,200 built-in transactions are written to disk.
2. **Audit & Training (Cells 4, 8, 10):** The notebook inspects the 1,200 rows, removes payment/time boilerplate to prevent **data leakage**, benchmarks 7+1 ML pipelines, tunes `LogisticRegression` and `MultinomialNB`, builds a soft-voting ensemble (`CLASSIFIER_MODEL`), tests it on unseen stems and imbalanced data, and saves it to `expense_classifier.joblib`.
3. **Runtime Query (Cells 12, 16–17):** User sends a message -> `agent()` classifies intent and extracts slots -> calls `classify_expense()` and/or one of the 6 tool functions -> reads from `_DF_CACHE` (or writes atomically to `expenses.csv`) -> returns plain text or a Markdown table -> UI converts it to safe HTML.

---

## 2. Module-by-Module Code Walkthrough

### Module 1: Environment Setup & Dataset Initialization (Cells 1 & 2)

#### Cell 1 — Imports & Global Configuration
- **Standard Library Imports:**
  - `re`: Regular expressions for pattern matching and cleaning text (dates, amounts, boilerplate words).
  - `time`: `time.perf_counter()` measures how many seconds each ML model takes during benchmarking.
  - `copy`: `copy.deepcopy()` creates an independent clone of conversation history so `agent()` never mutates the caller's dictionary.
  - `shutil`: `shutil.copy()` backs up and restores `expenses.csv` during tests in Cell 14.
  - `joblib`: Saves (`joblib.dump`) and loads trained scikit-learn models efficiently.
  - `warnings`: Silences noisy `FutureWarning` messages (`warnings.filterwarnings("ignore", category=FutureWarning)`).
  - `from pathlib import Path`: Modern object-oriented file paths that work identically on Windows (`\`) and Linux/Colab (`/`).
  - `from datetime import datetime, date, timedelta`: Parses/validates `YYYY-MM-DD` strings and computes `"today"`/`"yesterday"`.
  - `from math import isfinite`: Rejects `NaN` (Not a Number) or `inf` (infinity) in expense amounts.

- **Data Science & Plotting Imports:**
  - `numpy as np`: Fast numerical arrays (`np.log1p`, `np.sin`, `np.cos`, `np.argmax`, `np.random.seed`).
  - `pandas as pd`: Tabular DataFrames (`read_csv`, `groupby`, filtering, `to_datetime`).
  - `matplotlib.pyplot as plt` & `seaborn as sns`: Charts in EDA (Cell 4), model benchmark bar plot (Cell 8), confusion matrix & learning curve (Cell 10).

- **Scikit-learn & Imbalanced-learn Imports:**
  - `BaseEstimator, TransformerMixin`: Base classes used to build our custom `DomainLexicalTransformer` so it plugs into `scikit-learn` pipelines cleanly.
  - `CalibratedClassifierCV`, `ColumnTransformer`, `TruncatedSVD`, `HistGradientBoostingClassifier`, `VotingClassifier`, `TfidfVectorizer`, `LogisticRegression`, `SGDClassifier`, `ComplementNB`, `MultinomialNB`, `FeatureUnion`, `Pipeline`, `Normalizer`, `StandardScaler`, `label_binarize`, `LinearSVC`: Building blocks for text feature extraction, model benchmarking, dimensionality reduction, and ensembling.
  - `GridSearchCV`, `StratifiedGroupKFold`, `cross_validate`, `learning_curve`: Model tuning and leakage-free cross-validation.
  - `accuracy_score`, `brier_score_loss`, `classification_report`, `confusion_matrix`, `f1_score`, `log_loss`, `precision_score`, `recall_score`, `roc_auc_score`: Classification evaluation metrics.
  - `try ... except ImportError` around `imblearn` (`SMOTE`, `ImbPipeline`): Sets `HAS_IMBLEARN = True/False` so the notebook still runs even if `imbalanced-learn` isn't installed.

- **Configuration Constants:**
  - `RANDOM_STATE = 42` and `np.random.seed(RANDOM_STATE)`: Fixes randomness so splits, shuffling, and models produce identical results every run.
  - `DATA_DIR = Path("/content") if Path("/content").exists() else Path.cwd()`: Portable folder detection — uses `/content` on Google Colab, or current working directory locally.
  - `DATA_FILE = DATA_DIR / "expenses.csv"` and `MODEL_ARTIFACT_PATH = DATA_DIR / "expense_classifier.joblib"`.
  - `CATEGORIES = ["Food", "Travel", "Shopping", "Utilities"]`: The 4 allowed expense categories (single source of truth).
  - `REQUIRED_COLUMNS = ["expense_id", "description", "amount", "date", "category"]`: Expected CSV schema.

#### Cell 2 — Self-Contained Dataset Initialization
- `RAW_EXPENSES_CSV`: A multi-line string containing 1,200 synthetic Indian personal expense transactions (`EXP-0001` to `EXP-1200`) spanning `2025-01-01` to `2026-03-27`, balanced evenly at **300 rows per category**.
- **Non-destructive write:**
  ```python
  DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
  if not DATA_FILE.exists() or DATA_FILE.stat().st_size == 0:
      DATA_FILE.write_text(RAW_EXPENSES_CSV.strip() + "\n", encoding="utf-8")
  ```
  It only writes the starter CSV if `expenses.csv` is missing or empty, so any new expenses added by a user survive notebook restarts.

#### Module 1 Summary
- **What you learned:** How the project sets up reproducible randomness, portable Colab/local paths, global schema constants (`CATEGORIES`, `REQUIRED_COLUMNS`), and non-destructive starter dataset creation.
- **Remember:** `CATEGORIES` is the single source of truth for validation and UI; `DATA_FILE` is initialized only when absent/empty so user additions survive restarts.
- **Test your understanding:**
  1. Why does the code use `Path("/content") if Path("/content").exists() else Path.cwd()` instead of a hardcoded path?
  2. What would happen if `DATA_FILE.write_text(...)` ran unconditionally without checking `DATA_FILE.exists()`?
  3. Why do we set `RANDOM_STATE = 42`?

---

### Module 2: Exploratory Data Analysis (EDA) & Data Leakage Audit (Cell 4)

#### Why This Module Exists
Before training an ML model, you must inspect the raw data for traps. Here, the dataset has **1,200 unique description strings**, which looks at first glance like 1,200 completely different sentences. **In reality, many rows are templates with trailing payment or time tags**, such as:
- `"TANGEDCO electricity bill for March"`
- `"TANGEDCO electricity bill for March using credit card"`
- `"TANGEDCO electricity bill for August today"`

If you put one copy in the training set and another copy in the test set, the model simply memorizes the core phrase and gets an **illusory 100% score** without proving it can generalize to genuinely new descriptions. That mistake is called **data leakage**.

#### Code Walkthrough (Cell 4)
- **`_STEM_SUFFIX_RE` and `extract_description_stem`:**
  ```python
  _STEM_SUFFIX_RE = re.compile(
      r"\s+(?:today|yesterday|this morning|via UPI|via GPay|via CRED|via PhonePe|via Paytm|via BHIM UPI|via Amazon Pay|using credit card|via debit card|for personal expense|online)$",
      flags=re.IGNORECASE,
  )
  ```
  - Compiled once (`re.compile`) for speed instead of recompiling inside a loop.
  - `extract_description_stem(text)` runs a `while True` loop repeatedly stripping trailing modifiers from the end (`$`) until no more match (`nxt == s`). Why a loop? Because some descriptions stack *two* suffixes, like `"Late night margherita pizza delivery via EatSure via UPI"` or `"Monthly electricity bill payment via GPay this morning"`. Removing `"this morning"` first exposes `"via GPay"`, which gets stripped on the next iteration.
  - Returns `.strip().lower()` so casing differences normalize into the same stem.

- **Data Health & Leakage Metrics:**
  - `raw_df = pd.read_csv(DATA_FILE)` loads the CSV.
  - `pd.to_datetime(..., errors="coerce")`: Any invalid date becomes `NaT` (Not a Time) instead of crashing, letting the script count `Invalid dates: 0`.
  - `raw_df["stem"] = raw_df["description"].apply(extract_description_stem)` computes the base stem for every row.
  - **Observed result:** `Unique descriptions: 1200 / 1200`, `Unique stripped stems: 714 / 1200 (template repetition ratio: 40.5%)`. Nearly 40.5% of rows share a core stem with another row.
  - `raw_df.groupby("category")["amount"].agg(...)` prints per-category statistics (`Food` mean ₹554.92, `Shopping` mean ₹2,526.40, `Travel` mean ₹1,126.19, `Utilities` mean ₹1,474.22).

- **3-Panel EDA Visualization:**
  1. `axes[0]`: Bar plot confirming balanced classes (300 per category).
  2. `axes[1]`: Boxplot of `np.log1p(raw_df["amount"])` (`log(1 + amount)`). Expense amounts are right-skewed (₹25 metro tickets vs ₹11,985 shopping); log scale compresses large outliers so boxplots are readable.
  3. `axes[2]`: Line chart of monthly spend per category (`raw_df["date"].str[:7]` extracts `"YYYY-MM"`, `.unstack(fill_value=0)` pivots categories into columns).

#### Module 2 Summary
- **What you learned:** How template/boilerplate modifiers create hidden near-duplicates (1,200 rows -> 714 stems) and why `extract_description_stem` loops until all stacked trailing modifiers are removed.
- **Remember:** Never evaluate a text classifier with a random split when rows share stems or templates; group by stem first.
- **Test your understanding:**
  1. Why does `extract_description_stem` use a `while True` loop instead of calling `re.sub` just once?
  2. What does `errors="coerce"` do in `pd.to_datetime`?
  3. Why did the boxplot plot `np.log1p(amount)` instead of raw `amount`?

---

### Module 3: Data Handling, Caching, Validation & Expense Tools (Cell 6)

#### 1. Caching & Safe Disk Persistence
- **`_DF_CACHE = {"path": None, "mtime_ns": None, "df": None}`:** Stores the loaded DataFrame along with the file path and `st_mtime_ns` (the file's last-modified timestamp in nanoseconds).
- **`load_expenses(force_reload=False)`:**
  - Checks `DATA_FILE.exists()` and reads `stat = DATA_FILE.stat()`.
  - If `not force_reload`, cache is populated, path matches, and `mtime_ns` matches the file on disk -> returns `_DF_CACHE["df"].copy()` immediately without re-reading the CSV or re-parsing dates. Returning `.copy()` prevents callers from accidentally mutating the cached DataFrame.
  - Otherwise, reads CSV, verifies `REQUIRED_COLUMNS`, strips whitespace on `description`/`category`, parses numeric `amount` (`pd.to_numeric`), pre-computes helper columns `_date_dt` (datetime) and `_cat_lower` (lowercase category for fast matching), updates `_DF_CACHE`, and returns `df`.
- **`save_expenses(df)`:**
  - Selects only `REQUIRED_COLUMNS` (dropping temporary helper columns `_date_dt`, `_cat_lower`).
  - **Atomic write:** Writes to `expenses.csv.tmp` first, then calls `tmp.replace(DATA_FILE)`. If the program crashes mid-write, `expenses.csv` isn't left half-written/corrupted.
  - Calls `invalidate_expense_cache()` so the next `load_expenses()` sees the new data.

#### 2. Input Validation Helpers
Every user or agent input passes through strict validators before touching data:
- `validate_month(month)`: Allows `None`, or `int` in `1..12`. Explicitly rejects `bool` (`isinstance(month, bool)`) because in Python `isinstance(True, int)` is `True`.
- `validate_year(year)`: Allows `None`, or `int` in `1900..2100` (also rejects `bool`).
- `validate_category(category)`: Allows `None` (for optional query filters), otherwise requires `str`, compares case-insensitively against `CATEGORIES`, and returns the canonical capitalized name (e.g. `"food"` -> `"Food"`).
- `validate_filters(month, year, category)`: Validates all three and enforces `if month is not None and year is None: raise ValueError(...)` so month queries are never ambiguous across years.
- `validate_amount(amount)`: Rejects `bool`, converts to `float`, checks `isfinite(amount) and amount > 0`, and rounds to 2 decimal places (`round(amount, 2)`).
- `validate_description(description)`: Requires non-empty string after `.strip()`.
- `validate_date(date_str)`: Requires string matching `datetime.strptime(..., "%Y-%m-%d")`, rejecting impossible dates like `"2025-13-45"`.

#### 3. Filtering & The 6 Expense Tools
- **`filter_expenses(df, month=None, year=None, category=None)`:**
  - Builds a boolean mask starting as `True` for all rows (`pd.Series(True, index=df.index)`), then narrows with `&=` for each non-`None` filter using pre-parsed `_date_dt` and `_cat_lower`. Returns only `REQUIRED_COLUMNS`.
- **`get_expenses(month, year, category)`:** Returns `{"transaction_count": int(...), "expenses": filtered.to_dict(orient="records")}` (a list of row dicts).
- **`calculate_spending(month, year, category)`:** Sums `filtered["amount"]` (returns `0.0` if empty), casting to native Python `float` and `int` (avoiding `np.float64` / `np.int64` in JSON/prints).
- **`compare_months(month1, month2, year, year2=None)`:**
  - Supports comparing months in the same year (`year2=None` defaults to `year`) or across years (e.g., Dec 2025 vs Jan 2026).
  - Computes `difference = total2 - total1`, `percentage_change = round((difference / total1) * 100, 2)` (or `None` if `total1 == 0` to avoid division by zero), and `trend` (`"increased"`, `"decreased"`, or `"unchanged"`).
- **`get_category_breakdown(month, year)`:** Uses vectorized `filtered.groupby("category")["amount"].sum().to_dict()`, fills missing categories with `0.0` so all 4 keys in `CATEGORIES` always appear, and computes `total_spending`.
- **`get_highest_category(month, year)`:** Calls `get_category_breakdown`; if total is `0`, returns `{"highest_category": None, "amount": 0.0}`, else `max(breakdown, key=breakdown.get)`.
- **`generate_expense_id(df)`:** Extracts digits from `"EXP-0001"` via regex `r"^EXP-(\d+)$"`, takes `max + 1` (or `1` if empty), formats as `f"EXP-{next_id:04d}"`.
- **`add_expense(description, amount, date_str=None, category=None, *, date=None)`:**
  - Accepts either positional/keyword `date_str` or keyword-only `date` for API compatibility.
  - Validates all 4 fields **and** checks `if category is None: raise ValueError(...)` (because `validate_category` permits `None` for read filters, whereas adding an expense requires a real category).
  - Appends via `pd.concat`, saves atomically via `save_expenses`, and returns the confirmation dict.
- **`TOOL_REGISTRY`:** Dictionary mapping tool names to functions (later augmented with `"classify_expense"` in Cell 10).

#### Module 3 Summary
- **What you learned:** How `mtime_ns` caching avoids repeated CSV parsing, how atomic file replacement protects against corruption, why `bool` must be rejected in `int` checks, and how 6 clean tool functions handle all ledger reads/writes.
- **Remember:** `validate_category(None)` returns `None` intentionally for filters, so `add_expense` must explicitly forbid `None`.
- **Test your understanding:**
  1. Why do `validate_month` and `validate_year` check `isinstance(month, bool)`?
  2. How does `save_expenses` prevent `expenses.csv` from getting corrupted if a write crashes halfway?
  3. What happens in `compare_months` if `month1` has ₹0 spending?

---

### Module 4: Preprocessing, Feature Engineering & Model Benchmarking (Cell 8)

#### 1. Text Normalization (`clean_expense_text`)
- Removes currency symbols (`₹$€£`), currency words (`rs`, `inr`, `rupees`), time boilerplate (`today`, `yesterday`, `this morning`), generic suffixes (`for personal expense`, `online`), and payment method phrases (`via upi`, `via gpay`, `via cred`, `via phonepe`, `via paytm`, `via bhim upi`, `via amazon pay`, `via debit card`, `using credit card`), then collapses extra spaces.
- **Why?** Without this, TF-IDF would assign weight to `"via upi"` or `"today"`, which carry zero meaning about whether you bought food or paid an electricity bill.

#### 2. Custom Feature Extractor (`DomainLexicalTransformer`)
- Inherits `(BaseEstimator, TransformerMixin)` so scikit-learn's `Pipeline`, `GridSearchCV`, and `joblib` recognize `.fit()` and `.transform()`.
- Holds 4 pre-compiled regexes (`_COMPILED_PATTERNS`), one per category (`food`, `travel`, `shopping`, `utilities`), containing domain keywords (e.g., `grocer|groceries`, `fastag`, `charger`, `electricity`).
- `transform(X)` returns an `(n_samples, 4)` matrix counting how many domain keywords match each description.
- **Why this matters for Out-of-Distribution (OOD) safety:** If a user types `"gym membership"` or `"Netflix subscription"`, none of the 4 regexes match, so `DomainLexicalTransformer` outputs `[0, 0, 0, 0]`. Combined with `Normalizer(norm="l2")` (which leaves `[0, 0, 0, 0]` as all zeros) and `LogisticRegression(fit_intercept=False)` (no bias term), unknown inputs stay near uniform probability (`~25%` per class) instead of being pushed with fake high confidence into an arbitrary category.

#### 3. Multi-View Feature Pipeline (`build_text_feature_union`)
`FeatureUnion` runs three feature extractors in parallel and horizontally concatenates their feature vectors:
1. **`"word"` (`TfidfVectorizer`, weight `1.0`):** Word 1-to-3-grams (`ngram_range=(1, 3)`), `sublinear_tf=True` (uses `1 + log(tf)` so repeated words don't dominate), `min_df=1`, `max_df=0.95`, `strip_accents="unicode"`.
2. **`"char"` (`TfidfVectorizer`, weight `0.7`):** Character n-grams within word boundaries (`analyzer="char_wb"`, `ngram_range=(3, 5)`, `min_df=2`). Captures subwords/prefixes/suffixes so unseen variations like `"groceries"` / `"grocery"` or `"charger"` / `"charging"` share character chunks like `"groce"`, `"charg"`.
3. **`"domain"` (`Pipeline([DomainLexicalTransformer, Normalizer("l2")])`, weight `0.6`):** L2-normalized domain keyword counts.

#### 4. Leakage-Free Grouped Split & 8-Model Benchmark
- Loads valid rows, validates category, builds `stem` using `extract_description_stem`, and computes numeric/cyclical metadata features (`log_amount`, `is_weekend`, `month_sin`, `month_cos`) for an ablation test.
  - Why `sin` and `cos` of month? Because December (12) and January (1) are 1 month apart, not 11 months apart; encoding month on a circle preserves that continuity.
- **Grouped Split (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`):**
  - Splits into **960 train** and **240 held-out test** rows while guaranteeing two constraints simultaneously:
    1. **Stratified:** Every fold keeps balanced proportions of all 4 categories (60 per class in test).
    2. **Grouped by `stem`:** All rows sharing the same `stem` stay together in either train or test. `assert stem_overlap == 0` verifies zero leakage.
- **Benchmarking 7 text pipelines + 1 metadata-augmented pipeline** using 5-fold `StratifiedGroupKFold` across 5 metrics (`Accuracy`, `Precision Macro`, `Recall Macro`, `Macro-F1`, `LogLoss`).
  - Observed benchmark results:
    - `MultiView + SGD (LogLoss)`: CV Acc `1.0000`, CV Macro-F1 `1.0000`, CV LogLoss `0.0242` (`0.91s`)
    - `MultiView + LogReg (NoInt, Bal)`: CV Acc `1.0000`, CV Macro-F1 `1.0000`, CV LogLoss `0.0312` (`1.01s`)
    - `MultiView + CalibratedLinearSVC`: CV Acc `0.9979`, CV LogLoss `0.0356`
    - `Metadata-Augmented (Text+Amt+Date)`: CV Acc `0.9969`, CV LogLoss `0.0304` (proving adding amount/date does *not* beat pure text, and `classify_expense(description)` only receives text anyway)
    - `MultiView + ComplementNB` & `MultinomialNB`: CV Acc `0.9885`, CV LogLoss `0.0249` / `0.0287`
    - `Baseline (Orig Cell 5)`: CV Acc `0.9698`, CV LogLoss `0.2321` (much worse probability calibration)
    - `MultiView + SVD + HistGB`: CV Acc `0.9490`, CV LogLoss `0.1154` (slowest and weakest on sparse high-dimensional text)

#### Module 4 Summary
- **What you learned:** How `clean_expense_text` removes spurious clues, how `FeatureUnion` combines word, character-subword, and lexical-domain views, why `StratifiedGroupKFold` prevents stem leakage, and why linear/probabilistic models outperform tree boosting (`HistGB`) on short text.
- **Remember:** `FeatureUnion` runs inside the `Pipeline` during CV so TF-IDF vocabularies and IDF weights are computed *only* on each training fold, never leaking test statistics.
- **Test your understanding:**
  1. Why does `char_wb` help on unseen words like `"groceries"`?
  2. Why did the author test `Metadata-Augmented (Text+Amt+Date)` and then choose a text-only model for production?
  3. What does `assert stem_overlap == 0` guarantee?

---

### Module 5: Hyperparameter Tuning, Ensemble, Validation & Classifier Registration (Cell 10)

#### 1. Tuning with `GridSearchCV`
- `LOW_CONFIDENCE_THRESHOLD = 0.55`: Predictions below 55% top probability are flagged as uncertain.
- Tunes `LogisticRegression(fit_intercept=False, class_weight="balanced")` over `clf__C` in `[1.0, 2.0, 4.0, 8.0]` -> selects **`best_C = 8.0`** (CV LogLoss `0.0216`).
- Tunes `MultinomialNB` over `clf__alpha` in `[0.1, 0.25, 0.5, 1.0]` -> selects **`best_alpha = 0.5`** (CV LogLoss `0.0241`).
- **Why optimize `scoring="neg_log_loss"` instead of `"accuracy"`?** Accuracy only checks whether the top label is right; `log_loss` rewards **calibrated probabilities** (high probability when right, cautious probability when unsure).

#### 2. Soft-Voting Ensemble (`build_tuned_ensemble`)
```python
VotingClassifier(
    estimators=[("lr", LogisticRegression(...)), ("mnb", MultinomialNB(...))],
    voting="soft",
    weights=[2, 1],
)
```
- **Soft voting** averages predicted probability vectors rather than hard majority votes:
  $$P_{\text{ensemble}}(c \mid x) = \frac{2 \cdot P_{\text{LR}}(c \mid x) + 1 \cdot P_{\text{MNB}}(c \mid x)}{3}$$
- **Why combine LR and MNB?** Logistic Regression is discriminative (learns sharp boundaries between classes) with zero intercept for OOD safety, while Multinomial Naive Bayes is generative (estimates word likelihoods per class) and smooths rare/short phrases. Weight `2:1` lets LR lead while MNB stabilizes probability estimates.

#### 3. Four Validation Diagnostics
1. **Held-Out Grouped Test Set (240 unseen stems):**
   - `Accuracy=1.0000 | Macro Precision=1.0000 | Macro Recall=1.0000 | Macro F1=1.0000 | OvR ROC-AUC=1.0000 | LogLoss=0.0286 | Mean Brier=0.0019`
   - Confusion matrix heatmap shows 60/60 diagonal perfection across all 4 classes.
2. **Learning Curve (`learning_curve`):**
   - Evaluates training vs. grouped CV Macro-F1 across 5 training sizes (`25%` to `100%` of the 960 training rows) to verify there is no severe overfitting gap as data grows.
3. **Class-Imbalance Stress Test:**
   - Artificially drops `Utilities` in training to ~15% (36 rows vs 240 each for the other three) and tests `Unweighted LogReg`, `Balanced Ensemble`, and (if available) `SVD + SMOTE + LogReg` on the balanced test set -> all achieved `1.0000` Macro-F1 and `1.0000` Utilities Recall.
4. **Production Refit, Persistence & OOD Check:**
   - Refits `CLASSIFIER_MODEL` on all 1,200 rows and saves to `expense_classifier.joblib`.
   - Registers `classify_expense(description)` into `TOOL_REGISTRY`.
   - **OOD Generalization Check:**
     - Real unseen expenses get >98% (`'groceries'` -> `Food` at `98.74%`, `'phone charger'` -> `Shopping` at `98.61%`, `'FASTag toll recharge'` -> `Travel` at `99.14%`).
     - Out-of-taxonomy items trigger `low_confidence=True`: `'gym membership'` -> `Utilities` (`37.83%`), `'Netflix subscription'` -> `Utilities` (`45.13%`).

#### Module 5 Summary
- **What you learned:** Why `neg_log_loss` produces better probability calibration than accuracy, how `weights=[2, 1]` soft voting works, and how the 4 diagnostics prove generalization, non-overfitting, imbalance resilience, and OOD caution.
- **Remember:** `LOW_CONFIDENCE_THRESHOLD = 0.55` is the safety gate that prevents automatic saving of unfamiliar expenses.
- **Test your understanding:**
  1. What is the difference between `voting="hard"` and `voting="soft"` in `VotingClassifier`?
  2. Why does `LogisticRegression` set `fit_intercept=False` here?
  3. How does `Brier Score` relate to probability calibration?

---

### Module 6: Non-LLM Smart Expense Assistant (Cell 12)

This is the "brain" of the chatbot (`agent()`). Instead of sending prompts to an external LLM, it uses a **hybrid ML + Deterministic Guardrails** architecture.

#### 1. ML Intent Classifier (`INTENT_CLASSIFIER`)
- Trained on **46 labeled example queries** (`_INTENT_TRAINING_DATA`) spanning **9 intents**:
  1. `calculate_spending`
  2. `get_expenses`
  3. `compare_months`
  4. `get_category_breakdown`
  5. `get_highest_category`
  6. `classify_expense`
  7. `add_expense`
  8. `compare_previous`
  9. `out_of_scope`
- Uses word `(1, 2)` TF-IDF + character `char_wb (3, 5)` TF-IDF + `LogisticRegression(C=3.0, class_weight="balanced")`.

#### 2. Slot Extractors & Table Formatter
- `_extract_months_and_years(text)`: Uses `_MONTH_MAP` (full names + abbreviations like `jan`, `sept`) and year regex `\b(19\d{2}|20\d{2}|2100)\b`.
- `_extract_explicit_category(text)`: Whole-word case-insensitive match against `CATEGORIES`.
- `_infer_category_term(text)`: If the user didn't name one of the 4 exact categories (e.g., *"How much did I spend on **groceries** in January 2026?"*), regex grabs the phrase after `on`/`for` (`"groceries"`), ignores month/generic words, and calls `classify_expense("groceries")`. Because `low_confidence` is `False` (98.74% `Food`), it maps `"groceries"` -> `"Food"`.
- `_parse_add_slots(text)`: Extracts slots in strict priority order, removing each matched piece from `working` so it doesn't pollute the remaining `description`:
  1. **Date:** Explicit `YYYY-MM-DD` (including invalid dates like `2025-13-45` so `validate_date` catches them), else `"today"`/`"yesterday"` relative to `date.today()`, else defaults to today.
  2. **Explicit category suffix:** e.g. `"under Travel"` or `"category Food"`.
  3. **Amount:** Currency-aware regex (`₹250`, `300 rupees`, `450 rs`, `800 INR`) first, else fallback standalone number (including negative numbers like `-50` so `validate_amount` catches them).
  4. **Description:** Strips leading command verbs (`add`, `record`, `log`, `save`, `of`, `for`) and trims punctuation.
- `expenses_to_table(rows)`: Sorts rows by `date`, sanitizes `|` -> `/` and newlines in `description` so Markdown columns can't break, and formats a Markdown pipe table.

#### 3. Hybrid Intent Router (`_predict_intent`)
Checks **domain-gated deterministic rules** first (returning confidence `0.99`), and falls back to `INTENT_CLASSIFIER.predict_proba` for natural phrasings like `"How much did I spend..."` or `"What about shopping?"`.
- Domain guards matter: `"Compare Python and Java"`, `"Show me a joke"`, and `"Add 2 and 2"` start with `compare`/`show`/`add`, **but** lack month/category/`_DOMAIN_SIGNAL_RE` tokens, so the deterministic guards do *not* force them into expense intents—they get caught as `out_of_scope`.

#### 4. The `agent(query, history=None, verbose=True)` State Machine
1. **Deep-copy state:** `state = copy.deepcopy(history) if history else {"turns": [], "context": {}, "comparisons": [], "pending_add": None}`.
2. **Pending Confirmation Handling (`pending_add`):**
   - If a previous turn paused a low-confidence `add_expense` (e.g., `"gym membership"`):
     - User says `"cancel"`/`"no"`/`"nevermind"` -> clears `pending_add` and replies `"Pending expense cancelled."`
     - User supplies an explicit category (without starting a brand-new question like `"how much..."`) -> pops `pending_add`, calls `add_expense(...)`, and confirms.
     - User ignores the prompt and asks a new question -> clears stale `pending_add` and processes the new query normally.
3. **Out-of-Scope Guard:** Blocks queries if `intent == "out_of_scope"`, or low probability without domain signals, or no domain signal outside `classify_expense`/`compare_previous`.
4. **Intent Execution Branches (`try ... except Exception as exc:`):**
   - `compare_previous`: Uses last two entries in `state["comparisons"]` to compare totals.
   - `classify_expense`: Cleans prefix & currency tokens from `raw_desc`, runs `classify_expense(raw_desc)`.
   - `add_expense`: Parses slots, **validates `description`, `amount`, and `date` first**, then if no explicit category was given, runs `classify_expense(desc)`. If `low_confidence=True`, stores `state["pending_add"]` and **refuses to save** until confirmed. Otherwise calls `add_expense(...)`.
   - `compare_months`: Requires 2 months; defaults `y1=2025`, `y2=y1` if years omitted; calls `compare_months(...)`.
   - **Context & Follow-up Resolution:** If query starts with `"what about"` / `"how about"`, inherits `month` and `year` from `state["context"]`. If a month is given without a year, defaults `year = 2025`.
   - `get_highest_category`, `get_category_breakdown`, `get_expenses`, and default `calculate_spending` (which also updates `state["context"]` and appends to `state["comparisons"]` for future `"Which of those two was higher?"` follow-ups).

#### Module 6 Summary
- **What you learned:** How a small `TfidfVectorizer + LogisticRegression` intent classifier combined with regex slot extractors and strict state checks replaces a 4B LLM with zero hallucination.
- **Remember:** `agent()` validates `amount` and `date` *before* classifying or storing `pending_add`, and `copy.deepcopy(history)` keeps multi-turn state isolated.
- **Test your understanding:**
  1. Why does `_parse_add_slots` extract negative numbers like `-50` and bad dates like `2025-13-45` instead of skipping them?
  2. How does `"What about shopping?"` know which month and year to query?
  3. What happens if `pending_add` is active and the user asks `"How much did I spend on food in November?"`?

---

### Module 7: End-to-End Verification Suite (Cell 14)

- **Sections A, B, C:** Run core analytical queries, multi-turn follow-ups (`travel in December` -> `What about shopping?` -> `Which of those two was higher?`), and edge cases (empty month `April 2026`, synonym `groceries`, out-of-scope `What is the capital of France?`).
- **Section D (Backup & Restore + Assertions):**
  - Copies `expenses.csv` to `expenses_backup.csv` before running write/validation tests (`Add 300 rupees...`, `Add -50...`, `Add 500 rupees for gym membership...`, `Add 150 rupees tea on 2025-13-45`).
  - Runs explicit `assert` regression checks verifying: `add_expense(..., None)` raises `ValueError`, `pending_add` doesn't hijack new queries, `"cancel"` clears `pending_add`, out-of-scope traps are blocked, `history` isn't mutated in place, and `|` in descriptions is sanitized in tables.
  - The `finally:` block restores `expenses_backup.csv` back to `DATA_FILE`, deletes `expenses_backup.csv`, and calls `invalidate_expense_cache()`, leaving the dataset at 1,200 clean rows.

---

### Module 8: Interactive Colab / Jupyter Chat UI (Cells 16 & 17)

- **`_CHAT_CSS`:** Scoped CSS classes (`.et-wrap`, `.et-thread`, `.et-user`, `.et-bot`, `.et-tbl-scroll`) styled for clean chat bubbles and sticky-header scrollable expense tables.
- **`_format_bot_html(text)`:** Splits the bot's reply into normal text blocks and Markdown pipe-table blocks (`| ... |`), escapes every piece of text with `html.escape()` to prevent HTML/script (XSS) injection, and converts Markdown tables into styled `<table>` HTML with right-aligned numeric amount columns (`tabular-nums`).
- **`build_chatbot_ui()` (Cell 16) & Launch (Cell 17):**
  - Checks if `agent` and `CLASSIFIER_MODEL` exist in `globals()` to display a green (`● Connected`) or amber status badge.
  - Builds a `widgets.Text` input, `Send` button, `Clear` button, and 5 one-click prompt chips.
  - Inside `on_send()`: disables input/button while running, uses `contextlib.redirect_stdout(buf)` to capture `🔧 tool(...)` trace lines printed by `agent(..., verbose=True)`, updates `state["history"]`, and re-renders the chat thread in `finally:` so controls always re-enable even on error.

---

## 3. End-to-End Execution Flow (Two Concrete Traces)

### Trace A: Analytical Multi-Turn Query (`"What about shopping?"`)
1. **Beforehand:** User asked `"How much did I spend on travel in December?"`. `agent()` set `state["context"] = {"month": 12, "year": 2025, "category": "Travel"}` and appended `{"label": "Travel", "total": 14967.18}` to `state["comparisons"]`.
2. **User clicks/submits:** `"What about shopping?"`.
3. **UI (`on_send`):** Captures stdout, calls `agent("What about shopping?", history=state["history"], verbose=True)`.
4. **Slot & Intent detection:**
   - `months = []`, `years = []`, `explicit_cat = "Shopping"`.
   - `_predict_intent` falls through to `INTENT_CLASSIFIER.predict_proba` -> `"calculate_spending"`.
   - `is_followup` matches `^(?:what|how)\s+about\b` -> inherits `month = 12`, `year = 2025` from `ctx`.
5. **Tool execution:** Calls `calculate_spending(month=12, year=2025, category="Shopping")`.
   - `load_expenses()` hits `_DF_CACHE` (no disk read).
   - `filter_expenses()` masks `_date_dt.dt.month == 12`, `_date_dt.dt.year == 2025`, `_cat_lower == "shopping"`.
   - Returns `{"total_spending": 55423.88, "transaction_count": 23}`.
6. **Reply & UI Render:** `agent()` prints `🔧 calculate_spending(...)`, appends `{"label": "Shopping", "total": 55423.88}` to `comparisons`, and returns `"You spent ₹55,423.88 on Shopping in December 2025 across 23 transactions."`. `on_send()` extracts the `🔧` trace line and renders the HTML bubble.

### Trace B: Low-Confidence Write Guard (`"Add 500 rupees for gym membership on 2025-11-07"`)
1. `_predict_intent` matches `^add\b` + `rupees` -> `"add_expense"`.
2. `_parse_add_slots` extracts `desc="gym membership"`, `amt=500.0`, `dt_str="2025-11-07"`, `exp_cat=None`.
3. Validators pass (`"gym membership"` non-empty, `500.0 > 0`, `"2025-11-07"` valid).
4. `classify_expense("gym membership")` runs:
   - `clean_expense_text` -> `"gym membership"`.
   - Neither `"gym"` nor `"membership"` matches `DomainLexicalTransformer` (`[0, 0, 0, 0]`) or strong LR weights (`fit_intercept=False`).
   - Ensemble outputs `Utilities` at `37.83%` (`< 0.55` -> `low_confidence=True`).
5. `agent()` stores `state["pending_add"] = {"description": "gym membership", "amount": 500.0, "date": "2025-11-07"}` and refuses to write to `expenses.csv`, asking the user to pick from `Food, Travel, Shopping, Utilities`.
6. If the user next replies `"Shopping"`, `agent()` pops `pending_add` and calls `add_expense(...)` -> atomic CSV write -> cache invalidated.

---

## 4. Machine Learning Concepts Used in This Project

| Concept | How It Is Used Here |
|---|---|
| **Supervised Multi-Class Classification** | Predicts 1 of 4 labels (`Food`, `Travel`, `Shopping`, `Utilities`) from text (`CLASSIFIER_MODEL`) and 1 of 9 intents (`INTENT_CLASSIFIER`). |
| **TF-IDF (Term Frequency–Inverse Document Frequency)** | Converts text into sparse numeric weights: words common in one transaction type and rare overall get high weight; `sublinear_tf=True` dampens repeated words. |
| **Word vs. `char_wb` N-grams** | Word `(1, 3)` captures phrases like `"electricity bill"`; `char_wb (3, 5)` captures subwords so unseen words share character patterns. |
| **Data Leakage & `StratifiedGroupKFold`** | Prevents template variants sharing the same `stem` from appearing in both train and test, while keeping class ratios balanced. |
| **Regularization (`C`, `alpha`)** | In `LogisticRegression`, smaller `C` = stronger regularization (prevents overfitting); in `MultinomialNB`, `alpha` = Laplace smoothing (prevents zero probabilities on unseen words). |
| **Probability Calibration & Log-Loss / Brier Score** | Measures how trustworthy predicted probabilities are (`0.0286` log-loss and `0.0019` Brier score on held-out test), enabling the `0.55` confidence threshold. |
| **Soft-Voting Ensemble** | Combines `LogisticRegression` (`weight=2`) and `MultinomialNB` (`weight=1`) by averaging class probabilities. |
| **Class-Imbalance Handling** | `class_weight="balanced"` and `SMOTE` (synthetic minority oversampling in SVD space) ensure rare categories aren't ignored. |

---

## 5. Libraries and Dependencies

| Library | Purpose in This Project | Key Functions / Classes Used | Alternatives |
|---|---|---|---|
| **`pandas`** | Tabular CSV storage, filtering, aggregations | `read_csv`, `DataFrame`, `to_datetime`, `groupby`, `concat` | `polars`, `duckdb`, built-in `csv` |
| **`numpy`** | Math & array operations | `log1p`, `sin`, `cos`, `argmax`, `asarray`, `RandomState` | Python `math` / `statistics` |
| **`scikit-learn`** | Feature extraction, ML models, tuning, CV, metrics | `Pipeline`, `FeatureUnion`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `VotingClassifier`, `StratifiedGroupKFold`, `GridSearchCV`, `learning_curve` | `lightgbm`, `xgboost`, `spacy` |
| **`imbalanced-learn`** | Optional SMOTE stress test in Cell 10 | `SMOTE`, `ImbPipeline` | `class_weight="balanced"`, random oversampling |
| **`matplotlib` & `seaborn`** | EDA, benchmark, confusion matrix, learning curve plots | `subplots`, `barplot`, `boxplot`, `heatmap` | `plotly`, `altair` |
| **`joblib`** | Fast serialization of NumPy-backed sklearn pipelines | `joblib.dump` | `pickle`, `skops` |
| **`ipywidgets` & `IPython.display`** | Interactive chat UI inside Jupyter/Colab | `widgets.HTML`, `Text`, `Button`, `HBox`, `VBox`, `display` | `gradio`, `streamlit` |
| **Stdlib (`re`, `pathlib`, `datetime`, `copy`, `shutil`, `html`)** | Regex parsing, portable paths, dates, deep-copy state, test backups, XSS escaping | `re.compile`, `Path.replace`, `strptime`, `deepcopy`, `html.escape` | — |

---

## 6. Beginner-Friendly Technical Glossary

- **Pipeline (sklearn):** A chain of preprocessing steps + a final model packaged as one object so `.fit()` and `.predict()` apply identical steps without leaking test data.
- **Transformer:** A step with `.fit()` and `.transform()` that converts raw data into numbers (e.g., `TfidfVectorizer`, `DomainLexicalTransformer`).
- **FeatureUnion:** Runs multiple transformers in parallel on the same input and concatenates their outputs side by side.
- **Data Leakage:** When information from the validation/test set accidentally sneaks into training (like near-duplicate stems across splits), causing falsely high scores.
- **Stem (here):** The core expense description left after stripping trailing payment/time phrases (`"via UPI"`, `"today"`).
- **StratifiedGroupKFold:** Cross-validation that keeps class percentages balanced (*Stratified*) AND keeps all rows with the same group ID together (*Group*).
- **OOD (Out-of-Distribution):** Inputs very different from anything in the training data (e.g., `"gym membership"`).
- **Precision / Recall / Macro-F1:** Precision = of predicted X, how many were truly X; Recall = of all true X, how many were found; Macro-F1 = unweighted average of each class's F1 score (treats all classes equally).
- **Log-Loss & Brier Score:** Error metrics for *predicted probabilities* (lower is better); penalize confident wrong answers heavily.
- **Intent & Slot:** *Intent* = user's goal (`calculate_spending`); *Slots* = parameters extracted for that goal (`month=11`, `category="Food"`).
- **Atomic Write:** Writing to a temporary file first and renaming over the target file so crashes never leave a half-written file.
- **`mtime_ns`:** File modification timestamp in nanoseconds, used here to detect if `expenses.csv` changed on disk.

---

## 7. Technical Interview & Project-Viva Q&A

**Q1. Why did you replace the 4B LLM (`Qwen/Qwen3.5-4B`) with `scikit-learn` + regexes?**
**A:** An LLM needed a GPU, caused dependency conflicts, was slow, and hallucinated/bypassed the `low_confidence` guard (saving `"gym membership"` anyway). For a closed domain (4 categories, 9 intents, structured ledger tools), TF-IDF + LogisticRegression/Naive Bayes + deterministic slot parsing runs in milliseconds on CPU, has 0% hallucination on numbers (all math is done by `pandas`), and strictly enforces `low_confidence` confirmation in Python.

**Q2. Why did the original notebook get 100% accuracy randomly, and how did you prove there wasn't hidden leakage?**
**A:** Many descriptions were template variants differing only by `"via UPI"`, `"today"`, etc. Random splitting leaked the same stem across train and test. By stripping suffixes in `extract_description_stem` (reducing 1,200 descriptions to 714 stems) and splitting with `StratifiedGroupKFold(groups=ml_df["stem"])` with `assert stem_overlap == 0`, we forced the test set to contain only unseen stems.

**Q3. Why use `fit_intercept=False` in `LogisticRegression` and `Normalizer(norm="l2")` on `DomainLexicalTransformer`?**
**A:** With an intercept (`bias`), an unknown phrase with zero matching words (`[0, 0, ..., 0]`) still gets pushed toward whichever class happened to have the largest intercept. With `fit_intercept=False` and zero-preserving L2 normalization, an unknown input produces zero logits `[0, 0, 0, 0]` in LR, giving uniform `25%` uncertainty so `LOW_CONFIDENCE_THRESHOLD = 0.55` reliably catches OOD items like `"gym membership"`.

**Q4. Why did `MultiView + SVD + HistGB` perform worse (`0.9490` CV Acc) and run slower (`6.24s`) than linear models (`1.0000` CV Acc, `~1.0s`)?**
**A:** Short text TF-IDF creates high-dimensional sparse features where classes are nearly linearly separable. Compressing sparse features into 40 dense `TruncatedSVD` components throws away fine keyword distinctions, and fitting 4-class gradient-boosted trees on dense floats is much slower than solving a linear model on sparse vectors.

**Q5. Why didn't you include `amount` and `date` in the production classifier?**
**A:** In the Cell 8 ablation (`Metadata-Augmented`), adding `log_amount`, `is_weekend`, `month_sin`, and `month_cos` scored `0.9969` CV Acc / `0.0304` LogLoss—no better than pure text (`1.0000` Acc / `0.0242` LogLoss for SGD). Moreover, `classify_expense(description)` only receives text (e.g., when inferring `"groceries"` in `"How much did I spend on groceries..."`).

**Q6. Why tune with `neg_log_loss` instead of `accuracy`?**
**A:** Several models tie at `1.0000` accuracy, so accuracy cannot distinguish crisp vs. overconfident probability estimates. Optimizing `neg_log_loss` selects regularization (`C=8.0`, `alpha=0.5`) that yields well-calibrated probabilities—critical because our `add_expense` safety guard relies on `confidence < 0.55`.

**Q7. How does the assistant prevent an attacker or accidental `|` character from breaking the UI?**
**A:** `expenses_to_table` replaces `|` with `/` and collapses whitespace, and `_format_bot_html` passes every string (user message, bot text, trace, table headers, and cells) through `html.escape()` before injecting into HTML.

---

## 8. Current Limitations & Realistic Improvements

1. **Custom globals in pickled artifact:** Because `clean_expense_text` and `DomainLexicalTransformer` are defined in the notebook (`__main__`), `joblib.load("expense_classifier.joblib")` in a *separate* Python script fails unless those symbols are imported from a shared `.py` module.
2. **Hardcoded default year `2025`:** In Cell 12, asking *"How much did I spend in February?"* without specifying a year defaults to `2025` (matching the majority of the starter dataset), even though the dataset also includes `2026-01` through `2026-03`. A realistic improvement is defaulting to the latest year present in `expenses.csv` for that month (or the current calendar year).
3. **Small intent training set & rigid slot regexes:** `INTENT_CLASSIFIER` trains on 46 utterances, and `_infer_category_term` only looks after `"on"` or `"for"`. Phrasings like *"How much did my coffee cost in April?"* or *"Add ₹250 for coffee and snacks"* could miss the keyword or extract noisy text. Expanding `_INTENT_TRAINING_DATA` and adding multi-item/synonym handling would improve recall.
4. **No edit/delete/budget tools:** Users can view and add expenses, but cannot delete a mistaken row, edit a category, or set monthly budgets through `agent()`.
5. **Single-process file storage:** CSV + in-memory `_DF_CACHE` works great for one user in a notebook, but concurrent users writing simultaneously would race on `expenses.csv`; upgrading to SQLite resolves concurrency cleanly.
