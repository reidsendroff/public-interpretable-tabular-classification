# Data Sources

## Dataset: Harvard CSCI E-82 HW3 Competition Data

### Status

| File | Status | Size | Location |
|------|--------|------|----------|
| `train_data.csv` | Must obtain from course | ~8 MB | `data/train_data.csv` |
| `test_data.csv` | Must obtain from course | ~11 MB | `data/test_data.csv` |
| `sample_solution.csv` | Included | ~11 KB | `data/sample_solution.csv` |
| `2025-e-82-competition.zip` | Must obtain from course | ~16 MB | `data/2025-e-82-competition.zip` |

Files over 10 MB are excluded from git tracking (see `.gitignore`). `sample_solution.csv` is included as a format reference.

---

## Dataset Description

### Origin

This dataset was distributed exclusively as part of the Harvard Extension School CSCI E-82 Advanced Machine Learning course (Fall 2025). It is a proprietary competition dataset; the real-world domain was intentionally withheld from students. Feature names are anonymized.

### Format

- File type: CSV
- Encoding: UTF-8
- Separator: comma

### Schema

**Training set:** 4,584 rows × 670 columns (669 features + 1 target)

**Test set:** 1,732 rows × 669 columns (same features, no target)

### Feature Groups

| Group | Columns | Type | Notes |
|-------|---------|------|-------|
| x-series | `x1`–`x103` | Binary (0/1) and continuous | Mixed numeric; `x1`–`x4` are binary integers |
| y-series | `y1`–`y200+` | Continuous float | Anonymized numeric features |
| z-series | `z1`–`z221` | Continuous float | Anonymized numeric features; highest count group |
| `subject` | 1 column | Categorical string | 11 levels in train (A–D, F–M); 13 in test (adds E, J) |
| `state` | 1 column | Categorical string | Present in both train and test |
| `phase` | 1 column | Categorical | Numerical or string encoding |
| `output` | 1 column | Binary integer (0 or 1) | **Target variable; train only** |

### Class Distribution (Training Set)

| Class | Count | Proportion |
|-------|-------|------------|
| 1 (positive) | 3,873 | 84.5% |
| 0 (negative) | 711 | 15.5% |

The dataset is heavily imbalanced. Models used `class_weight='balanced'` (RF) and `scale_pos_weight=0.18` (XGBoost) to compensate.

### Key Distribution-Shift Issue

The `subject` column presents a critical train/test distribution mismatch:

- **Training subjects:** A, B, C, D, F, G, H, I, K, L, M (11 categories)
- **Test subjects:** A, B, C, D, **E**, F, G, H, I, **J**, K, L, M (13 categories)
- **Rows with unseen subjects in test:** 941 of 1,732 = **54.3%**

Subject E projects almost perpendicularly to all other subjects in PCA space, indicating it represents a structurally distinct subpopulation with no training analog.

### Sample Row (test_data.csv)

```
id,x1,x2,x3,x4,x5,x6,x7,...,subject,state,phase
0,0,0,0,1,4.666,-17.397,0.068,...,A,...,...
```

---

## How to Obtain the Data

This dataset is distributed through the Harvard Extension School course portal. If you are a course student:

1. Log in to the course portal.
2. Download `2025-e-82-competition.zip`.
3. Extract to `data/`:
   ```bash
   mkdir -p data
   unzip 2025-e-82-competition.zip -d data/
   ```

### Expected Directory State After Setup

```
data/
├── 2025-e-82-competition.zip
├── train_data.csv          (~8 MB)
├── test_data.csv           (~11 MB)
├── sample_solution.csv     (~11 KB)
└── DATA_SOURCES.md
```

### Verification

```python
import pandas as pd
train = pd.read_csv('data/train_data.csv')
test  = pd.read_csv('data/test_data.csv')
assert train.shape == (4584, 670), f"Unexpected shape: {train.shape}"
assert test.shape  == (1732, 669), f"Unexpected shape: {test.shape}"
print("Data verified.")
```

---

## Alternative Data Fallback

No publicly available substitute for this exact dataset is known. The anonymized feature names (`x1`, `y1`, `z1`, etc.) prevent domain identification. If you are attempting to replicate the methodology on a different dataset, any binary classification problem with:

- High dimensionality (>500 features)
- A categorical identifier column with class-distribution shift between train and test
- Class imbalance

...will exercise the same pipeline. The [OpenML](https://www.openml.org/) repository and [UCI ML Repository](https://archive.ics.uci.edu/) contain suitable candidates.

---

## Privacy

- The dataset does not contain personally identifiable information (PII) as distributed.
- Do not commit files over 10 MB to this repository.
- Do not redistribute the competition data outside the course context.
