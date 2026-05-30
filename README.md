# AI Companion Governance Taxonomy

This folder contains the empirical analysis workflow for the AI companion governance thesis.

## Folder Layout

```text
AI governance/
  data/
    ...                      # Coded evidence tables and source metadata
  outputs/
    ...                      # Generated reports, figures, and workbooks
  papers/                    # Research papers and AIID incidents
  scripts/
    run_taxonomy.py          # Reusable taxonomy pipeline
```

## Input Format

The script expects a `.tsv`, `.csv`, or `.xlsx` file with these required columns:

| Column | Meaning |
|---|---|
| `Article ID` | Short source identifier |
| `Title` | Source title |
| `Area` | Application area or incident category |
| `Description` | Coded evidence sentence |
| `Position` | Page, DOI, incident ID, or other locator |
| `step1-label` | One or more risk labels separated by semicolons |

Optional columns are also used when present:

| Column | Meaning |
|---|---|
| `Source Type` | Example: `Literature` or `AIID Incident` |
| `Citation Key` | BibTeX key or source ID |
| `Governance Tool` | Candidate governance response |

## Run the Pipeline

```bash
python3 scripts/run_taxonomy.py \
  --input path/to/coded_data.tsv \
  --output-dir outputs/member_analysis \
  --prefix member
```

For Excel input, use:

```bash
python3 scripts/run_taxonomy.py \
  --input path/to/coded_data.xlsx \
  --sheet-name Sheet1 \
  --output-dir outputs/member_analysis \
  --prefix member
```

The script creates:

- `{prefix}_coded_data.xlsx`
- `{prefix}_risk_clusters.xlsx`
- `{prefix}_risk_categories.xlsx`
- `{prefix}_cluster_report.txt`
- `{prefix}_category_scene_heatmap.png`
- `{prefix}_category_size.png`
- `{prefix}_dendrogram.png`
- `{prefix}_risk_sunburst.html`
