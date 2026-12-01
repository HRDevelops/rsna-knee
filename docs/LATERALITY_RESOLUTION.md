# Laterality resolution — DICOM tag x report cross-check

Tag/report agreement on the 796 studies where BOTH a consistent tag side and an unambiguous report side exist: **784/796 (98.5%)**.

## Final side source breakdown

| Source | n studies |
|---|---|
| tag | 2178 |
| none_needs_classifier | 1491 |
| report | 712 |
| conflict_unresolved | 24 |
| tag_bilateral | 1 |
| conflict_resolved_by_report | 1 |

## Tag-conflict studies (25 total)

**Read this before treating these as resolved or as data errors.** A study-level L/R conflict across series is exactly what you'd see from a genuinely BILATERAL exam (both knees imaged in one study) — which breaks the whole one-side-per-study assumption the flip-right-knees pipeline (CLAUDE.md §5) is built on. Almost all of these have no report-stated side either (report=UNKNOWN), consistent with a bilateral study rather than a mislabel. **Recommendation: handle these per-SERIES, not per-study** — look up each series' own Laterality tag and flip/route it individually, rather than forcing one study-wide side decision. Don't silently pick a side and move on.

Per-study IDs removed on 2026-12-02 (RSNA MIRA research-use agreement: no redistribution of any portion of the dataset). Summary of the 25 rows: conflict_resolved_by_report 1, conflict_unresolved 24.

## Studies with NO side source (1491) — need the trained classifier

These 1491 studies have neither a usable DICOM Laterality tag nor a report-extracted side. They depend entirely on the report-supervised side classifier (EXECUTION_PLAN Phase 2.3) once it's trained on the 2891 studies that already have a side label from tag/report.

## Bilateral-tagged studies (1) — special-case, do not laterality-normalize blindly

- [study ID withheld]
