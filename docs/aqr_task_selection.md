# AQR-WebRL 2.0 task selection (frozen before the primary study)

Plan section 3 requires: exact task IDs, difficulty group, horizon, permitted actions,
candidate-construction rule and reason for inclusion, with selection "based on verified
environment availability and your agent's declared action space, not only on tasks where
the quantum model appears successful." This record was made on **2026-09-24, before any
AQR-WebRL model was trained**, from the grounding audit (`python -m aqr_webrl.audit`,
20 episodes per task and policy, audit instance range 50,000,000+).

**Declared action space:** `CLICK_ELEMENT(ref)` on visible elements that pass the
v1.0 candidate filter, and `FOCUS_ELEMENT_AND_TYPE_FIELD(ref, field)` on editable inputs
for each task field. No drag, hover, scroll, modifier-click, key press or free-form typing.

**Solvability evidence:** any success by either the rule-based grounding agent or the
random valid-action agent proves a successful action sequence exists inside the
candidate sets. Rule-based success also shows the instruction grounding is correct.

## Main suite (training and evaluation)

| Family (plan table) | Task ID | Horizon | Rule | Random | Mean cands | Reason |
|---|---|---:|---:|---:|---:|---|
| Basic interaction | `miniwob/click-button-v1` | 8 | 0.95 | 0.55 | 8.9 | grounding correctness |
| Text entry | `miniwob/enter-text-v1` | 12 | 1.00 | 0.30 | 3.0 | action-value learning |
| Multi-step clicking | `miniwob/click-button-sequence-v1` | 10 | 0.00 | 0.35 | 2.0 | sequential decisions |
| Form completion | `miniwob/form-sequence-2-v1` | 12 | 0.00 | 0.05 | 16.0 | action dependencies (replaces form-sequence) |
| Checkbox selection | `miniwob/click-checkboxes-v1` | 10 | 0.05 | 0.00 | 9.5 | multiple valid candidates |
| Option selection | `miniwob/click-option-v1` | 10 | 0.00 | 0.10 | 10.4 | selection behaviour |
| DOM complexity | `miniwob/navigate-tree-v1` | 12 | 0.95 | 0.20 | 5.0 | hierarchical DOM (replaces click-scroll-list) |
| Navigation | `miniwob/click-link-v1` | 8 | 1.00 | 0.40 | 3.2 | semantic grounding |

## Held-out suite (zero-shot transfer, RQ4)

| Family | Task ID | Horizon | Rule | Random | Mean cands |
|---|---|---:|---:|---:|---:|
| Tabbed navigation | `miniwob/click-tab-2-v1` | 10 | 0.40 | 0.20 | 5.8 |
| Dynamic suggestions | `miniwob/use-autocomplete-nodelay-v1` | 12 | 0.25 | 0.10 | 6.2 |
| Multi-field semantic entry | `miniwob/login-user-v1` | 12 | 0.00 | 0.05 | 9.0 |
| Dialog interaction | `miniwob/click-dialog-2-v1` | 8 | 1.00 | 0.20 | 3.0 |

## Rejected before the study (unsupported under the declared action space)

| Task | Rule | Random | Cause |
|---|---:|---:|---|
| `form-sequence-v1` (plan) | 0.00 | 0.00 | requires dragging a slider |
| `click-scroll-list-v1` (plan) | 0.00 | 0.00 | targets are 2+ items; needs Ctrl-click multi-select |
| `choose-list-v1` (plan held-out) | 0.05 | 0.05 | options of a closed `<select>` are absent from the DOM observation (2 candidates) |
| `click-dialog-v1` (plan held-out) | 1.00 | 1.00 | single candidate; random succeeds every time |
| `click-collapsible-2-v1` | 0.00 | 0.00 | no visible candidates at reset |
| `click-collapsible-v1`, `click-menu-2-v1` | 0.00 | 0.00 | one candidate; content revealed by hover/animation |
| `use-spinner-v1`, `click-checkboxes-soft-v1`, `form-sequence-3-v1` | 0.00 | 0.00 | no success in 20 episodes by either agent |
| `focus-text-v1`, `click-widget-v1` | 1.00 / 0.60 | 1.00 / 0.55 | too easy to discriminate methods |

Supporting unsupported actions (select-option, drag, modifier-click) would be a separate
action-space extension. It must be implemented for every method and re-audited, never
added only for the proposed model.

Raw audit files: `results/aqr/grounding_audit/audit_clean.csv`,
`results/aqr/grounding_audit/audit_replacements.csv`. Re-run with 50 episodes and all
perturbations before Stage 4: `.\scripts\aqr\grounding_audit.ps1 -Episodes 50`.
