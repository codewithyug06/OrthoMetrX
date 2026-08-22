# OrthoMetrX UX Contract

## Overview
The frontend has two preserved clinical research workflows: MRI meniscus and OA analysis, and CT implant sizing. The redesign may change layout and presentation, but it must not change the backend feature set or invent new clinical behavior.

## Canonical Flows
- Landing page: `/` presents the product and sends users to `/app` with a single `Get started` action.
- MRI flow: user selects an MRI `.nii.gz`, enters age and optional sex, submits to `/analyze`, fetches `/results/{id}`, then renders slice images and optional summary.
- CT flow: user selects a CT `.nii.gz`, `.nii`, `.gz`, or DICOM `.zip`, optionally selects sex, submits to `/analyze_ct`, fetches `/results_ct/{id}`, then renders slice images and optional summary.

## State Behavior
- Missing files show inline errors and do not call the API.
- During upload and analysis, the triggering button is disabled and keeps stable dimensions.
- API failures show inline recoverable errors with the backend detail when available.
- Successful analysis reveals results in the same tab without navigating away.
- Summary generation is optional, disabled while running, and failure is shown inline.

## Controls
- Native file input and native select are accepted for this prototype because platform-owned picker behavior is acceptable.
- Advanced API base URL fields remain available for local and deployment testing, but they are secondary to the main clinical workflow.
- All actions use native buttons. Navigational actions use anchors or router links.

## Canonical UI Map
| Capability | Canonical owner | Source of truth | Allowed variants | Verification |
|---|---|---|---|---|
| Select/Listbox | Native select controls | UX-CONTRACT.md | native | keyboard and form smoke checks |
| Form | Workspace upload forms | UX-CONTRACT.md | MRI upload, CT upload | missing-file, busy, error, success checks |
| Scrollbar | Global application stylesheet | DESIGN.md | document, raw JSON panels | computed style and browser preview |

## Accessibility
Target WCAG 2.2 AA. Labels must be associated with fields, focus must be visible, status messages must be announced through live regions, and controls must remain reachable at narrow widths.
