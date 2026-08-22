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
- Upload, fetch, complete, and error stages are visible in the upload column without changing the API lifecycle.
- Completed cases expose local review actions: print, copy generated summary when present, download currently selected image, and start a new case.

## Controls
- Native file input and native select are accepted for this prototype because platform-owned picker behavior is acceptable.
- Advanced API base URL fields remain available for local and deployment testing, but they are secondary to the main clinical workflow.
- All actions use native buttons. Navigational actions use anchors or router links.
- Scan viewer controls may change presentation only: selected/compare mode, zoom, overlay opacity, and selected image thumbnail. They must reuse existing image URLs and must not create new clinical outputs.

## Canonical UI Map
| Capability | Canonical owner | Source of truth | Allowed variants | Verification |
|---|---|---|---|---|
| Select/Listbox | Native select controls | UX-CONTRACT.md | native | keyboard and form smoke checks |
| Form | Workspace upload forms | UX-CONTRACT.md | MRI upload, CT upload | missing-file, busy, error, success checks |
| Analysis progress | Upload column progress steps | UX-CONTRACT.md | MRI, CT | upload, fetch, complete, error checks |
| Review action bar | Completed result action bar | UX-CONTRACT.md | MRI, CT | print/copy/new-case smoke checks |
| Scan viewer | Result image viewer | UX-CONTRACT.md | MRI slice set, CT slice set | selected, compare, zoom, opacity, download checks |
| Scrollbar | Global application stylesheet | DESIGN.md | document, raw JSON panels | computed style and browser preview |

## Accessibility
Target WCAG 2.2 AA. Labels must be associated with fields, focus must be visible, status messages must be announced through live regions, and controls must remain reachable at narrow widths.
