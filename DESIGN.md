---
version: alpha
colors:
  canvas: "#F7F9FA"
  surface: "#FBFDFD"
  surfaceMuted: "#EEF3F4"
  ink: "#102027"
  muted: "#5B6B76"
  line: "#D6E0E3"
  accent: "#087E8B"
  accentStrong: "#075E68"
  amber: "#B87900"
  danger: "#B3261E"
typography:
  sans:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
  mono:
    fontFamily: "'SF Mono', 'Roboto Mono', ui-monospace, Consolas, monospace"
rounded:
  DEFAULT: "10px"
  panel: "14px"
  pill: "999px"
spacing:
  compact: "0.75rem"
  panel: "1.25rem"
  section: "5rem"
components:
  button:
    radius: "999px"
  panel:
    radius: "14px"
  input:
    radius: "10px"
---

## Overview
OrthoMetrX should feel like a focused clinical imaging workstation for orthopedic and radiology teams. It is a research prototype, so the interface must be honest about scope while still presenting the analysis workflow with production-level clarity.

The visual north star is a radiology review room: quiet surfaces, crisp measurement typography, dark image canvases, teal segmentation accents, and amber measurement highlights. The interface must never resemble a generic AI landing page, consumer wellness brand, or decorative dashboard.

## Colors
Use a light clinical canvas as the default page theme. Teal is the only brand accent and should identify primary actions, selected states, segmentation emphasis, and links. Amber is reserved for measurement callouts and cautionary status. Danger red is only for errors or prototype safety warnings.

Dark surfaces are used only inside imaging panels, raw JSON blocks, and scan canvases. The website itself is light-theme only. Preserve contrast for clinical labels, file controls, and measurement values.

## Typography
Use the sans family for product copy and controls. Use the mono family only for case IDs, numeric measurements, JSON, and fit scores. Headings should be compact and precise, with no oversized marketing type inside the app workspace.

## Layout
The landing page is brand-led and spacious. The app workspace is denser, with tabs for MRI and CT flows and result panels arranged for scanning. Multi-column layouts collapse to one column below tablet widths.

The doctor review surface uses a single-case workstation pattern: upload and case context stay in the left column, review actions stay near the top of completed results, and image inspection appears before deep technical/raw JSON details. Print output should prioritize report sections over navigation and controls.

## Elevation & Depth
Use bordered panels and subtle tinted shadows. Cards exist for concrete repeated units such as upload panels, result sections, image frames, and measurement groups. Avoid decorative nested cards.

## Shapes
Panels use 14px radius, fields use 10px radius, and primary command buttons use pill radius. Do not mix arbitrary radius values.

## Components
Buttons must have hover, active, focus-visible, disabled, and busy states. Inputs always have visible labels. Result imagery sits on a dark image canvas with captions outside the image.

Scan viewer controls use light control surfaces with dark image canvases. Zoom, overlay opacity, selected/compare modes, and thumbnail selection are UI inspection aids only; they must not imply a new backend analysis capability. Safety notes should appear near primary analysis metrics, not only at page or landing disclaimers.

## Do's and Don'ts
Do use teal segmentation lines, amber measurement accents, honest prototype copy, and stable clinical layouts.

Do not use purple gradients, fake product screenshots, decorative blobs, em dash punctuation, generic testimonial content, or clinical claims that are not supported by the current API.
