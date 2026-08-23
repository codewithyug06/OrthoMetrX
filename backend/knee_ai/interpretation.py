"""
Deterministic "what do these numbers mean" layer. Runs instantly (no LLM
call) and is always present in both pipelines' output, so the UI never has
to show a bare number with no context. This is separate from Step 10's
Featherless narrative (summary.py): this module explains *why* a number
falls where it does; Featherless later turns the whole result into a short
radiologist-facing paragraph. Both ground themselves in numbers that are
actually in the JSON -- neither invents anything.

Every metric returned here carries a `citation` (where the reference range
or method comes from) and, where a design choice was made instead of an
obvious alternative, a `reasoning` (why that choice, not the alternative) --
so the UI can show both without a reader having to trust an unexplained
number. Text is written for someone reading fast (a radiologist scanning
for what's actionable), not as a plain-language explainer -- see
summary.py for the separate plain-language narrative.

Why 3 meniscus regions (anterior/middle/posterior): this matches the
standard radiological convention for describing meniscal horn/body zones
-- it's a simplification (real meniscus anatomy and pathology don't
respect sharp equal-thirds boundaries) but it maps onto how a radiologist
would already describe meniscal location, rather than an arbitrary binning
choice.

Scope: what this module (and the pipeline feeding it) does NOT assess --
meniscal tears, extrusion, signal abnormality, joint effusion, and bone
marrow lesions on the MRI side; bone quality/density, rotational
alignment, and mechanical axis on the CT side. All of those need a
radiologist's visual read of the source images; none are derivable from a
segmentation mask's geometry.
"""
from .implant import SIZE_RANGE_MM
from .oa_score import NORMATIVE_MEAN_THICKNESS_MM, W_AGE, W_THICKNESS

# --- Citations, one source of truth per fact, reused wherever that fact is cited. ---
CITATION_MENISCUS_THICKNESS = (
    "bloecker et al. 2013, cartilage -- healthy adult meniscal body thickness ~4-6mm"
)
CITATION_OA_HEURISTIC = (
    "not a validated score -- kl grading needs a weight-bearing x-ray and isn't "
    "derivable from an mri mask; no labeled outcome dataset was available to fit a "
    "classifier instead (see oa_score.py)"
)
CITATION_ADULT_WIDTH_RANGE = (
    "range consistent with measured adult epicondylar/tibial-plateau ml width across "
    "this project's mri and ct test cases (70-92mm)"
)
CITATION_COMPARTMENT_PATTERN = (
    "varus-pattern knee oa affects the medial compartment more often than lateral "
    "(clinical literature) -- context, not a per-patient diagnostic claim"
)
CITATION_IMPLANT_GRANULARITY = (
    "refai et al. 2020, j clin orthop trauma (pmid 32189945) -- finer implant size "
    "granularity measurably reduces anterior femoral notching"
)
CITATION_SEX_SIZING = (
    "chen et al. 2020, bone joint j (pmid 32475285) -- sex + height + weight predict "
    "tka size within 5% tolerance in 94-97% of 8,100 real cases"
)

# Meniscus thickness classification bounds. THIN/THICK are intentionally
# wider than Bloecker's central 3-6mm range (2.5/6.0) so minor deviation
# isn't flagged as notable -- illustrative cutoffs for this heuristic, not
# a clinically validated threshold.
THIN_THRESHOLD_MM = 2.5
THICK_THRESHOLD_MM = 6.0

# Reuse implant.py's real adult ML-width range for both femur/tibia bone
# geometry sanity notes instead of maintaining a second range here.
ADULT_FEMUR_ML_RANGE_MM = SIZE_RANGE_MM
ADULT_TIBIA_ML_RANGE_MM = SIZE_RANGE_MM

MRI_SCOPE_NOTE = (
    "Measures meniscal thickness by region and bone geometry only. Does not detect "
    "tears, extrusion, signal abnormality, effusion, or marrow lesions -- those need "
    "a radiologist's visual read of the source images."
)
CT_SCOPE_NOTE = (
    "Measures bone ML/AP geometry for implant size matching only. Does not assess "
    "bone quality/density, rotational alignment, or mechanical axis."
)

SEX_SIZING_NOTE_TEXT = (
    "Patient sex recorded as {sex}; documentary context, not used to adjust the "
    "measured-width ranking (the direct measurement is already the more informative input)."
)


def _classify_thickness(mean_mm: float) -> str:
    if mean_mm < THIN_THRESHOLD_MM:
        return "thin"
    if mean_mm > THICK_THRESHOLD_MM:
        return "thick"
    return "typical"


def _in_range_note(value_mm: float, range_mm: tuple, label: str) -> dict:
    lo, hi = range_mm
    in_range = lo <= value_mm <= hi
    if in_range:
        text = f"{label} {value_mm:.1f}mm -- within typical adult range ({lo:.0f}-{hi:.0f}mm)."
    else:
        side = "below" if value_mm < lo else "above"
        text = (f"{label} {value_mm:.1f}mm -- {side} typical adult range ({lo:.0f}-{hi:.0f}mm); "
                 f"more often frame size than pathology.")
    return {"text": text, "in_range": in_range, "citation": CITATION_ADULT_WIDTH_RANGE}


def interpret_meniscus(meniscus: dict) -> list:
    """Only notable (non-typical) regions -- an empty list means every
    region measured typical, not that the meniscus wasn't analyzed (the
    frontend shows the full per-region thickness table unconditionally
    alongside this list, precisely to avoid that misreading)."""
    findings = []
    for side in ("medial", "lateral"):
        for region in ("anterior", "middle", "posterior"):
            data = meniscus[side][region]
            if data["n_columns"] == 0:
                continue
            cls = _classify_thickness(data["mean_mm"])
            if cls == "typical":
                continue
            findings.append({
                "region": f"{side} {region}",
                "classification": cls,
                "detail": f"{side.capitalize()} {region}: {data['mean_mm']:.1f}mm ({cls}).",
                "citation": CITATION_MENISCUS_THICKNESS,
                "reasoning": (
                    f"flagged outside {THIN_THRESHOLD_MM:.1f}-{THICK_THRESHOLD_MM:.1f}mm -- "
                    f"wider than Bloecker's central 3-6mm range so minor deviation isn't over-flagged"
                ),
            })
    return findings


def interpret_compartments(meniscus: dict) -> dict:
    """Compares medial vs. lateral mean thickness (averaged across all 3
    regions per side)."""
    def side_mean(side_data):
        values = [r["mean_mm"] for r in side_data.values() if r["n_columns"] > 0]
        return sum(values) / len(values) if values else None

    medial_mean = side_mean(meniscus["medial"])
    lateral_mean = side_mean(meniscus["lateral"])

    if medial_mean is None or lateral_mean is None:
        return {"text": "Compartment comparison unavailable (missing data on one side).",
                "citation": None}

    diff = lateral_mean - medial_mean
    if abs(diff) < 0.3:
        text = f"Medial {medial_mean:.1f}mm vs lateral {lateral_mean:.1f}mm -- no notable asymmetry."
        return {"text": text, "citation": None}

    thinner_side = "medial" if diff > 0 else "lateral"
    text = f"Medial {medial_mean:.1f}mm vs lateral {lateral_mean:.1f}mm -- {thinner_side} thinner."
    citation = CITATION_COMPARTMENT_PATTERN if thinner_side == "medial" else None
    return {"text": text, "citation": citation}


def interpret_oa_score(oa: dict, age_years: float) -> dict:
    thickness_mm = oa["overall_mean_meniscus_thickness_mm"]
    thickness_term = W_THICKNESS * (NORMATIVE_MEAN_THICKNESS_MM - thickness_mm)
    age_term = W_AGE * (age_years - 50.0) / 20.0
    dominant = "age" if abs(age_term) > abs(thickness_term) else "thickness"

    return {
        "age_years": age_years,
        "reference_age": 50.0,
        "thickness_mm": round(thickness_mm, 1),
        "reference_thickness_mm": NORMATIVE_MEAN_THICKNESS_MM,
        "thickness_contribution": round(thickness_term, 3),
        "age_contribution": round(age_term, 3),
        "dominant_factor": dominant,
        "explanation": (
            f"Driven mainly by {dominant} "
            f"(thickness {thickness_term:+.2f}, age {age_term:+.2f})."
        ),
        "citation": CITATION_OA_HEURISTIC,
        "reasoning": (
            "hand-picked sigmoid over age + thickness, not a trained classifier -- "
            "honest about being unvalidated rather than falsely authoritative"
        ),
    }


def interpret_mri_result(result: dict) -> dict:
    findings = interpret_meniscus(result["meniscus"])
    oa_explanation = interpret_oa_score(result["oa"], result["age_years"])
    compartment_note = interpret_compartments(result["meniscus"])

    bone_notes = [
        _in_range_note(result["femur"]["ML_mm"], ADULT_FEMUR_ML_RANGE_MM, "Femur ML"),
        _in_range_note(result["tibia"]["ML_mm"], ADULT_TIBIA_ML_RANGE_MM, "Tibia ML"),
    ]

    if findings:
        headline = f"{len(findings)} meniscus region(s) outside typical thickness range."
    else:
        headline = "All measured meniscus regions within typical thickness range."

    return {
        "headline": headline,
        "scope_note": MRI_SCOPE_NOTE,
        "meniscus_findings": findings,
        "compartment_comparison": compartment_note,
        "oa_score_explanation": oa_explanation,
        "bone_geometry_notes": bone_notes,
        "sex_note": (
            {"text": SEX_SIZING_NOTE_TEXT.format(sex=result["patient_sex"]), "citation": CITATION_SEX_SIZING}
            if result.get("patient_sex") else None
        ),
    }


def interpret_ct_result(result: dict) -> dict:
    femur_ml = result["femur"]["ML_mm"]
    bone_notes = [_in_range_note(femur_ml, ADULT_FEMUR_ML_RANGE_MM, "Femur ML")]

    best_femoral = result["implant"]["femoral"][0]
    femoral_note = {
        "text": (
            f"Femoral size {best_femoral['label']} ({best_femoral['size_ml_mm']:.0f}mm) matches "
            f"measured {femur_ml:.1f}mm at {best_femoral['fit_score_pct']:.0f}% fit."
        ),
        "citation": CITATION_IMPLANT_GRANULARITY,
        "reasoning": "10 evenly-spaced sizes, not 3-4 coarse bands -- finer granularity is a real, citable improvement",
    }

    tibial_note = None
    tibia_source = result.get("tibia_source")
    if result["implant"].get("tibial"):
        best_tibial = result["implant"]["tibial"][0]
        if tibia_source == "ct":
            # Real CT measurement -- same treatment as femur above.
            tibia_ml = result["tibia"]["ML_mm"]
            bone_notes.append(_in_range_note(tibia_ml, ADULT_TIBIA_ML_RANGE_MM, "Tibia ML"))
            tibial_note = {
                "text": (
                    f"Tibial size {best_tibial['label']} ({best_tibial['size_ml_mm']:.0f}mm) matches "
                    f"measured {tibia_ml:.1f}mm at {best_tibial['fit_score_pct']:.0f}% fit."
                ),
                "citation": CITATION_IMPLANT_GRANULARITY,
            }
        elif tibia_source == "mri_linked":
            # Fallback estimate, not a CT measurement -- text/citation
            # deliberately distinct so this can never read as equivalent to
            # the CT-measured case above; see ct_pipeline.py's
            # mri_tibia_fallback docstring for why this path exists at all.
            tibial_note = {
                "text": (
                    f"Tibial size {best_tibial['label']} ({best_tibial['size_ml_mm']:.0f}mm) matches "
                    f"{best_tibial['fit_score_pct']:.0f}% fit -- estimated from a linked MRI, not this CT."
                ),
                "citation": (
                    "no CT tibia available for this scan (see tibia_note) -- sized from a linked "
                    "MRI case's tibia measurement instead"
                ),
                "reasoning": (
                    "MRI tibia geometry substituted only because no CT tibia license is active; "
                    "MRI's cortical bone edges are less precise than CT's bone-window imaging, so "
                    "this is lower-confidence than a real CT-based tibial size -- prefer activating "
                    "the CT license over relying on this long-term"
                ),
            }
        elif tibia_source == "femur_ratio":
            # Least confident of the three tibial sizing tiers -- no direct
            # tibial geometry at all, real or linked. Text/citation say so
            # plainly rather than presenting a size number with no
            # indication it's a same-scan proxy.
            tibial_note = {
                "text": (
                    f"Tibial size {best_tibial['label']} ({best_tibial['size_ml_mm']:.0f}mm) matches "
                    f"{best_tibial['fit_score_pct']:.0f}% fit -- estimated from this scan's own femur "
                    f"width, not a tibial measurement."
                ),
                "citation": (
                    "no CT tibia and no linked MRI available for this scan (see tibia_note) -- sized "
                    "from this CT's own femoral ML width using a 1:1 proxy ratio "
                    "(implant.py FEMUR_TO_TIBIA_ML_RATIO)"
                ),
                "reasoning": (
                    "that ratio is not a validated clinical figure -- it is the least additional "
                    "assumption available (this project's femoral and tibial size tables already "
                    "share the same physical scale), used only because both the licensed CT model "
                    "and an MRI link are unavailable here; least confident of the three tibial "
                    "sizing paths this project supports, prefer activating the CT license or "
                    "linking an MRI case over relying on this long-term"
                ),
            }

    return {
        "headline": femoral_note["text"],
        "scope_note": CT_SCOPE_NOTE,
        "femoral_sizing_explanation": femoral_note,
        "tibial_sizing_explanation": tibial_note,
        "bone_geometry_notes": bone_notes,
        "sex_note": (
            {"text": SEX_SIZING_NOTE_TEXT.format(sex=result["patient_sex"]), "citation": CITATION_SEX_SIZING}
            if result.get("patient_sex") else None
        ),
    }
