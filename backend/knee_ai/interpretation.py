"""
Deterministic "what do these numbers mean" layer. Runs instantly (no LLM
call) and is always present in both pipelines' output, so the UI never has
to show a bare number with no context. This is separate from Step 10's
Featherless narrative (summary.py): this module explains *why* a number
falls where it does using the same reference ranges already cited in
oa_score.py and implant.py; Featherless later turns the whole result into
prose. Both ground themselves in numbers that are actually in the JSON --
neither invents anything.

Why 3 meniscus regions (anterior/middle/posterior): this matches the
standard radiological convention for describing meniscal horn/body zones
(anterior horn, body, posterior horn) -- it's a simplification (real
meniscus anatomy and pathology don't respect sharp equal-thirds
boundaries) but it maps onto how a radiologist would already describe
meniscal location, rather than an arbitrary binning choice.

Scope: what this module (and the pipeline feeding it) does NOT assess,
stated once here rather than left implicit -- meniscal tears, extrusion,
signal abnormality, joint effusion, and bone marrow lesions on the MRI
side; bone quality/density, rotational alignment, and mechanical axis on
the CT side. All of those need a radiologist's visual read of the source
images; none of them are derivable from a segmentation mask's geometry.
Knowing what an automated tool does not cover is itself relevant
information for whoever is deciding how much weight to put on its output.
"""
from .implant import SIZE_RANGE_MM
from .oa_score import NORMATIVE_MEAN_THICKNESS_MM, W_AGE, W_THICKNESS

# Meniscus thickness classification bounds. Same broad reference range
# oa_score.py cites (Bloecker et al., Cartilage 2013): healthy adult
# meniscal body thickness commonly falls in ~4-6mm, with thinning well
# below ~3mm associated with degenerative change. THIN/THICK here are
# intentionally a bit wider than that central range (2.5/6.0 instead of
# 3/6) to avoid flagging every minor deviation as "notable" -- these are
# illustrative cutoffs for this heuristic, not a clinically validated
# threshold.
THIN_THRESHOLD_MM = 2.5
THICK_THRESHOLD_MM = 6.0

# Reuse implant.py's real adult ML-width range (55-95mm) for both femur and
# tibia bone-geometry sanity notes, instead of maintaining a second,
# slightly different range here -- one citable range, one source of truth.
ADULT_FEMUR_ML_RANGE_MM = SIZE_RANGE_MM
ADULT_TIBIA_ML_RANGE_MM = SIZE_RANGE_MM

MRI_SCOPE_NOTE = (
    "This analysis measures meniscal thickness by region and reports bone "
    "geometry. It does not detect meniscal tears, extrusion, signal "
    "abnormality, joint effusion, or bone marrow lesions -- those require "
    "a radiologist's visual review of the source images."
)
CT_SCOPE_NOTE = (
    "This analysis measures bone mediolateral/anteroposterior geometry for "
    "implant size matching. It does not assess bone quality/density, "
    "rotational alignment, or mechanical axis -- a full pre-operative "
    "templating workflow would also evaluate those."
)

SEX_SIZING_NOTE = (
    "Patient sex is recorded as {sex}. Sex (along with height and weight) is "
    "a validated predictor of TKA implant size in real cohorts (Chen et al. "
    "2020, Bone Joint J: 94-97% size-prediction accuracy within a 5% "
    "tolerance across 8,100 cases) -- it is not used to adjust the "
    "measured-width ranking above, since the direct measurement is already "
    "the more informative input, but it's recorded here as relevant context."
)


def _classify_thickness(mean_mm: float) -> str:
    if mean_mm < THIN_THRESHOLD_MM:
        return "thin"
    if mean_mm > THICK_THRESHOLD_MM:
        return "thick"
    return "typical"


def _in_range_note(value_mm: float, range_mm: tuple, label: str) -> str:
    lo, hi = range_mm
    if lo <= value_mm <= hi:
        return f"{label} measures {value_mm:.1f}mm, within the typical adult range ({lo:.0f}-{hi:.0f}mm)."
    side = "below" if value_mm < lo else "above"
    return (f"{label} measures {value_mm:.1f}mm, {side} the typical adult range "
            f"({lo:.0f}-{hi:.0f}mm) -- values outside this range are more often seen "
            f"in smaller/larger-than-average frames than in pathology.")


def interpret_meniscus(meniscus: dict) -> list:
    findings = []
    for side in ("medial", "lateral"):
        for region in ("anterior", "middle", "posterior"):
            data = meniscus[side][region]
            if data["n_columns"] == 0:
                continue
            cls = _classify_thickness(data["mean_mm"])
            if cls == "typical":
                continue  # only surface what's notable, not every normal region
            findings.append({
                "region": f"{side} {region}",
                "classification": cls,
                "detail": (
                    f"{side.capitalize()} meniscus, {region} region: mean thickness "
                    f"{data['mean_mm']:.1f}mm is {cls} relative to the "
                    f"~{THIN_THRESHOLD_MM:.1f}-{THICK_THRESHOLD_MM:.1f}mm range used here."
                ),
            })
    return findings


def interpret_compartments(meniscus: dict) -> str:
    """
    Compares medial vs. lateral mean thickness (averaged across all 3
    regions per side). Medial-compartment-predominant thinning is the more
    common clinical OA pattern (varus-pattern knee OA affects the medial
    compartment more often than the lateral) -- this is a static, published
    clinical fact being surfaced as context, not a per-patient diagnostic
    claim, and it's computed entirely from measurements already in the
    result (no new imaging analysis).
    """
    def side_mean(side_data):
        values = [r["mean_mm"] for r in side_data.values() if r["n_columns"] > 0]
        return sum(values) / len(values) if values else None

    medial_mean = side_mean(meniscus["medial"])
    lateral_mean = side_mean(meniscus["lateral"])

    if medial_mean is None or lateral_mean is None:
        return "Medial/lateral compartment comparison unavailable (no valid measurements on one side)."

    diff = lateral_mean - medial_mean
    if abs(diff) < 0.3:
        return (f"Medial ({medial_mean:.1f}mm) and lateral ({lateral_mean:.1f}mm) compartments "
                f"are similarly thick -- no notable medial/lateral asymmetry.")
    thinner_side = "medial" if diff > 0 else "lateral"
    note = (f"Medial ({medial_mean:.1f}mm) vs. lateral ({lateral_mean:.1f}mm): the {thinner_side} "
            f"compartment is thinner.")
    if thinner_side == "medial":
        note += (" Medial-predominant thinning is the more commonly seen pattern in clinical knee "
                 "OA (varus-pattern OA affects the medial compartment more often than lateral).")
    return note


def interpret_oa_score(oa: dict, age_years: float) -> dict:
    thickness_mm = oa["overall_mean_meniscus_thickness_mm"]
    thickness_term = W_THICKNESS * (NORMATIVE_MEAN_THICKNESS_MM - thickness_mm)
    age_term = W_AGE * (age_years - 50.0) / 20.0

    dominant = "age" if abs(age_term) > abs(thickness_term) else "meniscus thickness"

    return {
        "age_years": age_years,
        "reference_age": 50.0,
        "thickness_mm": round(thickness_mm, 1),
        "reference_thickness_mm": NORMATIVE_MEAN_THICKNESS_MM,
        "thickness_contribution": round(thickness_term, 3),
        "age_contribution": round(age_term, 3),
        "dominant_factor": dominant,
        "explanation": (
            f"The heuristic score is driven by two factors: how far the measured mean "
            f"meniscus thickness ({thickness_mm:.1f}mm) sits below the "
            f"{NORMATIVE_MEAN_THICKNESS_MM:.1f}mm reference (contributing "
            f"{thickness_term:+.2f} to the underlying score), and how far the patient's "
            f"age ({age_years:.0f}) sits from the reference age of 50 (contributing "
            f"{age_term:+.2f}). For this case, {dominant} is the larger driver."
        ),
    }


def interpret_mri_result(result: dict) -> dict:
    findings = interpret_meniscus(result["meniscus"])
    oa_explanation = interpret_oa_score(result["oa"], result["age_years"])
    compartment_note = interpret_compartments(result["meniscus"])

    bone_notes = [
        _in_range_note(result["femur"]["ML_mm"], ADULT_FEMUR_ML_RANGE_MM, "Femur width (ML)"),
        _in_range_note(result["tibia"]["ML_mm"], ADULT_TIBIA_ML_RANGE_MM, "Tibia width (ML)"),
    ]

    if findings:
        headline = (
            f"{len(findings)} meniscus region(s) fall outside the typical thickness "
            f"range; see details below."
        )
    else:
        headline = "All measured meniscus regions fall within the typical thickness range."

    return {
        "headline": headline,
        "scope_note": MRI_SCOPE_NOTE,
        "meniscus_findings": findings,
        "compartment_comparison": compartment_note,
        "oa_score_explanation": oa_explanation,
        "bone_geometry_notes": bone_notes,
        "sex_note": SEX_SIZING_NOTE.format(sex=result["patient_sex"]) if result.get("patient_sex") else None,
    }


def interpret_ct_result(result: dict) -> dict:
    femur_ml = result["femur"]["ML_mm"]
    bone_notes = [_in_range_note(femur_ml, ADULT_FEMUR_ML_RANGE_MM, "Femur width (ML)")]

    best_femoral = result["implant"]["femoral"][0]
    femoral_note = (
        f"Femoral size {best_femoral['label']} ({best_femoral['size_ml_mm']:.0f}mm) is the "
        f"closest match to the measured {femur_ml:.1f}mm width, at a "
        f"{best_femoral['fit_score_pct']:.0f}% fit score (100% would mean an exact match "
        f"to the band's reference width)."
    )

    tibial_note = None
    if result.get("tibia") is not None and result["implant"].get("tibial"):
        tibia_ml = result["tibia"]["ML_mm"]
        bone_notes.append(_in_range_note(tibia_ml, ADULT_TIBIA_ML_RANGE_MM, "Tibia width (ML)"))
        best_tibial = result["implant"]["tibial"][0]
        tibial_note = (
            f"Tibial size {best_tibial['label']} ({best_tibial['size_ml_mm']:.0f}mm) is the "
            f"closest match to the measured {tibia_ml:.1f}mm width, at a "
            f"{best_tibial['fit_score_pct']:.0f}% fit score."
        )

    return {
        "headline": femoral_note,
        "scope_note": CT_SCOPE_NOTE,
        "femoral_sizing_explanation": femoral_note,
        "tibial_sizing_explanation": tibial_note,
        "bone_geometry_notes": bone_notes,
        "sex_note": SEX_SIZING_NOTE.format(sex=result["patient_sex"]) if result.get("patient_sex") else None,
    }
