"""
Implant size matching (Step 6 / CT-TKA addendum).

This is a simplified, illustrative sizing table for a research prototype --
NOT a substitute for an actual pre-operative templating workflow. It is
explicitly NOT any single vendor's proprietary chart (real systems like
Zimmer Persona/NexGen, Stryker Triathlon, DePuy Attune each publish their
own numbers, which aren't reproduced here).

Why 10 graduated sizes instead of a coarse few bands (this replaces an
earlier 3-band femoral / 4-band tibial table): Refai et al. 2020 (J Clin
Orthop Trauma, PMID 32189945) found that TKA systems offering more femoral
size options with smaller increments between them measurably reduce
anterior femoral notching, and explicitly recommend "as many size options
as possible with lesser increments" -- finer granularity is a real,
citable clinical improvement, not an arbitrary aesthetic choice. Both
tables below span the ~55-95mm range consistent with real adult
epicondylar/tibial-plateau mediolateral width (matches everything measured
in this project across MRI and CT test cases: 70-92mm) in 10 evenly-spaced
steps (~4.4mm apart), closer to real systems' fine-grained sizing than the
old 8-10mm-apart bands were.

Sizes are numbered 1 (smallest) to 10 (largest) for both femoral and
tibial tables rather than lettered (S/M/L) -- the finer the granularity,
the less a small/medium/large style label communicates, and consistent
numbering across femoral and tibial avoids implying a false equivalence
between e.g. "L" femoral and "L" tibial when they're independent tables.

Patient sex is a validated predictor of implant size (Chen et al. 2020,
Bone Joint J, PMID 32475285: sex + height + weight predict TKA size with
94-97% accuracy within a 5% tolerance across 8,100 real cases) but is
surfaced as context in interpretation.py rather than folded into the
ranking math here -- this module only knows the patient's measured width,
which is already the direct, more-informative input; sex is documentary
context for why a result might sit where it does, not a second input the
distance-based ranking needs.
"""
from dataclasses import dataclass

# Real adult epicondylar/tibial-plateau ML width range, consistent with
# every measurement gathered in this project (MRI: 70-78mm; CT: 85-92mm).
SIZE_RANGE_MM = (55.0, 95.0)
NUM_SIZES = 10


def _build_size_table(lo_mm: float, hi_mm: float, n_sizes: int) -> list:
    step = (hi_mm - lo_mm) / (n_sizes - 1)
    return [{"label": str(i + 1), "ml_mm": lo_mm + i * step} for i in range(n_sizes)]


FEMORAL_SIZES = _build_size_table(*SIZE_RANGE_MM, NUM_SIZES)
TIBIAL_SIZES = _build_size_table(*SIZE_RANGE_MM, NUM_SIZES)

# Distance (mm) beyond which a size band is considered a 0% fit.
#
# Set to exactly one size-table step (~4.44mm here, i.e. (95-55)/9), not a
# flat number chosen independently of the table: this used to be a fixed
# 15.0mm, left over from when the table was 3-4 coarse bands ~8-10mm apart
# (a stray dev artifact of that era is still visible in
# dev_checks/results_ct_resp.json, showing old "S"/"M"/"L" labels). 15mm
# against bands now spaced ~4.4mm apart meant a patient's measurement
# would often score non-zero against 3+ neighboring bands simultaneously,
# which mutes the entire point of moving to finer 10-size granularity (see
# the module docstring's Refai et al. 2020 citation) -- the score should
# distinguish "this is the closest band" from "this is one step off",
# and tying the tolerance to the table's own step size does that
# regardless of how many sizes the table has, rather than needing to be
# re-tuned by hand if NUM_SIZES or SIZE_RANGE_MM ever change.
FIT_TOLERANCE_MM = (SIZE_RANGE_MM[1] - SIZE_RANGE_MM[0]) / (NUM_SIZES - 1)


@dataclass(frozen=True)
class ImplantFit:
    label: str
    size_ml_mm: float
    fit_score_pct: float


def _fit_score(patient_ml_mm: float, size_ml_mm: float, tolerance_mm: float = FIT_TOLERANCE_MM) -> float:
    diff = abs(patient_ml_mm - size_ml_mm)
    return max(0.0, 1.0 - diff / tolerance_mm) * 100.0


def rank_sizes(patient_ml_mm: float, size_table: list) -> list:
    """Ranks a size table by distance-based fit score, best match first."""
    fits = [
        ImplantFit(label=s["label"], size_ml_mm=s["ml_mm"],
                   fit_score_pct=_fit_score(patient_ml_mm, s["ml_mm"]))
        for s in size_table
    ]
    return sorted(fits, key=lambda f: f.fit_score_pct, reverse=True)


def match_femoral(patient_ml_mm: float) -> list:
    return rank_sizes(patient_ml_mm, FEMORAL_SIZES)


def match_tibial(patient_ml_mm: float) -> list:
    return rank_sizes(patient_ml_mm, TIBIAL_SIZES)


if __name__ == "__main__":
    print("femoral sizes:", [(s["label"], round(s["ml_mm"], 1)) for s in FEMORAL_SIZES])

    # Real measurements gathered across this project's test cases.
    test_cases = {
        "MRI femur (bundled test case)": 78.4058614363105,
        "MRI tibia (bundled test case)": 70.40526333056454,
        "CT femur (leg CT, distal-cropped)": 89.84370613098145,
    }
    for name, ml_mm in test_cases.items():
        ranking = match_femoral(ml_mm)
        best = ranking[0]
        print(f"{name}: {ml_mm:.1f}mm -> size {best.label} ({best.size_ml_mm:.1f}mm), "
              f"{best.fit_score_pct:.0f}% fit")
        assert abs(best.size_ml_mm - ml_mm) <= (SIZE_RANGE_MM[1] - SIZE_RANGE_MM[0]) / (NUM_SIZES - 1) / 2 + 1e-6, \
            "ranking should pick the numerically closest band"
    print("ranking checks passed")
