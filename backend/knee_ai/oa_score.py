"""
Osteoarthritis-risk-style heuristic (Step 5).

This is NOT a diagnostic model. It is a simple, monotonic heuristic meant to
turn a meniscus thickness measurement and a patient's age into a single
illustrative score for this research prototype.

Why a hand-picked sigmoid heuristic instead of an established clinical
score or a trained classifier:
  - Kellgren-Lawrence (KL) grading, the standard clinical OA severity
    score, is read from a weight-bearing X-ray (joint space narrowing,
    osteophytes) by a radiologist -- it is not derivable from an MRI
    meniscus thickness measurement at all, so it isn't an alternative this
    pipeline could compute even if it wanted to.
  - A trained classifier (e.g. logistic regression or a small model fit to
    thickness+age -> confirmed-OA-diagnosis) would need a labeled outcome
    dataset to fit and validate against, which this project doesn't have
    access to. A hand-picked heuristic is honest about being unvalidated;
    a trained-but-unvalidated model would look more authoritative than it
    actually is, which is worse for a research prototype, not better.
  - The heuristic's two inputs (age, meniscus thickness) and its
    monotonicity are fully inspectable and testable (see the __main__
    check below) -- a property this module leans on specifically because
    it can't claim clinical validity, so at minimum it should be
    transparent about exactly how it behaves.

Reference range: quantitative MRI studies of meniscus morphology in healthy
adults commonly report average meniscal body thickness in roughly the
4-6mm range, with meniscal thinning (well below ~3mm) frequently observed
alongside degenerative/osteoarthritic change (see e.g. Bloecker et al.,
Cartilage 2013, "Size and position of the healthy meniscus and its
correlation with sex, height, weight, and bone area"). NORMATIVE_MEAN_THICKNESS_MM
below is a single representative value drawn from that broad published range
for this heuristic -- it is not a clinically validated cutoff, and the exact
number varies across studies, meniscus region, and measurement method.
"""
import numpy as np

NORMATIVE_MEAN_THICKNESS_MM = 4.5

# Heuristic weights (hand-picked, not fit to any dataset). W_THICKNESS scales
# how much a millimeter of thinning below (or thickening above) the
# normative mean shifts the logit; W_AGE scales how much each 20-year step
# above/below age 50 shifts it.
W_THICKNESS = 0.7
W_AGE = 1.2


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def oa_probability(patient_thickness_mm: float, age_years: float) -> float:
    """
    Heuristic OA-risk-style score in [0, 1]. Strictly monotonic: a thinner
    meniscus (lower patient_thickness_mm) or an older patient (higher
    age_years) can only ever increase the score, never decrease it.
    """
    logit = (
        W_THICKNESS * (NORMATIVE_MEAN_THICKNESS_MM - patient_thickness_mm)
        + W_AGE * (age_years - 50.0) / 20.0
    )
    return float(sigmoid(logit))


if __name__ == "__main__":
    # Monotonicity check: for a fixed age, decreasing thickness must never
    # decrease the score; for a fixed thickness, increasing age must never
    # decrease the score.
    thicknesses = np.linspace(1.0, 8.0, 30)
    ages = np.linspace(20.0, 90.0, 30)

    for age in ages:
        scores = [oa_probability(t, age) for t in thicknesses]
        # thicknesses is ascending, so scores must be non-increasing
        assert all(a >= b - 1e-12 for a, b in zip(scores, scores[1:])), \
            f"thickness monotonicity violated at age={age}"

    for t in thicknesses:
        scores = [oa_probability(t, age) for age in ages]
        # ages is ascending, so scores must be non-decreasing
        assert all(a <= b + 1e-12 for a, b in zip(scores, scores[1:])), \
            f"age monotonicity violated at thickness={t}"

    print("monotonicity checks passed")
    print("example: thin meniscus (2mm), age 70:", oa_probability(2.0, 70))
    print("example: normal meniscus (5mm), age 30:", oa_probability(5.0, 30))
