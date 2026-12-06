import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# T6 (Continuous transition)

Formalizes statement **T6** of Section 2.11 of
`Project/Proposal/STAT546_Project_Proposal.tex`:

> The `m²` coefficient `(1-s)/2 - s w/(2 ln 2)` of the semiclassical energy is positive for
> `s < s*` and negative for `s > s*`, with `s* = 1/(1 + w/ln 2)`, and at `s*` the `m⁴` coefficient
> `(1-s)/8 - s w/(12 ln 2)` equals `s* w/(24 ln 2) > 0`. Global form, a stretch goal: `sinh u/u` is
> strictly increasing for `u > 0`, so by Section 2.3 the minimum is unique and leaves `m = 0`
> continuously.

With `w > 0`:

* `s* = 1/(1 + w/log 2)` is `sStar w`,
* `a(s) = (1-s)/2 - s·w/(2 log 2)` is `m2Coeff w s`,
* `b(s) = (1-s)/8 - s·w/(12 log 2)` is `m4Coeff w s`.

The sign statements hold for every real `s`, not only `s ∈ [0,1]`.

For the global form this file proves the two analytic facts the argument of Section 2.3 uses:
`sinh u / u` is strictly increasing on `u > 0`, and `sinh u / u > 1` for `u > 0`. The step from
these facts to the energy landscape (uniqueness of the minimizer, `m*(s) = tanh u*`) is not
formalized here.
-/

namespace MulticanonicalQAOA

/-- The critical field `s* = 1/(1 + w/log 2)`. -/
noncomputable def sStar (w : ℝ) : ℝ := 1 / (1 + w / Real.log 2)

/-- The `m²` coefficient `a(s) = (1-s)/2 - s·w/(2 log 2)`. -/
noncomputable def m2Coeff (w s : ℝ) : ℝ := (1 - s) / 2 - s * w / (2 * Real.log 2)

/-- The `m⁴` coefficient `b(s) = (1-s)/8 - s·w/(12 log 2)`. -/
noncomputable def m4Coeff (w s : ℝ) : ℝ := (1 - s) / 8 - s * w / (12 * Real.log 2)

variable {w : ℝ}

theorem one_add_div_log_two_pos (hw : 0 < w) : 0 < 1 + w / Real.log 2 :=
  add_pos one_pos (div_pos hw (Real.log_pos one_lt_two))

/-- `a(s) = (1 - s (1 + w/log 2))/2`. -/
theorem m2Coeff_eq (w s : ℝ) : m2Coeff w s = (1 - s * (1 + w / Real.log 2)) / 2 := by
  unfold m2Coeff
  ring

theorem sStar_mul (hw : 0 < w) : sStar w * (1 + w / Real.log 2) = 1 :=
  one_div_mul_cancel (one_add_div_log_two_pos hw).ne'

theorem sStar_pos (hw : 0 < w) : 0 < sStar w :=
  one_div_pos.mpr (one_add_div_log_two_pos hw)

theorem sStar_lt_one (hw : 0 < w) : sStar w < 1 := by
  rw [sStar, div_lt_one (one_add_div_log_two_pos hw)]
  linarith [div_pos hw (Real.log_pos one_lt_two)]

/-- **T6, first part.** `a(s) > 0` for `s < s*`. -/
theorem m2Coeff_pos (hw : 0 < w) {s : ℝ} (hs : s < sStar w) : 0 < m2Coeff w s := by
  rw [sStar, lt_div_iff₀ (one_add_div_log_two_pos hw)] at hs
  rw [m2Coeff_eq]
  linarith

/-- **T6, first part.** `a(s) < 0` for `s > s*`. -/
theorem m2Coeff_neg (hw : 0 < w) {s : ℝ} (hs : sStar w < s) : m2Coeff w s < 0 := by
  rw [sStar, div_lt_iff₀ (one_add_div_log_two_pos hw)] at hs
  rw [m2Coeff_eq]
  linarith

/-- `a(s*) = 0`. -/
theorem m2Coeff_sStar (hw : 0 < w) : m2Coeff w (sStar w) = 0 := by
  rw [m2Coeff_eq, sStar_mul hw]
  norm_num

/-- The sign of `a` in one statement: `0 < a(s) ↔ s < s*`. -/
theorem m2Coeff_pos_iff (hw : 0 < w) {s : ℝ} : 0 < m2Coeff w s ↔ s < sStar w := by
  refine ⟨fun h ↦ ?_, m2Coeff_pos hw⟩
  by_contra hs
  rcases (not_lt.mp hs).lt_or_eq with hs | hs
  · exact lt_asymm h (m2Coeff_neg hw hs)
  · rw [← hs, m2Coeff_sStar hw] at h
    exact lt_irrefl 0 h

/-- **T6, second part.** `b(s*) = s*·w/(24 log 2)`. -/
theorem m4Coeff_sStar (hw : 0 < w) : m4Coeff w (sStar w) = sStar w * w / (24 * Real.log 2) := by
  have key : 1 - sStar w = sStar w * w / Real.log 2 := by
    linear_combination (-1 : ℝ) * sStar_mul hw
  rw [m4Coeff, key]
  ring

/-- **T6, second part.** `b(s*) > 0`. -/
theorem m4Coeff_sStar_pos (hw : 0 < w) : 0 < m4Coeff w (sStar w) := by
  rw [m4Coeff_sStar hw]
  exact div_pos (mul_pos (sStar_pos hw) hw) (mul_pos (by norm_num) (Real.log_pos one_lt_two))

/-- **T6** (algebraic part), all statements in one. -/
theorem T6_transition (hw : 0 < w) :
    (∀ s : ℝ, s < sStar w → 0 < m2Coeff w s) ∧
    (∀ s : ℝ, sStar w < s → m2Coeff w s < 0) ∧
    m4Coeff w (sStar w) = sStar w * w / (24 * Real.log 2) ∧
    0 < m4Coeff w (sStar w) :=
  ⟨fun _ hs ↦ m2Coeff_pos hw hs, fun _ hs ↦ m2Coeff_neg hw hs, m4Coeff_sStar hw,
    m4Coeff_sStar_pos hw⟩

/-! ### Global form (stretch goal): `sinh u / u` -/

/-- `sinh` is strictly convex on `[0, ∞)`, since its second derivative `sinh` is positive on
`(0, ∞)`. -/
theorem strictConvexOn_sinh : StrictConvexOn ℝ (Set.Ici 0) Real.sinh := by
  refine strictConvexOn_of_deriv2_pos (convex_Ici 0) Real.continuous_sinh.continuousOn ?_
  intro x hx
  rw [interior_Ici, Set.mem_Ioi] at hx
  rw [Function.iterate_succ_apply, Function.iterate_one, Real.deriv_sinh, Real.deriv_cosh]
  exact Real.sinh_pos_iff.mpr hx

/-- **T6, global form.** `sinh u / u` is strictly increasing for `u > 0`: it is the slope of the
strictly convex `sinh` from the origin. -/
theorem sinh_div_self_strictMonoOn :
    StrictMonoOn (fun u : ℝ ↦ Real.sinh u / u) (Set.Ioi 0) := by
  intro x hx y hy hxy
  rw [Set.mem_Ioi] at hx hy
  have h := strictConvexOn_sinh.secant_strict_mono (a := 0) (Set.mem_Ici.mpr le_rfl)
    (Set.mem_Ici.mpr hx.le) (Set.mem_Ici.mpr hy.le) hx.ne' hy.ne' hxy
  simpa only [Real.sinh_zero, sub_zero] using h

/-- **T6, global form.** `sinh u / u > 1` for `u > 0`. -/
theorem one_lt_sinh_div_self {u : ℝ} (hu : 0 < u) : 1 < Real.sinh u / u :=
  (one_lt_div hu).mpr (Real.self_lt_sinh_iff.mpr hu)

end MulticanonicalQAOA
