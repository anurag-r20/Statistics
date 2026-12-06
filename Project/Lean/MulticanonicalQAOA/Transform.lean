import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# T2 (Transform)

Formalizes statement **T2** of Section 2.11 of
`Project/Proposal/STAT546_Project_Proposal.tex`:

> For `α > 0`, `f_α ∈ [0,1]`; `C(x) < C(y)` implies `f_α(x) < f_α(y)`, so `f_α` and `C` have the
> same minimizers; and `f_α` computed from `φ ∘ C` equals `f_α` computed from `C` for every
> strictly increasing `φ`.

The feasible set `F` is a `Finset ι` with `2 ≤ #F`, and the cost is `C : ι → ℝ`. With the
proposal's notation,

* `G(E) = #{y ∈ F : C y ≤ E}` is `cumCount F C E`,
* `v(x) = log G(C x) / log |F|` is `logRank F C x`,
* `f_α(x) = 1 − (1 − v(x))^α` (real power, `Real.rpow`) is `transform F C α x`.

Part (a) is proved for every `x : ι`, not only `x ∈ F`: for `x ∉ F` the count can be `0`, and
Lean's convention `log 0 = 0` keeps `v x` in `[0,1]`. Parts (b) and the minimizer corollary need
`x, y ∈ F`. Part (c) needs no hypothesis on `F` or `α`.
-/

namespace MulticanonicalQAOA

open Finset

variable {ι : Type*}

/-- The cumulative count `G(E) = #{y ∈ F : C y ≤ E}`. -/
noncomputable def cumCount (F : Finset ι) (C : ι → ℝ) (E : ℝ) : ℕ :=
  #{y ∈ F | C y ≤ E}

/-- The normalized log-rank `v(x) = log G(C x) / log |F|`. -/
noncomputable def logRank (F : Finset ι) (C : ι → ℝ) (x : ι) : ℝ :=
  Real.log (cumCount F C (C x)) / Real.log #F

/-- The cost transform `f_α(x) = 1 − (1 − v(x))^α`, with a real exponent (`Real.rpow`). -/
noncomputable def transform (F : Finset ι) (C : ι → ℝ) (α : ℝ) (x : ι) : ℝ :=
  1 - (1 - logRank F C x) ^ α

variable {F : Finset ι} {C : ι → ℝ} {α : ℝ}

/-! ### Facts about the count `G` -/

theorem cumCount_le_card (E : ℝ) : cumCount F C E ≤ #F :=
  card_filter_le _ _

/-- `x` is counted in `G(C x)`, so `G(C x) ≥ 1` for `x ∈ F`. -/
theorem cumCount_pos {x : ι} (hx : x ∈ F) : 0 < cumCount F C (C x) :=
  card_pos.mpr ⟨x, mem_filter.mpr ⟨hx, le_rfl⟩⟩

/-- `C x < C y` with `y ∈ F` gives `G(C x) < G(C y)`: everything counted on the left is counted
on the right, and `y` is counted on the right but not on the left. -/
theorem cumCount_lt_cumCount {x y : ι} (hy : y ∈ F) (h : C x < C y) :
    cumCount F C (C x) < cumCount F C (C y) := by
  apply card_lt_card
  have hsub : {z ∈ F | C z ≤ C x} ⊆ {z ∈ F | C z ≤ C y} := by
    intro z hz
    rw [mem_filter] at hz ⊢
    exact ⟨hz.1, hz.2.trans h.le⟩
  rw [ssubset_iff_of_subset hsub]
  exact ⟨y, mem_filter.mpr ⟨hy, le_rfl⟩, fun hy' ↦ not_le.mpr h (mem_filter.mp hy').2⟩

/-- `G` only sees `C` through the order: a strictly increasing `φ` leaves it unchanged. -/
theorem cumCount_comp_strictMono {φ : ℝ → ℝ} (hφ : StrictMono φ) (x : ι) :
    cumCount F (φ ∘ C) ((φ ∘ C) x) = cumCount F C (C x) := by
  unfold cumCount
  congr 1
  exact filter_congr fun z _ ↦ hφ.le_iff_le

/-! ### Facts about the log-rank `v` -/

theorem log_card_pos (hF : 2 ≤ #F) : 0 < Real.log #F :=
  Real.log_pos (by exact_mod_cast (show 1 < #F by omega))

theorem logRank_nonneg (x : ι) : 0 ≤ logRank F C x :=
  div_nonneg (Real.log_natCast_nonneg _) (Real.log_natCast_nonneg _)

theorem logRank_le_one (hF : 2 ≤ #F) (x : ι) : logRank F C x ≤ 1 := by
  have hpos := log_card_pos hF
  rw [logRank, div_le_one hpos]
  rcases Nat.eq_zero_or_pos (cumCount F C (C x)) with h | h
  · rw [h, Nat.cast_zero, Real.log_zero]
    exact hpos.le
  · exact Real.log_le_log (by exact_mod_cast h) (by exact_mod_cast cumCount_le_card _)

theorem logRank_lt_logRank (hF : 2 ≤ #F) {x y : ι} (hx : x ∈ F) (hy : y ∈ F) (h : C x < C y) :
    logRank F C x < logRank F C y := by
  rw [logRank, logRank, div_lt_div_iff_of_pos_right (log_card_pos hF)]
  exact Real.log_lt_log (by exact_mod_cast cumCount_pos hx)
    (by exact_mod_cast cumCount_lt_cumCount hy h)

/-! ### T2 -/

/-- **T2 (a).** `0 ≤ f_α(x) ≤ 1`. -/
theorem transform_mem_Icc (hF : 2 ≤ #F) (hα : 0 < α) (x : ι) :
    0 ≤ transform F C α x ∧ transform F C α x ≤ 1 := by
  have h0 := logRank_nonneg (F := F) (C := C) x
  have h1 := logRank_le_one (C := C) hF x
  have hb0 : 0 ≤ 1 - logRank F C x := by linarith
  have hb1 : 1 - logRank F C x ≤ 1 := by linarith
  refine ⟨?_, ?_⟩
  · rw [transform, sub_nonneg]
    exact Real.rpow_le_one hb0 hb1 hα.le
  · rw [transform, sub_le_self_iff]
    exact Real.rpow_nonneg hb0 _

/-- **T2 (b).** `C x < C y` implies `f_α(x) < f_α(y)`. -/
theorem transform_lt_transform (hF : 2 ≤ #F) (hα : 0 < α) {x y : ι} (hx : x ∈ F) (hy : y ∈ F)
    (h : C x < C y) : transform F C α x < transform F C α y := by
  have hv := logRank_lt_logRank hF hx hy h
  have h1 := logRank_le_one (C := C) hF y
  have key : (1 - logRank F C y) ^ α < (1 - logRank F C x) ^ α :=
    Real.rpow_lt_rpow (by linarith) (by linarith) hα
  rw [transform, transform]
  linarith

/-- `f_α(x)` depends on `x` only through `C x`. -/
theorem transform_congr {x y : ι} (h : C x = C y) : transform F C α x = transform F C α y := by
  rw [transform, transform, logRank, logRank, h]

/-- The weak form of T2 (b): `C x ≤ C y` implies `f_α(x) ≤ f_α(y)`. -/
theorem transform_le_transform (hF : 2 ≤ #F) (hα : 0 < α) {x y : ι} (hx : x ∈ F) (hy : y ∈ F)
    (h : C x ≤ C y) : transform F C α x ≤ transform F C α y := by
  rcases h.lt_or_eq with h | h
  · exact (transform_lt_transform hF hα hx hy h).le
  · exact (transform_congr h).le

/-- **T2 (b), corollary.** For `x ∈ F`, `x` minimizes `f_α` over `F` iff it minimizes `C`
over `F`. -/
theorem isMinOn_transform_iff (hF : 2 ≤ #F) (hα : 0 < α) {x : ι} (hx : x ∈ F) :
    IsMinOn (transform F C α) F x ↔ IsMinOn C F x := by
  simp only [isMinOn_iff, mem_coe]
  constructor
  · intro h y hy
    by_contra hlt
    exact not_le.mpr (transform_lt_transform hF hα hy hx (not_le.mp hlt)) (h y hy)
  · intro h y hy
    exact transform_le_transform hF hα hx hy (h y hy)

/-- **T2 (b), corollary, set form.** `f_α` and `C` have the same set of minimizers over `F`. -/
theorem transform_minimizers_eq (hF : 2 ≤ #F) (hα : 0 < α) :
    {x ∈ (F : Set ι) | IsMinOn (transform F C α) F x} = {x ∈ (F : Set ι) | IsMinOn C F x} := by
  ext x
  simp only [Set.mem_ofPred_eq, mem_coe]
  exact ⟨fun ⟨hx, h⟩ ↦ ⟨hx, (isMinOn_transform_iff hF hα hx).mp h⟩,
    fun ⟨hx, h⟩ ↦ ⟨hx, (isMinOn_transform_iff hF hα hx).mpr h⟩⟩

/-- **T2 (c).** For every strictly increasing `φ : ℝ → ℝ`, `f_α` computed from `φ ∘ C` equals
`f_α` computed from `C`, pointwise. -/
theorem transform_comp_strictMono {φ : ℝ → ℝ} (hφ : StrictMono φ) (α : ℝ) (x : ι) :
    transform F (φ ∘ C) α x = transform F C α x := by
  rw [transform, transform, logRank, logRank, cumCount_comp_strictMono hφ]

/-- **T2**, all parts in one statement. -/
theorem T2_transform (hF : 2 ≤ #F) (hα : 0 < α) :
    (∀ x, 0 ≤ transform F C α x ∧ transform F C α x ≤ 1) ∧
    (∀ x ∈ F, ∀ y ∈ F, C x < C y → transform F C α x < transform F C α y) ∧
    (∀ x ∈ F, IsMinOn (transform F C α) F x ↔ IsMinOn C F x) ∧
    (∀ φ : ℝ → ℝ, StrictMono φ → ∀ x, transform F (φ ∘ C) α x = transform F C α x) :=
  ⟨transform_mem_Icc hF hα,
    fun _ hx _ hy h ↦ transform_lt_transform hF hα hx hy h,
    fun _ hx ↦ isMinOn_transform_iff hF hα hx,
    fun _ hφ x ↦ transform_comp_strictMono hφ α x⟩

end MulticanonicalQAOA
