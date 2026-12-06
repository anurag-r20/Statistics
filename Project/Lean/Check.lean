import MulticanonicalQAOA

/-! Axiom check for the main theorems. Run with `lake env lean Check.lean` after `lake build`. -/

-- T2 (Transform)
#print axioms MulticanonicalQAOA.T2_transform
#print axioms MulticanonicalQAOA.transform_mem_Icc
#print axioms MulticanonicalQAOA.transform_lt_transform
#print axioms MulticanonicalQAOA.isMinOn_transform_iff
#print axioms MulticanonicalQAOA.transform_minimizers_eq
#print axioms MulticanonicalQAOA.transform_comp_strictMono

-- T6 (Continuous transition)
#print axioms MulticanonicalQAOA.T6_transition
#print axioms MulticanonicalQAOA.m2Coeff_pos
#print axioms MulticanonicalQAOA.m2Coeff_neg
#print axioms MulticanonicalQAOA.m4Coeff_sStar
#print axioms MulticanonicalQAOA.m4Coeff_sStar_pos

-- T6 global form (stretch)
#print axioms MulticanonicalQAOA.sinh_div_self_strictMonoOn
#print axioms MulticanonicalQAOA.one_lt_sinh_div_self
