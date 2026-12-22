/-!
Formal verification of experiment-matrix bookkeeping (Lean 4, core only).
Metrics are integers (accuracy in basis points, speed ms, cost MB)
so proofs need no Mathlib. Empirical numbers are measurements; what
is proved is that reporting/selection logic is sound:
1. accuracy ratio bounds, 2. fusion weights convex,
3. Pareto dominance irreflexive + transitive (selection cannot cycle).
-/

structure Cell where
  accuracyBp : Int  -- LOAO accuracy, basis points (10000 = 100%)
  speedMs    : Int  -- ms per frame, lower better
  costMb     : Int  -- model size MB, lower better
deriving Repr

theorem accuracy_bp_le (correct total : Nat) (h : correct ≤ total) :
    correct * 10000 / total ≤ 10000 := by
  by_cases ht : total = 0
  · simp [ht]
  · apply Nat.div_le_of_le_mul
    have : correct * 10000 ≤ total * 10000 := Nat.mul_le_mul_right 10000 h
    omega

theorem fusion_weights_sum (w : Int) : w + (10000 - w) = 10000 := by omega

theorem fusion_weight_nonneg (w : Int) (h1 : w ≤ 10000) :
    0 ≤ 10000 - w := by omega

def Dominates (a b : Cell) : Prop :=
  b.accuracyBp ≤ a.accuracyBp ∧ a.speedMs ≤ b.speedMs ∧ a.costMb ≤ b.costMb ∧
  (b.accuracyBp < a.accuracyBp ∨ a.speedMs < b.speedMs ∨ a.costMb < b.costMb)

theorem dominates_irrefl (a : Cell) : ¬ Dominates a a := by
  intro h
  rcases h.2.2.2 with h' | h' | h' <;> omega

theorem dominates_trans {a b c : Cell} (hab : Dominates a b) (hbc : Dominates b c) :
    Dominates a c := by
  obtain ⟨h1, h2, h3, h4⟩ := hab
  obtain ⟨g1, g2, g3, g4⟩ := hbc
  refine ⟨by omega, by omega, by omega, ?_⟩
  rcases h4 with h | h | h
  · exact Or.inl (by omega)
  · exact Or.inr (Or.inl (by omega))
  · exact Or.inr (Or.inr (by omega))

/-- 80% target in basis points. -/
def MeetsTarget (a : Cell) : Prop := 8000 ≤ a.accuracyBp

/-- Current best cell (fusion 72.5%) does not yet meet target: the
    gap is a theorem about reported numbers, not an opinion. -/
example : ¬ MeetsTarget ⟨7250, 322, 17⟩ := by
  unfold MeetsTarget; decide
