-- SPDX-License-Identifier: MIT OR Apache-2.0
import KvScope.Model

/-!
# What the classifier guarantees

For a request whose blocks are `bs`, `classifyBlocks h s r none bs` gives
one outcome per block. Proved here, for every history and every request:

* `classifyBlocks_length`: exactly one outcome per block, so each computed
  block has exactly one cause.
* `conservation`: hit tokens plus computed tokens of all five causes equal
  the prompt's length (blocks × block size + tail).
* `hits_are_prefix`: no hit comes after a computed block.
* `toolPause_sound` and `userWait_sound`: a `toolPause` (or `userWait`)
  outcome means some block of the request was evicted, by an event in the
  history, from a replica that held it, while that session was in a tool
  call (or waiting on its user). `userWait` was added after research on
  public agent traces; both follow from one theorem, `pause_sound`.
-/

namespace KvScope

/-! ## One outcome per block -/

theorem classifyBlocks_length (h : List Event) (s r : Nat) :
    ∀ (fm : Option Cause) (bs : List Nat), (classifyBlocks h s r fm bs).length = bs.length
  | none, [] => by simp [classifyBlocks]
  | some _, [] => by simp [classifyBlocks]
  | none, b :: bs => by
    simp only [classifyBlocks]
    split <;> simp [classifyBlocks_length h s r _ bs]
  | some fm, b :: bs => by
    simp [classifyBlocks, classifyBlocks_length h s r (some fm) bs]

/-! ## Conservation -/

theorem count_partition : ∀ l : List (Option Cause),
    hitCount l + (causeCount l .cold + causeCount l .wrongReplica
      + causeCount l .toolPause + causeCount l .userWait + causeCount l .capacity) = l.length
  | [] => by simp [hitCount, causeCount]
  | x :: t => by
    have ih := count_partition t
    simp only [hitCount, causeCount] at ih ⊢
    cases x with
    | none => simp [List.countP_cons] <;> omega
    | some c => cases c <;> simp [List.countP_cons] <;> omega

theorem conservation (out : List (Option Cause)) (bsz tail : Nat) :
    (report out bsz tail).hits
      + ((report out bsz tail).computed .cold + (report out bsz tail).computed .wrongReplica
        + (report out bsz tail).computed .toolPause + (report out bsz tail).computed .userWait
        + (report out bsz tail).computed .capacity)
      = out.length * bsz + tail := by
  have hc := count_partition out
  simp only [report]
  rw [← hc]
  simp only [Nat.add_mul]
  simp
  omega

/-- Conservation for a whole request: tokens in the report = tokens in the prompt. -/
theorem request_conservation (h : List Event) (s r : Nat) (bs : List Nat) (bsz tail : Nat) :
    let rep := report (classifyBlocks h s r none bs) bsz tail
    rep.hits + (rep.computed .cold + rep.computed .wrongReplica
      + rep.computed .toolPause + rep.computed .userWait + rep.computed .capacity)
      = bs.length * bsz + tail := by
  intro rep
  have := conservation (classifyBlocks h s r none bs) bsz tail
  rw [classifyBlocks_length] at this
  exact this

/-! ## Hits form a prefix -/

/-- Some hits, then only computed blocks. -/
def PrefixShape : List (Option Cause) → Prop
  | [] => True
  | none :: t => PrefixShape t
  | some _ :: t => ∀ x ∈ t, x.isSome = true

theorem after_miss_all_computed (h : List Event) (s r : Nat) (fm : Cause) :
    ∀ bs : List Nat, ∀ x ∈ classifyBlocks h s r (some fm) bs, x.isSome = true
  | [] => by simp [classifyBlocks]
  | b :: bs => by
    have ih := after_miss_all_computed h s r fm bs
    simp only [classifyBlocks, List.mem_cons, forall_eq_or_imp, Option.isSome_some, true_and]
    exact ih

theorem hits_are_prefix (h : List Event) (s r : Nat) :
    ∀ bs : List Nat, PrefixShape (classifyBlocks h s r none bs)
  | [] => by simp [classifyBlocks, PrefixShape]
  | b :: bs => by
    simp only [classifyBlocks]
    split
    · simp only [PrefixShape]
      exact hits_are_prefix h s r bs
    · simp only [PrefixShape]
      exact after_miss_all_computed h s r _ bs

/-! ## tool_pause is sound -/

theorem foldl_pick_some (p : Nat → Bool) :
    ∀ (l : List Nat) (init : Option Nat) (j : Nat),
      l.foldl (fun acc i => if p i then some i else acc) init = some j →
      init = some j ∨ (j ∈ l ∧ p j = true)
  | [], init, j, hf => Or.inl (by simpa using hf)
  | i :: l, init, j, hf => by
    simp only [List.foldl_cons] at hf
    rcases foldl_pick_some p l _ j hf with h1 | h1
    · by_cases hp : p i = true
      · simp only [hp, if_true, Option.some.injEq] at h1
        subst h1
        exact Or.inr ⟨by simp, hp⟩
      · simp only [hp] at h1
        exact Or.inl (by simpa using h1)
    · exact Or.inr ⟨by simp [h1.1], h1.2⟩

theorem lastRemoval_spec {h : List Event} {b j : Nat} (hj : lastRemoval h b = some j) :
    j < h.length ∧ removalAt h j b = true := by
  unfold lastRemoval at hj
  rcases foldl_pick_some _ _ none j hj with h1 | h1
  · cases h1
  · exact ⟨List.mem_range.mp h1.1, h1.2⟩

/-- The evidence a pause cause stands on: event `j` evicted `b` from a
replica holding it, while session `s` was in a pause of kind `k`. -/
def PauseEviction (h : List Event) (s b : Nat) (k : PauseKind) : Prop :=
  ∃ j, j < h.length ∧ removalAt h j b = true ∧ pauseState (h.take j) s = some k

theorem missCause_pause {h : List Event} {s r b : Nat} {k : PauseKind}
    (hc : missCause h s r b = k.cause) : PauseEviction h s b k := by
  unfold missCause at hc
  split at hc
  · cases k <;> simp [PauseKind.cause] at hc
  · split at hc
    · cases k <;> simp [PauseKind.cause] at hc
    · cases hl : lastRemoval h b with
      | none =>
        simp only [hl, pauseCause] at hc
        cases k <;> simp [PauseKind.cause] at hc
      | some j =>
        simp only [hl, pauseCause] at hc
        cases hp : pauseState (h.take j) s with
        | none =>
          simp only [hp] at hc
          cases k <;> simp [PauseKind.cause] at hc
        | some k' =>
          simp only [hp] at hc
          have hk : k' = k := by
            cases k <;> cases k' <;> simp [PauseKind.cause] at hc ⊢
          subst hk
          exact ⟨j, (lastRemoval_spec hl).1, (lastRemoval_spec hl).2, hp⟩

theorem classifyBlocks_sound (h : List Event) (s r : Nat) (k : PauseKind) (B : List Nat) :
    ∀ (fm : Option Cause) (bs : List Nat), (∀ b ∈ bs, b ∈ B) →
      (fm = some k.cause → ∃ b ∈ B, PauseEviction h s b k) →
      ∀ x ∈ classifyBlocks h s r fm bs, x = some k.cause → ∃ b ∈ B, PauseEviction h s b k
  | none, [], _, _ => by simp [classifyBlocks]
  | some _, [], _, _ => by simp [classifyBlocks]
  | none, b :: bs, hsub, hfm => by
    intro x hx hxt
    have hb : b ∈ B := hsub b (by simp)
    have hrest : ∀ b' ∈ bs, b' ∈ B := fun b' h' => hsub b' (by simp [h'])
    have hmiss : missCause h s r b = k.cause → ∃ b ∈ B, PauseEviction h s b k :=
      fun hc => ⟨b, hb, missCause_pause hc⟩
    simp only [classifyBlocks] at hx
    split at hx
    · rcases List.mem_cons.mp hx with rfl | hx
      · cases hxt
      · exact classifyBlocks_sound h s r k B none bs hrest hfm x hx hxt
    · rcases List.mem_cons.mp hx with rfl | hx
      · exact hmiss (Option.some.inj hxt)
      · exact classifyBlocks_sound h s r k B _ bs hrest
          (fun hc => hmiss (Option.some.inj hc)) x hx hxt
  | some fm, b :: bs, hsub, hfm => by
    intro x hx hxt
    have hb : b ∈ B := hsub b (by simp)
    have hrest : ∀ b' ∈ bs, b' ∈ B := fun b' h' => hsub b' (by simp [h'])
    simp only [classifyBlocks] at hx
    rcases List.mem_cons.mp hx with rfl | hx
    · split at hxt
      · exact hfm hxt
      · exact ⟨b, hb, missCause_pause (Option.some.inj hxt)⟩
    · exact classifyBlocks_sound h s r k B (some fm) bs hrest hfm x hx hxt

/-- A pause cause (`toolPause` or `userWait`) is only reported when some
block of the request really was evicted during that kind of pause of that
session. -/
theorem pause_sound (h : List Event) (s r : Nat) (bs : List Nat) (k : PauseKind) :
    ∀ x ∈ classifyBlocks h s r none bs, x = some k.cause →
      ∃ b ∈ bs, PauseEviction h s b k :=
  classifyBlocks_sound h s r k bs none bs (fun _ hb => hb) (fun hc => by cases hc)

/-- `toolPause` is only reported when some block of the request really was
evicted during that session's tool call. -/
theorem toolPause_sound (h : List Event) (s r : Nat) (bs : List Nat) :
    ∀ x ∈ classifyBlocks h s r none bs, x = some .toolPause →
      ∃ b ∈ bs, PauseEviction h s b .tool :=
  pause_sound h s r bs .tool

/-- `userWait` is only reported when some block of the request really was
evicted while that session was waiting on its user. -/
theorem userWait_sound (h : List Event) (s r : Nat) (bs : List Nat) :
    ∀ x ∈ classifyBlocks h s r none bs, x = some .userWait →
      ∃ b ∈ bs, PauseEviction h s b .user :=
  pause_sound h s r bs .user

end KvScope
