-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# The kvscope classifier, as a Lean model

This mirrors `crates/kvscope-core/src/reference.rs`: every question about a
request is answered by replaying the history of events before it. It is
slow and meant to be obviously correct. The Rust classifier is checked
against the compiled form of this file (`Main.lean`) on random traces.

Timestamps are left out: the classifier needs only the order of events,
and the Rust side rejects traces whose timestamps go backwards.
-/

namespace KvScope

inductive Cause where
  | cold
  | wrongReplica
  | toolPause
  /-- Added after research on public agent traces (December 2026): real
  agents pause far longer waiting on their user than on their tools, so
  evictions during user waits get their own cause instead of `capacity`.
  See `docs/classification.md` and `Cause::UserWait` in kvscope-core. -/
  | userWait
  | capacity
  deriving DecidableEq, Repr

/-- The two kinds of pause a session can be in. -/
inductive PauseKind where
  | tool
  | user
  deriving DecidableEq, Repr

/-- The cause for a block evicted during each kind of pause. -/
def PauseKind.cause : PauseKind → Cause
  | .tool => .toolPause
  | .user => .userWait

inductive Event where
  /-- The engine cached `blocks` on `replica`. -/
  | stored (replica : Nat) (blocks : List Nat)
  /-- The engine evicted `blocks` from `replica`. -/
  | removed (replica : Nat) (blocks : List Nat)
  /-- The engine dropped its whole prefix cache on `replica`. -/
  | cleared (replica : Nat)
  | toolStart (session : Nat)
  | toolEnd (session : Nat)
  /-- The session finished its turn and is waiting on its user. -/
  | userWaitStart (session : Nat)
  /-- The user's next message arrived. -/
  | userWaitEnd (session : Nat)
  /-- A prefill: full-block hashes in order, block size, partial-tail tokens. -/
  | request (session replica : Nat) (blocks : List Nat) (blockSize tail : Nat)
  deriving Repr

/-! ## Questions about a history -/

def heldStep (r b : Nat) (x : Bool) : Event → Bool
  | .stored r' bs => if r' = r ∧ b ∈ bs then true else x
  | .removed r' bs => if r' = r ∧ b ∈ bs then false else x
  | .cleared r' => if r' = r then false else x
  | _ => x

/-- Is block `b` held by replica `r` after the events in `h`? -/
def held (h : List Event) (r b : Nat) : Bool := h.foldl (heldStep r b) false

def storesBlock (b : Nat) : Event → Bool
  | .stored _ bs => decide (b ∈ bs)
  | _ => false

/-- Was `b` ever stored on any replica in `h`? -/
def everStored (h : List Event) (b : Nat) : Bool := h.any (storesBlock b)

def replicaOf : Event → Option Nat
  | .stored r _ => some r
  | .removed r _ => some r
  | .cleared r => some r
  | .request _ r _ _ _ => some r
  | _ => none

/-- Is `b` held, after `h`, by some replica named in `h` other than `r`? -/
def heldElsewhere (h : List Event) (r b : Nat) : Bool :=
  h.any fun e =>
    match replicaOf e with
    | some r' => r' != r && held h r' b
    | none => false

/-- Did event `i` of `h` evict `b` from a replica that held it? -/
def removalAt (h : List Event) (i b : Nat) : Bool :=
  match h[i]? with
  | some (.removed r bs) => decide (b ∈ bs) && held (h.take i) r b
  | some (.cleared r) => held (h.take i) r b
  | _ => false

/-- Index of the last event in `h` that evicted `b`. -/
def lastRemoval (h : List Event) (b : Nat) : Option Nat :=
  (List.range h.length).foldl (fun acc i => if removalAt h i b then some i else acc) none

def pauseStep (s : Nat) (p : Option PauseKind) : Event → Option PauseKind
  | .toolStart s' => if s' = s then some .tool else p
  | .toolEnd s' => if s' = s then none else p
  | .userWaitStart s' => if s' = s then some .user else p
  | .userWaitEnd s' => if s' = s then none else p
  | _ => p

/-- Which kind of pause, if any, session `s` is in after the events in `h`. -/
def pauseState (h : List Event) (s : Nat) : Option PauseKind := h.foldl (pauseStep s) none

/-! ## The rules -/

def pauseCause (h : List Event) (s : Nat) : Option Nat → Cause
  | some j =>
    match pauseState (h.take j) s with
    | some k => k.cause
    | none => .capacity
  | none => .capacity

/-- Cause for a block that `r` can't serve, needed by session `s`. -/
def missCause (h : List Event) (s r b : Nat) : Cause :=
  if !everStored h b then .cold
  else if heldElsewhere h r b then .wrongReplica
  else pauseCause h s (lastRemoval h b)

/-- Per-block outcome: `none` is a hit, `some c` computed with cause `c`.
`firstMiss` is the cause of the first missed block so far: once a block
misses, every later block is computed, and cached ones inherit it. -/
def classifyBlocks (h : List Event) (s r : Nat) : Option Cause → List Nat → List (Option Cause)
  | _, [] => []
  | none, b :: bs =>
    if held h r b then none :: classifyBlocks h s r none bs
    else some (missCause h s r b) :: classifyBlocks h s r (some (missCause h s r b)) bs
  | some fm, b :: bs =>
    some (if held h r b then fm else missCause h s r b) :: classifyBlocks h s r (some fm) bs

/-! ## Reports -/

def hitCount (out : List (Option Cause)) : Nat := out.countP fun x => decide (x = none)

def causeCount (out : List (Option Cause)) (c : Cause) : Nat :=
  out.countP fun x => decide (x = some c)

structure Report where
  hits : Nat
  computed : Cause → Nat

/-- Token counts for a request. The partial tail is new content: `cold`. -/
def report (out : List (Option Cause)) (blockSize tail : Nat) : Report where
  hits := hitCount out * blockSize
  computed c := causeCount out c * blockSize + (if c = .cold then tail else 0)

/-- The report for event `i` of `h`, if it is a request. -/
def classifyAt (h : List Event) (i : Nat) : Option Report :=
  match h[i]? with
  | some (.request s r bs bsz tail) => some (report (classifyBlocks (h.take i) s r none bs) bsz tail)
  | _ => none

end KvScope
