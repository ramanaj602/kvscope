-- SPDX-License-Identifier: MIT OR Apache-2.0
import Lean
import KvScope

/-!
Reads a kvscope trace (JSON Lines) on stdin and prints one line per request,
computed by the Lean model:

    {"index":3,"hit_tokens":16,"computed":[cold,wrong_replica,tool_pause,user_wait,capacity]}

`scripts/lean-diffcheck.sh` compares this with the Rust classifier's output.
-/

open Lean KvScope

def natsOf (j : Json) (k : String) : Except String (List Nat) := do
  let arr ← j.getObjValAs? (Array Nat) k
  pure arr.toList

def parseEvent (line : String) : Except String Event := do
  let j ← Json.parse line
  let kind ← j.getObjValAs? String "kind"
  match kind with
  | "block_stored" => return .stored (← j.getObjValAs? Nat "replica") (← natsOf j "blocks")
  | "block_removed" => return .removed (← j.getObjValAs? Nat "replica") (← natsOf j "blocks")
  | "all_blocks_cleared" => return .cleared (← j.getObjValAs? Nat "replica")
  | "tool_start" => return .toolStart (← j.getObjValAs? Nat "session")
  | "tool_end" => return .toolEnd (← j.getObjValAs? Nat "session")
  | "user_wait_start" => return .userWaitStart (← j.getObjValAs? Nat "session")
  | "user_wait_end" => return .userWaitEnd (← j.getObjValAs? Nat "session")
  | "request" =>
    let tail := (j.getObjValAs? Nat "tail_tokens").toOption.getD 0
    return .request (← j.getObjValAs? Nat "session") (← j.getObjValAs? Nat "replica")
      (← natsOf j "blocks") (← j.getObjValAs? Nat "block_size") tail
  | other => throw s!"unknown event kind {other}"

partial def readLines (s : IO.FS.Stream) (acc : Array String) : IO (Array String) := do
  let line ← s.getLine
  if line.isEmpty then return acc else readLines s (acc.push line)

def main : IO UInt32 := do
  let lines ← readLines (← IO.getStdin) #[]
  let mut evs : Array Event := #[]
  for l in lines do
    let l := l.trim
    if l.isEmpty then continue
    match parseEvent l with
    | .ok e => evs := evs.push e
    | .error err =>
      IO.eprintln s!"parse error: {err}"
      return 1
  let h := evs.toList
  for i in [0:h.length] do
    match classifyAt h i with
    | some rep =>
      IO.println s!"\{\"index\":{i},\"hit_tokens\":{rep.hits},\"computed\":[{rep.computed .cold},{rep.computed .wrongReplica},{rep.computed .toolPause},{rep.computed .userWait},{rep.computed .capacity}]}"
    | none => pure ()
  return 0
