import CatenaLean.Serialization.Configuration
import CatenaLean.Semantics.Execution.Proofs.Rules

/-! Build-time execution regression tests. This module does not validate user programs. -/

namespace CatenaLean.Tests.Execution
open CatenaLean.Execution
open Stdlib.Runtime
open Machine Serialization.Configuration Serialization.Program

private def assertTrue (condition : Bool) (message : String) : Except String Unit :=
  if condition then .ok () else .error message
private def word (n : Nat) : AExpr := .lit (.u64 (BitVec.ofNat 64 n))
private def byte (n : Nat) : AExpr := .lit (.u8 (BitVec.ofNat 8 n))
private def loc (memory : String) (index : AExpr) : Location := ⟨⟨memory⟩, index⟩
private def addr (memory : String) (index : Nat) : Address := ⟨.global, ⟨memory⟩, BitVec.ofNat 64 index, 0⟩
private def seq : List Stmt → Stmt
  | [] => .skip
  | [s] => s
  | s :: rest => .seq s (seq rest)

private def locals : Machine.Local := ⟨[("i", .u64 0), ("a", .u8 0)],
  [(⟨"X"⟩, .global, ⟨"X"⟩), (⟨"S"⟩, .global, ⟨"S"⟩), (⟨"O"⟩, .global, ⟨"O"⟩)], none⟩

-- Byte 236 represents -20. The guard checks its sign bit. All positive sums fit
-- in a byte; this preserves the walkthrough's control trace and 63-step result.
private def thread (t : Nat) : Stmt :=
  let body := seq [
    .read "x" (loc "X" (.add (.var "i") (word (2*t)))),
    .ifThenElse (.not (.le (byte 128) (.var "x")))
      (.assign "a" (.add (.var "a") (.var "x"))) .skip,
    .assign "i" (.add (.var "i") (word 1))]
  let tail := [.write (loc "S" (word t)) (.var "a"), .barrier 0] ++
    if t == 0 then [.read "c" (loc "S" (word 0)), .read "d" (loc "S" (word 1)),
      .write (loc "O" (word 0)) (.add (.var "c") (.var "d"))] else []
  seq (.whileDo (.not (.le (word 2) (.var "i"))) body :: tail)

private def reduction : Machine.Configuration :=
  ⟨.parallel [[.run (thread 0) locals, .run (thread 1) locals]] locals,
    [(addr "X" 0, 10), (addr "X" 1, 236), (addr "X" 2, 30), (addr "X" 3, 40),
     (addr "S" 0, 0), (addr "S" 1, 0), (addr "O" 0, 0)]⟩

private def run (c : Machine.Configuration) (limit : Nat) : Except String (Nat × Machine.Configuration) := do
  let mut c := c
  let mut count := 0
  for _ in [:limit] do
    let (status, next) ← Machine.step c
    if status == "halted" then return (count,c)
    unless status == "advanced" do throw s!"unexpected status {status}"
    count := count+1
    c := next
  throw "test execution exhausted its step limit"

/-- Test another permitted schedule, carrying an actual I-step derivation. -/
private def selectThread (c : Machine.Configuration) (i : Nat) :
    Except String { next : Machine.Configuration // ∀ heap, RepresentsHeap c.heap heap → StepRefines c next heap } :=
  match hu : Execution.unfold c with
  | .ok (.schedule blocks caller heap) =>
    match hb : blocks[0]? with
    | some threads =>
      match ha : threads[i]? with
      | some active =>
        match hs : successor ⟨active,heap⟩ with
        | .ok (some next) => .ok ⟨threadResult blocks caller 0 i next,
            by
              intro abstractHeap represented
              cases schedule_shape hu
              obtain ⟨final, represents, step⟩ := canonicalStep_interleaving hs represented
              exact ⟨final, represents, thread_step_refines hb ha step⟩⟩
        | _ => .error "selected thread did not advance"
      | none => .error "no selected thread"
    | none => .error "no first block"
  | _ => .error "expected a parallel schedule"

private def testSnapshotPreservesFirstBinding : Except String Unit := do
  -- Normalization must preserve the same first-binding semantics as execution.
  let shadowed : Machine.Local := { locals with store := [("x", .u64 7), ("x", .u64 9)] }
  let clean : Machine.Local := { shadowed with store := [("x", .u64 7)] }
  let dirty : Machine.Configuration := ⟨.run (.ret [.var "x"]) shadowed,
    [(addr "M" 0, 7), (addr "M" 0, 9)]⟩
  let canonical : Machine.Configuration := ⟨.run (.ret [.var "x"]) clean, [(addr "M" 0, 7)]⟩
  assertTrue (Machine.sameConfiguration dirty canonical) "state equality ignored the first binding"
  assertTrue (snapshot dirty == snapshot canonical) "snapshot ignored the first binding"
  let restored ← restore (snapshot dirty)
  let (_, actual) ← Machine.step dirty
  let (_, replayed) ← Machine.step restored
  assertTrue (Machine.sameConfiguration actual replayed) "normalization changed execution"

private def runTests : Except String Unit := do
  testSnapshotPreservesFirstBinding
  -- Pin the conversion profile at halfway cases, signed zero, infinity, and NaN.
  -- The declarations and executor share these operations; constants independently
  -- check the chosen bit behavior rather than just comparing two implementations.
  for (input, expected) in [(0x3f808000, 0x3f80), (0x3f818000, 0x3f82),
      (0x80000000, 0x8000), (0x7f800000, 0x7f80), (0x7f800001, 0x7fc0)] do
    let result ← invoke "f32.to-bf16" [.f32 ⟨BitVec.ofNat 32 input⟩]
    assertTrue (result == some [.bf16 ⟨BitVec.ofNat 16 expected⟩]) "wrong BF16 rounding bits"
  let widened ← invoke "bf16.to-f32" [.bf16 ⟨0x8001⟩]
  assertTrue (widened == some [.f32 ⟨0x80010000⟩]) "BF16 widening changed bits"
  let (n,c) ← run reduction 120
  assertTrue (n == 63) s!"walkthrough expected 63 transitions, got {n}"
  assertTrue ((c.heap.find? (·.1 == addr "O" 0)).map Prod.snd == some 80) "wrong reduction output"
  match c.control with
  | .finished [[.done first, .done second]] _ =>
    assertTrue (storeState first.store "a" == .u8 10 && storeState second.store "a" == .u8 70)
      "finish lost final thread stores"
  | _ => throw "finish must retain completed thread states"
  -- Earlier block is waiting, but the later block can execute an ordinary step.
  let c : Machine.Configuration := ⟨.parallel [[.run (.barrier 0) locals],
    [.run (.assign "a" (byte 9)) locals]] locals, []⟩
  let (_, next) ← Machine.step c
  match next.control with
  | .parallel [[.run (.barrier 0) _], [.done l]] _ =>
    assertTrue (storeState l.store "a" == .u8 9) "later runnable thread was not selected"
  | _ => throw "barrier released before all runnable threads were considered"
  -- A participant fault is followed by the explicit parallel-abort transition.
  let c : Machine.Configuration := ⟨.parallel [[.run (.read "x" (loc "X" (word 99))) locals,
    .run (.assign "a" (byte 9)) locals]] locals, []⟩
  let (_, next) ← Machine.step c
  match next.control with
  | .parallel [[.abort, _]] _ => Pure.pure ()
  | _ => throw "participant fault must preserve the parallel frame"
  let (_, aborted) ← Machine.step next
  match aborted.control with
  | .abort => Pure.pure ()
  | _ => throw "parallel abort must follow the interleaving rule"
  -- I permits either participant. E selects the first. Both schedules converge
  -- for these independent assignments; every alternate step carries an I proof.
  let c : Machine.Configuration := ⟨.parallel [[.run (.assign "a" (byte 1)) locals,
    .run (.assign "a" (byte 2)) locals]] locals, []⟩
  let left ← selectThread c 0
  let right ← selectThread c 1
  let (_, canonical) ← Machine.step c
  assertTrue (snapshot canonical == snapshot left.val) "E did not select first runnable thread"
  assertTrue (snapshot left.val != snapshot right.val) "I lost the alternative interleaving"
  let (_, leftFinal) ← run left.val 10
  let (_, rightFinal) ← run right.val 10
  assertTrue (snapshot leftFinal == snapshot rightFinal) "independent interleavings disagree"
  let (_, loopFinal) ← run ⟨.run (.seq .skip (.ret [])) locals, []⟩ 10
  let (status, same) ← Machine.step loopFinal
  assertTrue (status == "halted" && snapshot same == snapshot loopFinal) "terminal observation stepped"
  let blocked : Machine.Configuration := ⟨.parallel [[.run (.barrier 0) locals,
    .run (.barrier 1) locals]] locals, []⟩
  let (status, same) ← Machine.step blocked
  assertTrue (status == "blocked" && snapshot same == snapshot blocked) "mismatched barriers advanced"
  -- Arbitrary shared initial bytes are permitted by I. Initialization makes
  -- them irrelevant; a read without initialization can expose the difference.
  for initializes in [true, false] do
    let tail := seq [.read "x" (loc "S" (word 0)), .write (loc "O" (word 0)) (.var "x")]
    let body := if initializes then .seq (.write (loc "S" (word 0)) (byte 7)) tail else tail
    let localState := { locals with store := put locals.store "grid" (.grid ⟨1,1⟩) }
    let launch : Machine.Configuration :=
      ⟨.run (.parallelFor "grid" body [⟨⟨"S"⟩,word 1⟩]) localState, [(addr "O" 0,0)]⟩
    let (_, allocated) ← Machine.step launch
    let alternate := { allocated with heap := allocated.heap.map fun (a,b) =>
      (a, if a.space == .shared then 255 else b) }
    let (_, first) ← run allocated 30
    let (_, second) ← run alternate 30
    let output (c : Machine.Configuration) := (c.heap.find? (·.1 == addr "O" 0)).map Prod.snd
    if initializes then
      assertTrue (output first == some 7 && output second == some 7) "initialized shared reads depend on initial bytes"
    else
      assertTrue (output first == some 0 && output second == some 255) "arbitrary shared initial bytes were lost"

#eval show IO Unit from IO.ofExcept runTests
end CatenaLean.Tests.Execution
