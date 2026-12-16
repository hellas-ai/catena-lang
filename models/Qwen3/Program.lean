import Qwen3.Config
import CatenaLean.Stdlib

namespace CatenaLean.Models.Qwen3

/-! Host-orchestrated forward pass using separate computation kernels.
The configuration guard precedes all launches; layout is in Config.
Byte accesses use arena-bounded modulo addressing. -/

def sequence : List Stmt → Stmt
  | [] => .skip
  | s :: rest => .seq s (sequence rest)

def v := AExpr.var
def lit (n : Nat) : AExpr := .lit (.u64 (BitVec.ofNat 64 n))
def fbits (n : Nat) : AExpr := .lit (.f32 ⟨BitVec.ofNat 32 n⟩)
def fnat (n : Nat) : AExpr :=
  fbits (UInt64.ofNat n).toFloat32.toBits.toNat

def guard (x : Var) (bound : AExpr) : BExpr := .not (.le bound (.var x))

/-- An ordinary bounded while loop; the counter is a normal u64 local. -/
def forLoop (x : Var) (n : AExpr) (body : Stmt) : Stmt :=
  .seq (.assign x (lit 0))
    (.whileDo (guard x n)
      (.seq body (.assign x (.add (.var x) (lit 1)))))

/-- Preserve the existing arena-bounded addressing convention. -/
def location (index : AExpr) : Location :=
  ⟨"arena", .toU64 (.mod (.toNat index) (.bufferSize (.var "arena")))⟩

/-- Little-endian byte accesses and ordinary runtime conversion calls.
`byte`, `bits`, and `temp` are declared locals, not a separate register system. -/
def loadWord (out : Var) (index : AExpr) : Stmt := sequence [
  .assign out (lit 0),
  sequence (([0,1,2,3] : List Nat).map fun i => sequence [
    .read "byte" (location (.add index (lit i))),
    .call ["temp"] "u8.to-u64" [v "byte"],
    .assign out (.add (v out) (.mul (v "temp") (lit (256^i))))])]

def storeWord (index value : AExpr) : Stmt :=
  sequence (([0,1,2,3] : List Nat).map fun i => sequence [
    .call ["byte"] "u64.to-u8" [.div value (lit (256^i))],
    .write (location (.add index (lit i))) (v "byte")])

def cell (base index : AExpr) : AExpr := .mul (.add base index) (lit 4)
def read (out : Var) (base index : AExpr) : Stmt :=
  .seq (loadWord "bits" (cell base index))
    (.call [out] "u64.bits-to-f32" [v "bits"])
def write (base index value : AExpr) : Stmt :=
  .seq (.call ["bits"] "f32.bits-to-u64" [value])
    (storeWord (cell base index) (v "bits"))

def matrixIndex (r : Var) (width : Nat) (c : Var) : AExpr :=
  .add (.mul (v r) (lit width)) (v c)

/-- Row-major X times transposed [out,in] checkpoint matrix. -/
def linear (n : AExpr) (input output : Nat) (src dst : AExpr) (weights : AExpr) : Stmt :=
  forLoop "row" n (forLoop "col" (lit output) (sequence [
    Stmt.assign "acc" (fbits 0),
    forLoop "inner" (lit input) (sequence [
      read "a" src (matrixIndex "row" input "inner"),
      read "b" weights (matrixIndex "col" input "inner"),
      Stmt.assign "acc" (.add (v "acc") (.mul (v "a") (v "b")))]),
    write dst (matrixIndex "row" output "col") (v "acc")]))

def rmsNorm (n : AExpr) (width : Nat) (src dst : AExpr) (weights : AExpr) : Stmt :=
  forLoop "row" n (sequence [
    Stmt.assign "acc" (fbits 0),
    forLoop "col" (lit width) (sequence [
      read "a" src (matrixIndex "row" width "col"),
      Stmt.assign "acc" (.add (v "acc") (.mul (v "a") (v "a")))]),
    .call ["factor"] "f32.sqrt" [.add (.div (v "acc") (fnat width)) (fbits epsilonBits)],
    Stmt.assign "factor" (.div (fbits 0x3f800000) (v "factor")),
    forLoop "col" (lit width) (sequence [
      read "a" src (matrixIndex "row" width "col"),
      read "b" weights (v "col"),
      write dst (matrixIndex "row" width "col")
        (.mul (.mul (v "a") (v "factor")) (v "b"))])])

def residual (n src dst : AExpr) : Stmt :=
  forLoop "row" (.mul n (lit hiddenSize)) (sequence [
    read "a" src (v "row"), read "b" dst (v "row"),
    write dst (v "row") (.add (v "a") (v "b"))])

/-- Noninterleaved RoPE: update corresponding entries in the two half-heads.
Both old values are loaded before either is overwritten. -/
def rope (n : AExpr) (heads : Nat) (base : AExpr) : Stmt :=
  let index := AExpr.add (AExpr.mul (v "row") (lit (heads * headDim)))
    (AExpr.add (AExpr.mul (v "head") (lit headDim)) (v "inner"))
  forLoop "row" n (forLoop "head" (lit heads) (forLoop "inner" (lit (headDim / 2)) (sequence [
    .call ["position"] "u64.to-f32" [v "row"],
    .call ["frequency"] "u64.to-f32" [.mul (lit 2) (v "inner")],
    .call ["frequency"] "f32.pow" [fnat ropeTheta, .div (v "frequency") (fnat headDim)],
    Stmt.assign "angle" (.div (v "position") (v "frequency")),
    .call ["cosine"] "f32.cos" [v "angle"], .call ["sine"] "f32.sin" [v "angle"],
    read "a" base index, read "b" base (AExpr.add index (lit (headDim / 2))),
    write base index (.sub (.mul (v "a") (v "cosine")) (.mul (v "b") (v "sine"))),
    write base (AExpr.add index (lit (headDim / 2)))
      (.add (.mul (v "b") (v "cosine")) (.mul (v "a") (v "sine")))])))

def attention (n : AExpr) (l : Layout AExpr) : Stmt :=
  let qindex := AExpr.add (AExpr.mul (v "row") (lit querySize))
    (AExpr.add (AExpr.mul (v "head") (lit headDim)) (v "inner"))
  let kvindex := AExpr.add (AExpr.mul (v "keyPos") (lit (kvHeads * headDim)))
    (AExpr.add (AExpr.mul (.div (v "head") (lit (queryHeads / kvHeads))) (lit headDim)) (v "inner"))
  let vidx := AExpr.add (AExpr.mul (v "keyPos") (lit (kvHeads * headDim)))
    (AExpr.add (AExpr.mul (.div (v "head") (lit (queryHeads / kvHeads))) (lit headDim)) (v "col"))
  forLoop "row" n (forLoop "head" (lit queryHeads) (sequence [
    Stmt.assign "maximum" (fbits 0xff800000),
    forLoop "keyPos" n (sequence [
      .ifThenElse (.le (v "keyPos") (v "row"))
        (sequence [Stmt.assign "acc" (fbits 0), forLoop "inner" (lit headDim) (sequence [
          read "a" l.query qindex, read "b" l.key kvindex,
          Stmt.assign "acc" (.add (v "acc") (.mul (v "a") (v "b")))]),
          .call ["factor"] "f32.sqrt" [fnat headDim],
          Stmt.assign "acc" (.div (v "acc") (v "factor"))])
        (Stmt.assign "acc" (fbits 0xff800000)),
      write l.scores (v "keyPos") (v "acc"),
      .call ["maximum"] "f32.max" [v "maximum", v "acc"]]),
    Stmt.assign "denominator" (fbits 0),
    forLoop "keyPos" n (sequence [read "a" l.scores (v "keyPos"),
      .call ["a"] "f32.exp" [.sub (v "a") (v "maximum")],
      write l.scores (v "keyPos") (v "a"),
      Stmt.assign "denominator" (.add (v "denominator") (v "a"))]),
    forLoop "col" (lit headDim) (sequence [Stmt.assign "acc" (fbits 0),
      forLoop "keyPos" n (sequence [read "a" l.scores (v "keyPos"),
        read "b" l.value vidx,
        Stmt.assign "acc" (.add (v "acc") (.mul (.div (v "a") (v "denominator")) (v "b")))]),
      write l.attended
        (AExpr.add (AExpr.mul (v "row") (lit querySize)) (AExpr.add (AExpr.mul (v "head") (lit headDim)) (v "col")))
        (v "acc")])]))

/-- Elementwise SiLU gate, followed by multiplication with the up projection. -/
def feedForwardGate (n : AExpr) (l : Layout AExpr) : Stmt :=
  forLoop "row" (.mul n (lit intermediateSize)) (sequence [
      read "a" l.gate (v "row"), read "b" l.up (v "row"),
      .call ["factor"] "f32.neg" [v "a"],
      .call ["factor"] "f32.exp" [v "factor"],
      write l.gate (v "row")
        (.mul (.div (v "a") (.add (fbits 0x3f800000) (v "factor"))) (v "b"))])

/-- Host sequence of dependent launches for one decoder layer. -/
def decoderLayer (n : AExpr) (l : Layout AExpr) : Stmt :=
  let base := AExpr.add (lit embeddingSize) (AExpr.mul (v "layer") (lit layerSize))
  let q := AExpr.add base (lit hiddenSize)
  let k := AExpr.add q (lit (querySize * hiddenSize))
  let value := AExpr.add k (lit (kvHeads * headDim * hiddenSize))
  let o := AExpr.add value (lit (kvHeads * headDim * hiddenSize))
  let norm := AExpr.add o (lit (querySize * hiddenSize))
  let gate := AExpr.add norm (lit hiddenSize)
  let up := AExpr.add gate (lit (intermediateSize * hiddenSize))
  let down := AExpr.add up (lit (intermediateSize * hiddenSize))
  let qnorm := AExpr.add down (lit (hiddenSize * intermediateSize))
  let knorm := AExpr.add qnorm (lit headDim)
  sequence (([rmsNorm n hiddenSize l.hidden l.normalized base,
    linear n hiddenSize querySize l.normalized l.query q,
    linear n hiddenSize (kvHeads * headDim) l.normalized l.key k,
    linear n hiddenSize (kvHeads * headDim) l.normalized l.value value,
    rmsNorm (.mul n (lit queryHeads)) headDim l.query l.query qnorm,
    rmsNorm (.mul n (lit kvHeads)) headDim l.key l.key knorm,
    rope n queryHeads l.query, rope n kvHeads l.key,
    attention n l,
    linear n querySize hiddenSize l.attended l.projected o,
    residual n l.projected l.hidden,
    rmsNorm n hiddenSize l.hidden l.normalized norm,
    linear n hiddenSize intermediateSize l.normalized l.gate gate,
    linear n hiddenSize intermediateSize l.normalized l.up up,
    feedForwardGate n l,
    linear n intermediateSize hiddenSize l.gate l.projected down,
    residual n l.projected l.hidden] : List Stmt).map (fun body => .parallelFor "g" body))

/-- Layout expressions evaluated from the runtime prompt length. -/
def runtimeLayout (n : AExpr) : Layout AExpr := Id.run do
  let tokens := lit parameterCount
  let hidden := .add tokens n
  let normalized := .add hidden (.mul n (lit hiddenSize))
  let query := .add normalized (.mul n (lit hiddenSize))
  let key := .add query (.mul n (lit querySize))
  let value := .add key (.mul n (lit (kvHeads * headDim)))
  let attended := .add value (.mul n (lit (kvHeads * headDim)))
  let projected := .add attended (.mul n (lit querySize))
  let gate := .add projected (.mul n (lit hiddenSize))
  let up := .add gate (.mul n (lit intermediateSize))
  let scores := .add up (.mul n (lit intermediateSize))
  let logits := .add scores n
  return ⟨tokens, hidden, normalized, query, key, value, attended, projected,
    gate, up, scores, logits, .add logits (.mul n (lit vocabularySize))⟩

/-- Token embedding lookup writes the hidden-state tensor. -/
def embedding (n : AExpr) (l : Layout AExpr) : Stmt :=
  forLoop "row" n (sequence [loadWord "token" (cell l.tokens (v "row")),
    forLoop "col" (lit hiddenSize) (sequence [
      read "a" (lit 0) (AExpr.add (AExpr.mul (.mod (v "token") (lit vocabularySize)) (lit hiddenSize)) (v "col")),
      write l.hidden (matrixIndex "row" hiddenSize "col") (v "a")])])

/-- Host orchestration. Launch completion orders each stage before the next.
The host owns the layer counter; intermediate tensors remain in the arena. -/
def forwardCode : Stmt :=
  let n := v "n"
  let l := runtimeLayout n
  sequence [
    .parallelFor "g" (embedding n l),
    forLoop "layer" (lit layerCount) (decoderLayer n l),
    .parallelFor "g" (rmsNorm n hiddenSize l.hidden l.hidden (lit (embeddingSize + layerCount * layerSize))),
    .parallelFor "g" (linear n hiddenSize vocabularySize l.hidden l.logits (lit 0))]

/-- Scalar scratch is initialized before the launches. Each child inherits the
host store; its local updates do not overwrite the host layer counter. -/
def floatLocals : List Var :=
  ["acc", "a", "b", "factor", "angle", "cosine", "sine", "maximum", "denominator",
   "position", "frequency"]
def wordLocals : List Var := ["n", "row", "col", "inner", "head", "keyPos", "layer", "token", "bits", "temp"]
def initLocals : Stmt := sequence
  (.assign "byte" (.lit (.u8 0)) :: floatLocals.map (fun x => .assign x (fbits 0)))

/-- The arena layout is affine in prompt length. Use natural-number arithmetic
on the host, before accepting a machine-addressable allocation. -/
def requiredBytes : AExpr :=
  .add (.lit (.nat (arenaBytes 0)))
    (.mul (.toNat (.var "n")) (.lit (.nat (arenaBytes 1 - arenaBytes 0))))

/-- The host validates runtime length and allocation metadata before launching. -/
def program : Stdlib.Program where
  parameters := modelParameters
  validABI := ⟨⟨.cons forwardGrid (.cons ⟨"arena", 0⟩ (.cons 0 .nil))⟩, by decide⟩
  body := .ifThenElse ([
    .eq (.var "g") (.lit (.grid forwardGrid)),
    .eq (.bufferRef (.var "arena")) (.lit (.mem "arena")),
    .not (.le (.var "n") (lit 0)),
    .le (.var "n") (lit maxPositions),
    .eq (.bufferSize (.var "arena"))
      requiredBytes].foldr BExpr.and (.lit true))
    (.seq initLocals (.seq forwardCode (.ret []))) (.ret [.lit (.u64 1)])

end CatenaLean.Models.Qwen3
