import Qwen3.Config

namespace CatenaLean.Models.Qwen3

def sequence : List Stmt → Stmt
  | [] => .skip
  | c :: cs => .seq c (sequence cs)

def v := AExpr.var
def lit (n : Nat) : AExpr := .lit (.u64 (BitVec.ofNat 64 n))
def fbits (n : Nat) : AExpr := .lit (.f32 ⟨BitVec.ofNat 32 n⟩)
def fnat (n : Nat) : AExpr := fbits (UInt64.ofNat n).toFloat32.toBits.toNat
def lt (a b : AExpr) : BExpr := .not (.le b a)
def forLoop (x : Var) (bound : AExpr) (body : Stmt) : Stmt :=
  .seq (.assign x (lit 0))
    (.whileDo (lt (v x) bound) (.seq body (.assign x (.add (v x) (lit 1)))))

/-- Word-indexed references. Every access uses its actual tensor offset;
there is no modulo addressing or clipping of token IDs. -/
structure Tensor where
  memory : Var
  offset : AExpr

def tensor (memory : Var) (offset : AExpr := lit 0) : Tensor := ⟨memory, offset⟩
def address (t : Tensor) (index : AExpr) (byte : Nat) : Location :=
  ⟨t.memory, .add (.mul (.add t.offset index) (lit 4)) (lit byte)⟩

def loadWord (out : Var) (t : Tensor) (index : AExpr) : Stmt := sequence [
  .assign out (lit 0),
  sequence (([0, 1, 2, 3] : List Nat).map fun i => sequence [
    .read "byte" (address t index i),
    .call ["temp"] "u8.to-u64" [v "byte"],
    .assign out (.add (v out) (.mul (v "temp") (lit (256^i))))])]

def read (out : Var) (t : Tensor) (index : AExpr) : Stmt :=
  .seq (loadWord "bits" t index) (.call [out] "u64.bits-to-f32" [v "bits"])

def write (t : Tensor) (index value : AExpr) : Stmt := sequence [
  .call ["bits"] "f32.bits-to-u64" [value],
  sequence (([0, 1, 2, 3] : List Nat).map fun i => sequence [
    .call ["byte"] "u64.to-u8" [.div (v "bits") (lit (256^i))],
    .write (address t index i) (v "byte")])]

def matrixIndex (row : AExpr) (width : Nat) (col : AExpr) : AExpr :=
  .add (.mul row (lit width)) col

/-- All 128 lanes participate in each barrier, including lanes that do not
write at a given reduction step. Slot zero contains the sum on completion. -/
def reduceSum : Stmt := sequence (
  .barrier 0 :: ([64, 32, 16, 8, 4, 2, 1] : List Nat).map (fun stride => sequence [
    .ifThenElse (lt (v "lane") (lit stride)) (sequence [
      read "reduceA" (tensor "shared") (v "lane"),
      read "reduceB" (tensor "shared") (.add (v "lane") (lit stride)),
      write (tensor "shared") (v "lane") (.add (v "reduceA") (v "reduceB"))]) .skip,
    .barrier (128 + stride)]))

/-- Cooperative 16x16 F32 GEMM tiles. Each block computes an output tile;
threads load both input tiles coalescently and reuse them through shared memory.
Only the contracted K tiles and their 16 multiply-adds are sequential. -/
def linear (n : AExpr) (input output : Nat) (src dst weights : Tensor) : Stmt :=
  let columns := (output + 15) / 16
  sequence [
    .call ["g"] "grid.make" [.mul (.div (.add n (lit 15)) (lit 16)) (lit columns), lit 256],
    .parallelFor "g" (sequence [
      .assign "lane" (.thread .inBlockThreadId),
      .assign "tileRow" (.div (v "lane") (lit 16)),
      .assign "tileCol" (.mod (v "lane") (lit 16)),
      .assign "row" (.add (.mul (.div (.thread .blockId) (lit columns)) (lit 16)) (v "tileRow")),
      .assign "columnBase" (.mul (.mod (.thread .blockId) (lit columns)) (lit 16)),
      .assign "col" (.add (v "columnBase") (v "tileCol")),
      .assign "acc" (fbits 0),
      forLoop "kTile" (lit ((input + 15) / 16)) (sequence [
        .assign "inner" (.add (.mul (v "kTile") (lit 16)) (v "tileCol")),
        .assign "a" (fbits 0), .assign "b" (fbits 0),
        .ifThenElse (.and (lt (v "row") n) (lt (v "inner") (lit input)))
          (read "a" src (matrixIndex (v "row") input (v "inner"))) .skip,
        .ifThenElse (.and (lt (.add (v "columnBase") (v "tileRow")) (lit output))
          (lt (v "inner") (lit input)))
          (read "b" weights (matrixIndex (.add (v "columnBase") (v "tileRow")) input (v "inner"))) .skip,
        write (tensor "shared") (v "lane") (v "a"),
        write (tensor "shared" (lit 256)) (v "lane") (v "b"),
        .barrier 0,
        forLoop "k" (lit 16) (sequence [
          read "a" (tensor "shared") (matrixIndex (v "tileRow") 16 (v "k")),
          read "b" (tensor "shared" (lit 256)) (matrixIndex (v "tileCol") 16 (v "k")),
          .assign "acc" (.add (v "acc") (.mul (v "a") (v "b")))]),
        .barrier 1]),
      .ifThenElse (.and (lt (v "row") n) (lt (v "col") (lit output)))
        (write dst (matrixIndex (v "row") output (v "col")) (v "acc")) .skip])
      [⟨"shared", lit (2 * 16 * 16 * 4)⟩]]

/-- One block per row/head; lanes cooperatively reduce squares and normalize
strided columns. The reduction barrier precedes every in-place output write. -/
def rmsNorm (rows : AExpr) (width : Nat) (src dst weights : Tensor) : Stmt :=
  sequence [
    .call ["g"] "grid.make" [rows, lit 128],
    .parallelFor "g" (sequence [
      .assign "lane" (.thread .inBlockThreadId),
      .assign "row" (.thread .blockId),
      .assign "acc" (fbits 0),
      forLoop "chunk" (lit ((width + 127) / 128)) (sequence [
        .assign "col" (.add (.mul (v "chunk") (lit 128)) (v "lane")),
        .ifThenElse (lt (v "col") (lit width)) (sequence [
          read "a" src (matrixIndex (v "row") width (v "col")),
          .assign "acc" (.add (v "acc") (.mul (v "a") (v "a")))]) .skip]),
      write (tensor "shared") (v "lane") (v "acc"),
      reduceSum,
      read "sumSquares" (tensor "shared") (lit 0),
      .call ["factor"] "f32.sqrt" [.add (.div (v "sumSquares") (fnat width)) (fbits epsilonBits)],
      .assign "factor" (.div (fnat 1) (v "factor")),
      forLoop "chunk" (lit ((width + 127) / 128)) (sequence [
        .assign "col" (.add (.mul (v "chunk") (lit 128)) (v "lane")),
        .ifThenElse (lt (v "col") (lit width)) (sequence [
          read "a" src (matrixIndex (v "row") width (v "col")),
          read "b" weights (v "col"),
          write dst (matrixIndex (v "row") width (v "col"))
            (.mul (.mul (v "a") (v "factor")) (v "b"))]) .skip])])
      [⟨"shared", lit (128 * 4)⟩]]

def residual (n : AExpr) (src dst : Tensor) : Stmt :=
  let count := .mul n (lit hiddenSize)
  sequence [
    .call ["g"] "grid.make" [.div (.add count (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (.seq (.assign "item" (.thread .threadId))
      (.ifThenElse (lt (v "item") count) (sequence [
        read "a" src (v "item"), read "b" dst (v "item"),
        write dst (v "item") (.add (v "a") (v "b"))]) .skip))]

/-- Noninterleaved RoPE. A participant owns a pair in the two half-heads. -/

def rope (n : AExpr) (heads : Nat) (dst : Tensor) : Stmt :=
  let half := headDim / 2
  let index := .add (.mul (v "pairHead") (lit headDim)) (v "inner")
  let count := .mul n (lit (heads * half))
  sequence [
    .call ["g"] "grid.make" [.div (.add count (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (.seq (.assign "item" (.thread .threadId))
      (.ifThenElse (lt (v "item") count) (sequence [
        .assign "pairHead" (.div (v "item") (lit half)),
        .assign "inner" (.mod (v "item") (lit half)),
        .call ["position"] "u64.to-f32" [.div (v "pairHead") (lit heads)],
        .call ["frequency"] "u64.to-f32" [.mul (lit 2) (v "inner")],
        .call ["frequency"] "f32.pow" [fnat ropeTheta, .div (v "frequency") (fnat headDim)],
        .assign "angle" (.div (v "position") (v "frequency")),
        .call ["cosine"] "f32.cos" [v "angle"],
        .call ["sine"] "f32.sin" [v "angle"],
        read "a" dst index, read "b" dst (.add index (lit half)),
        write dst index (.sub (.mul (v "a") (v "cosine")) (.mul (v "b") (v "sine"))),
        write dst (.add index (lit half))
          (.add (.mul (v "b") (v "cosine")) (.mul (v "a") (v "sine")))]) .skip))]

def runtimeLayout (n : AExpr) : Layout AExpr := Id.run do
  let hidden := lit 0
  let normalized := .add hidden (.mul n (lit hiddenSize))
  let query := .add normalized (.mul n (lit hiddenSize))
  let key := .add query (.mul n (lit querySize))
  let value := .add key (.mul n (lit kvSize))
  let attended := .add value (.mul n (lit kvSize))
  let projected := .add attended (.mul n (lit querySize))
  let gate := .add projected (.mul n (lit hiddenSize))
  let up := .add gate (.mul n (lit intermediateSize))
  let words := .add up (.mul n (lit intermediateSize))
  return ⟨hidden, normalized, query, key, value, attended, projected, gate, up,
    words⟩

def scratch (offset : AExpr) : Tensor := tensor "workspace" offset

/-- A block owns one (query position, query head); all 128 head channels
cooperate on each QK dot product. Online softmax keeps the running maximum,
normalizer and output in registers, avoiding global score/probability matrices.
The causal K/V scan is block-uniform; independent query positions run in parallel.
This is SIMT streaming attention, without tensor-core or multi-query tiling. -/
def attention (n : AExpr) (l : Layout AExpr) : Stmt :=
  let qi := matrixIndex (v "row") querySize
    (.add (.mul (v "head") (lit headDim)) (v "lane"))
  let ki := matrixIndex (v "keyPos") kvSize
    (.add (.mul (v "kvHead") (lit headDim)) (v "lane"))
  sequence [
    .call ["g"] "grid.make" [.mul n (lit queryHeads), lit headDim],
    .parallelFor "g" (sequence [
      .assign "lane" (.thread .inBlockThreadId),
      .assign "row" (.div (.thread .blockId) (lit queryHeads)),
      .assign "head" (.mod (.thread .blockId) (lit queryHeads)),
      .assign "kvHead" (.div (v "head") (lit (queryHeads / kvHeads))),
      read "queryValue" (scratch l.query) qi,
      .call ["scale"] "f32.sqrt" [fnat headDim],
      .assign "maximum" (fbits 0xff800000),
      .assign "denominator" (fbits 0),
      .assign "outputAcc" (fbits 0),
      forLoop "keyPos" (.add (v "row") (lit 1)) (sequence [
        read "keyValue" (scratch l.key) ki,
        write (tensor "shared") (v "lane") (.mul (v "queryValue") (v "keyValue")),
        reduceSum,
        read "score" (tensor "shared") (lit 0),
        -- No lane may overwrite the reduction buffer until every reader is done.
        .barrier 2,
        .assign "score" (.div (v "score") (v "scale")),
        .call ["nextMaximum"] "f32.max" [v "maximum", v "score"],
        .call ["alpha"] "f32.exp" [.sub (v "maximum") (v "nextMaximum")],
        .call ["probability"] "f32.exp" [.sub (v "score") (v "nextMaximum")],
        .assign "denominator" (.add (.mul (v "alpha") (v "denominator")) (v "probability")),
        read "value" (scratch l.value) ki,
        .assign "outputAcc" (.add (.mul (v "alpha") (v "outputAcc")) (.mul (v "probability") (v "value"))),
        .assign "maximum" (v "nextMaximum")]),
      write (scratch l.attended) qi (.div (v "outputAcc") (v "denominator"))])
      [⟨"shared", lit (headDim * 4)⟩]]

def feedForwardGate (n : AExpr) (l : Layout AExpr) : Stmt :=
  let count := .mul n (lit intermediateSize)
  sequence [
    .call ["g"] "grid.make" [.div (.add count (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (.seq (.assign "item" (.thread .threadId))
      (.ifThenElse (lt (v "item") count) (sequence [
        read "a" (scratch l.gate) (v "item"), read "b" (scratch l.up) (v "item"),
        .call ["factor"] "f32.neg" [v "a"],
        .call ["factor"] "f32.exp" [v "factor"],
        write (scratch l.gate) (v "item")
          (.mul (.div (v "a") (.add (fnat 1) (v "factor"))) (v "b"))]) .skip))]

def decoderLayer (n : AExpr) (l : Layout AExpr) : Stmt :=
  let base := .add (lit embeddingWords) (.mul (v "layer") (lit layerWeights.words))
  let w := fun offset => tensor "weights" (.add base (lit offset))
  sequence [
    rmsNorm n hiddenSize (scratch l.hidden) (scratch l.normalized) (w layerWeights.inputNorm),
    linear n hiddenSize querySize (scratch l.normalized) (scratch l.query) (w layerWeights.query),
    linear n hiddenSize kvSize (scratch l.normalized) (scratch l.key) (w layerWeights.key),
    linear n hiddenSize kvSize (scratch l.normalized) (scratch l.value) (w layerWeights.value),
    rmsNorm (.mul n (lit queryHeads)) headDim (scratch l.query) (scratch l.query) (w layerWeights.queryNorm),
    rmsNorm (.mul n (lit kvHeads)) headDim (scratch l.key) (scratch l.key) (w layerWeights.keyNorm),
    rope n queryHeads (scratch l.query), rope n kvHeads (scratch l.key),
    attention n l,
    linear n querySize hiddenSize (scratch l.attended) (scratch l.projected) (w layerWeights.output),
    residual n (scratch l.projected) (scratch l.hidden),
    rmsNorm n hiddenSize (scratch l.hidden) (scratch l.normalized) (w layerWeights.postNorm),
    linear n hiddenSize intermediateSize (scratch l.normalized) (scratch l.gate) (w layerWeights.gate),
    linear n hiddenSize intermediateSize (scratch l.normalized) (scratch l.up) (w layerWeights.up),
    feedForwardGate n l,
    linear n intermediateSize hiddenSize (scratch l.gate) (scratch l.projected) (w layerWeights.down),
    residual n (scratch l.projected) (scratch l.hidden)]

def embedding (n : AExpr) (l : Layout AExpr) : Stmt :=
  let count := .mul n (lit hiddenSize)
  sequence [
    .call ["g"] "grid.make" [.div (.add count (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (.seq (.assign "item" (.thread .threadId))
      (.ifThenElse (lt (v "item") count) (sequence [
        loadWord "token" (tensor "tokens") (.div (v "item") (lit hiddenSize)),
        read "a" (tensor "weights")
          (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))),
        write (scratch l.hidden) (v "item") (v "a")]) .skip))]

def forwardCode : Stmt :=
  let n := v "n"
  let l := runtimeLayout n
  sequence [embedding n l,
    forLoop "layer" (lit layerCount) (decoderLayer n l),
    rmsNorm n hiddenSize (scratch l.hidden) (scratch l.hidden) (tensor "weights" (lit finalNormOffset)),
    linear n hiddenSize vocabularySize (scratch l.hidden) (tensor "logits") (tensor "weights")]

def returnBuffers (status : Nat) : Stmt :=
  .ret [lit status, v "weights", v "tokens", v "workspace", v "logits"]

/-- Validation precedes all forward launches and leaves outputs untouched on
failure. Token values are checked at runtime, never assumed by the certificate. -/
def validateTokens : Stmt := forLoop "tokenIndex" (v "n") (sequence [
  loadWord "token" (tensor "tokens") (v "tokenIndex"),
  .ifThenElse (lt (v "token") (lit vocabularySize)) .skip (returnBuffers 2)])

def dimensionsOK : BExpr := [lt (lit 0) (v "n"), .le (v "n") (lit maxPositions),
  .eq (.memSize (v "weights")) (lit weightBytes),
  .eq (.memSize (v "tokens")) (.mul (lit 4) (v "n")),
  .eq (.memSize (v "workspace")) (.mul (lit 4) (runtimeLayout (v "n")).words),
  .eq (.memSize (v "logits")) (.mul (v "n") (lit (4 * vocabularySize)))].foldr BExpr.and (.lit true)

def program : Stdlib.Program where
  parameters := parameters
  outputs := [.u64, .mem, .mem, .mem, .mem]
  validABI := ⟨⟨.cons ⟨"weights", 0⟩ (.cons ⟨"tokens", 0⟩ (.cons ⟨"workspace", 0⟩
    (.cons ⟨"logits", 0⟩ (.cons 0 .nil))))⟩, by decide⟩
  body := .ifThenElse dimensionsOK
    (sequence [validateTokens, forwardCode, returnBuffers 0]) (returnBuffers 1)

def arguments (weights tokens workspace logits : Mem) (n : BitVec 64) :
    ABIArguments program.parameters :=
  ⟨.cons weights (.cons tokens (.cons workspace (.cons logits (.cons n .nil))))⟩

end CatenaLean.Models.Qwen3
