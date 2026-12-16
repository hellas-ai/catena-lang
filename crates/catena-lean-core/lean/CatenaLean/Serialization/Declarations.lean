import LeanExport.Parse
import Lean.Environment

namespace CatenaLean.Serialization.Declarations
open Lean

structure Export where
  metadata : Json
  exported : LeanExport.ExportedEnv

/-- Enforce the export's sequential table IDs. Reference resolution, declaration
uniqueness, and record decoding belong to LeanExport's parser. -/
private def checkRecordIds (lines : List String) : Except String Unit := do
  let mut names := 1
  let mut levels := 1
  let mut expressions := 0
  for line in lines do
    let record ← Json.parse line
    let fields ← record.getObj?
    if (fields.toList.any fun (key, _) => key == "mdata") then
      throw "unsupported metadata expression"
    for (key, expected) in [("in", names), ("il", levels), ("ie", expressions)] do
      if let .ok value := record.getObjVal? key then
        unless (← value.getNat?) == expected do
          throw "non-contiguous or duplicate record ID"
        if key == "in" then names := names + 1
        else if key == "il" then levels := levels + 1
        else expressions := expressions + 1

/-- Parse untrusted declarations as data. This neither checks proofs nor builds a reduction environment. -/
def parse (text : String) : IO Export := do
  let lines := text.splitOn "\n"
  let lines := if text.endsWith "\n" then lines.dropLast else lines
  let line := lines.head!
  let metadata ← IO.ofExcept do
    let j ← Json.parse line
    for (key, _) in (← j.getObj?).toList do
      unless key == "meta" do throw s!"unknown field {key}"
    let m ← j.getObjVal? "meta"
    unless (← (← m.getObjVal? "format").getObjValAs? String "version") == "3.1.0" do throw "unsupported export format"
    unless (← (← m.getObjVal? "lean").getObjValAs? String "version") == "4.36.0" do throw "unsupported Lean version"
    return m
  IO.ofExcept (checkRecordIds lines.tail!)
  let buffer ← IO.mkRef ({ data := text.toUTF8 } : IO.FS.Stream.Buffer)
  let exported ← LeanExport.parseStream (IO.FS.Stream.ofBuffer buffer)
  return ⟨metadata, exported⟩

end CatenaLean.Serialization.Declarations
