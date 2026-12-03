import Mathlib

open Lean Meta

-- Dump every Mathlib declaration (name, kind, module, signature, docstring)
-- to ../data/mathlib_decls.jsonl. Run from lean_project/ (see below).

set_option maxHeartbeats 0 in
#eval show MetaM Unit from do
  let env ← getEnv
  let limit : Nat := 0   -- trial run; set to 0 for no limit
  let h ← IO.FS.Handle.mk "../data/mathlib_decls.jsonl" IO.FS.Mode.write
  let mut seen := 0
  let mut written := 0
  for (n, ci) in env.constants.toList do
    if limit != 0 && written ≥ limit then break
    -- only declarations that come from a Mathlib module
    let some idx := env.getModuleIdxFor? n | continue
    let modName := env.header.moduleNames[idx.toNat]!
    unless modName.getRoot == `Mathlib do continue
    -- skip auto-generated and instance declarations
    if n.isInternal then continue
    if isAuxRecursor env n || isNoConfusion env n then continue
    if Meta.isInstanceCore env n then continue
    -- skip auto-generated declarations (they have no source position)
    if (← findDeclarationRanges? n).isNone then continue
    -- keep theorems, defs, inductives (split into class/structure), axioms
    let kind? : Option String :=
      match ci with
      | .thmInfo _ => some "theorem"
      | .defnInfo _ => some "def"
      | .inductInfo _ =>
          some (if isClass env n then "class"
                else if isStructure env n then "structure"
                else "inductive")
      | .axiomInfo _ => some "axiom"
      | _ => none
    let some kind := kind? | continue
    seen := seen + 1
    -- signature as a reader would see it: name, binders, type
    let sig? ← try
      let f ← PrettyPrinter.ppSignature n
      pure (some (f.fmt.pretty 200))
    catch _ => pure none
    let some sig := sig? | continue
    let doc? ← findDocString? env n
    let j := Json.mkObj [
      ("name", Json.str n.toString),
      ("kind", Json.str kind),
      ("module", Json.str modName.toString),
      ("sig", Json.str sig),
      ("doc", match doc? with
              | some d => Json.str d
              | none => Json.null)]
    h.putStrLn j.compress
    written := written + 1
    if written % 5000 == 0 then IO.println s!"{written} written..."
  h.flush
  IO.println s!"{seen} candidates, {written} written"
