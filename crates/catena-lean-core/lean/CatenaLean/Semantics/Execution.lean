import CatenaLean.Semantics.Execution.Step

namespace CatenaLean.Execution

/-- E is the graph of the executable selector, not another set of DSL rules. -/
def CanonicalStep (c n : Configuration) : Prop := successor c = .ok (some n)


end CatenaLean.Execution
