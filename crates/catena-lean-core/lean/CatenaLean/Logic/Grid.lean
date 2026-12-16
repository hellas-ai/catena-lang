import CatenaLean.Logic.Collective
import CatenaLean.Logic.Termination

namespace CatenaLean

theorem List.nat_sum_append (xs ys : List Nat) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [List.sum_cons, ih, Nat.add_assoc]

/-- Internal tokens belong to this participant only. -/
def Resource.LocalTokens (r : Resource) (key : ThreadKey) : Prop :=
  ∀ other, other ≠ key → r.phases other = none ∧ r.sync other = none

theorem Resource.LocalTokens.release {r : Resource} {block phase : Nat} (confined : r.LocalTokens key) :
    (r.release block phase).LocalTokens key := by
  intro other different
  obtain ⟨hp, hs⟩ := confined other different
  simp [Resource.release, TokenMap.mapBlock, hp, hs]

/-- A residual thread derivation and its fixed exit policy. -/
structure Participant (scale : PermissionScale) (table : BarrierTable)
    (Q : ThreadKey → Assertion) (R : ThreadKey → ReturnAssertion) (bound : Nat) where
  key : ThreadKey
  state : ThreadState
  owned : Resource
  proof : ThreadProof scale table key state owned (Q key) (R key)
  bounded : state.loopBound ≤ bound
  tokens : owned.LocalTokens key

namespace Participant

variable {scale : PermissionScale} {table : BarrierTable}
  {Q : ThreadKey → Assertion} {R : ThreadKey → ReturnAssertion} {bound : Nat}

def measure (p : Participant scale table Q R bound) : Nat :=
  p.state.measure bound p.owned

/-- F.2, including the information needed to preserve the grid invariant. -/
theorem step (p : Participant scale table Q R bound)
    (joined : Resource.Join scale p.owned frame total)
    (concrete : total.memory.Realizes heap)
    (step : LocalStep p.state heap next final) :
    ∃ p' : Participant scale table Q R bound, ∃ total',
      p'.key = p.key ∧ p'.state = next ∧
      Resource.Join scale p'.owned frame total' ∧ total'.memory.Realizes final ∧
      p'.measure < p.measure ∧
      p'.owned.credits + p.state.loopCost = p.owned.credits ∧
      p'.owned.phases = p.owned.phases ∧ p'.owned.sync = p.owned.sync := by
  obtain ⟨owned', total', joined', realizes, credits, phases, sync, proof⟩ :=
    p.proof.preservation joined concrete step
  let p' : Participant scale table Q R bound :=
    ⟨p.key, next, owned', proof,
      Nat.le_trans (step.loopBound p.proof.kernel) p.bounded, by
        intro other different
        rw [phases, sync]
        exact p.tokens other different⟩
  exact ⟨p', total', rfl, rfl, joined', realizes,
    step.measure p.proof.kernel p.bounded credits, credits, phases, sync⟩

end Participant

/-- A block retains its original participant order, even after some threads return. -/
structure BlockWitness (scale : PermissionScale) (table : BarrierTable) (grid : Grid)
    (Q : ThreadKey → Assertion) (R : ThreadKey → ReturnAssertion) (bound : Nat) where
  index : Fin grid.blockCount
  participants : List (Participant scale table Q R bound)
  layout : participants.map Participant.key =
    (List.finRange grid.threadsPerBlock).map (fun t => ⟨index.val, t.val⟩)
  owned : Resource
  summed : Resource.Sum scale (participants.map Participant.owned) owned

def BlockWitness.states (b : BlockWitness scale table grid Q R bound) : List ThreadState :=
  b.participants.map Participant.state

def BlockWitness.measure (b : BlockWitness scale table grid Q R bound) : Nat :=
  (b.participants.map Participant.measure).sum

/-- Replace a mapped list element without relying on distinct runtime states. -/
theorem List.map_split_at {f : α → β} {xs : List α}
    (eq : xs.map f = before ++ value :: after) :
    ∃ left x right, xs = left ++ x :: right ∧
      left.map f = before ∧ f x = value ∧ right.map f = after := by
  obtain ⟨left, tail, rfl, hl, ht⟩ := List.map_eq_append_iff.mp eq
  cases tail with
  | nil => simp at ht
  | cons x right =>
    obtain ⟨hx, hr⟩ := List.cons.inj ht
    exact ⟨left, x, right, rfl, hl, hx, hr⟩

/-- F.4's local transition for a block, with every other block in the frame. -/
theorem BlockWitness.step (b : BlockWitness scale table grid Q R bound)
    (shape : b.states = before ++ active :: after)
    (joined : Resource.Join scale b.owned outside total)
    (concrete : total.memory.Realizes heap)
    (step : LocalStep active heap next final) :
    ∃ b' : BlockWitness scale table grid Q R bound, ∃ total',
      b'.index = b.index ∧ b'.states = before ++ next :: after ∧
      Resource.Join scale b'.owned outside total' ∧ total'.memory.Realizes final ∧
      b'.measure < b.measure ∧ total'.credits ≤ total.credits ∧
      b'.owned.phases = b.owned.phases ∧ b'.owned.sync = b.owned.sync := by
  obtain ⟨left, p, right, shape', hl, hp, hr⟩ := List.map_split_at shape
  have sum : Resource.Sum scale
      (left.map Participant.owned ++ p.owned :: right.map Participant.owned) b.owned := by
    simpa [shape'] using b.summed
  obtain ⟨innerFrame, innerJoin, rebuild⟩ := sum.replace_at
  obtain ⟨frame, frameJoin, allJoin⟩ := Resource.join_assoc innerJoin joined
  have activeStep : LocalStep p.state heap next final := by simpa [hp] using step
  obtain ⟨p', total', key, state, allJoin', concrete', smaller, credits, phases, sync⟩ :=
    p.step allJoin concrete activeStep
  obtain ⟨owned', innerJoin', outerJoin'⟩ := Resource.join_assoc_rev frameJoin allJoin'
  let b' : BlockWitness scale table grid Q R bound :=
    ⟨b.index, left ++ p' :: right, by
      simpa [shape', List.map_append, key] using b.layout,
      owned', by simpa using rebuild _ _ innerJoin'⟩
  refine ⟨b', total', rfl, ?_, outerJoin', concrete', ?_, ?_, ?_, ?_⟩
  · simp [b', BlockWitness.states, hl, hr, state]
  · simpa [BlockWitness.measure, b', shape', List.map_append, List.nat_sum_append] using
      Nat.add_lt_add_left (Nat.add_lt_add_right smaller
        (right.map Participant.measure).sum) (left.map Participant.measure).sum
  · have h := allJoin.credits
    have h' := allJoin'.credits
    omega
  · rw [innerJoin'.phases.2, innerJoin.phases.2, phases]
  · rw [innerJoin'.sync.2, innerJoin.sync.2, sync]


theorem List.finRange_get {xs : List α} (length : xs.length = n) :
    (List.finRange n).map (fun i => xs[i.val]'(by omega)) = xs := by
  apply List.ext_getElem
  · simp [length]
  · intro i hi hj
    simp

theorem AllOffer.length (offers : AllOffer label states resumed) :
    states.length = resumed.length := by
  induction offers <;> simp_all

theorem AllOffer.get (offers : AllOffer label states resumed) (i : Nat)
    (hi : i < states.length) :
    Offers (states[i]'hi) (label) (resumed[i]'(by rw [← offers.length]; exact hi)) := by
  induction offers generalizing i with
  | nil => simp at hi
  | cons offer rest ih =>
    cases i with
    | zero => exact offer
    | succ i => exact ih i (by simpa using hi)

theorem BlockWitness.length (b : BlockWitness scale table grid Q R bound) :
    b.participants.length = grid.threadsPerBlock := by
  have h := congrArg List.length b.layout
  simpa using h

def BlockWitness.get (b : BlockWitness scale table grid Q R bound)
    (t : Fin grid.threadsPerBlock) : Participant scale table Q R bound :=
  b.participants[t.val]'(by rw [b.length]; exact t.isLt)

theorem BlockWitness.get_key (b : BlockWitness scale table grid Q R bound)
    (t : Fin grid.threadsPerBlock) : (b.get t).key = ⟨b.index.val, t.val⟩ := by
  have h := congrArg (fun xs => xs[t.val]?) b.layout
  simpa [BlockWitness.get, List.getElem?_eq_getElem, t.isLt, b.length] using h

theorem BlockWitness.get_all (b : BlockWitness scale table grid Q R bound) :
    (List.finRange grid.threadsPerBlock).map b.get = b.participants :=
  List.finRange_get b.length

/-- F.3 lifted to the runtime block, preserving its order and exit policies. -/
theorem BlockWitness.release (b : BlockWitness scale table grid Q R bound)
    (valid : table.Valid scale grid) (offers : AllOffer label b.states resumed)
    (nonempty : 0 < grid.threadsPerBlock) :
    ∃ phase, ∃ b' : BlockWitness scale table grid Q R bound,
      b'.index = b.index ∧ b'.states = resumed ∧
      b'.owned = b.owned.release b.index.val phase ∧ b'.measure < b.measure := by
  let states := fun t => (b.get t).state
  let owned := fun t => (b.get t).owned
  let next := fun t : Fin grid.threadsPerBlock =>
    resumed[t.val]'(by rw [← offers.length]; simp [BlockWitness.states, b.length])
  have proofs : ∀ t, ThreadProof scale table ⟨b.index.val, t.val⟩
      (states t) (owned t) (Q ⟨b.index.val, t.val⟩) (R ⟨b.index.val, t.val⟩) := by
    intro t
    simpa [states, owned, ← b.get_key t] using (b.get t).proof
  have offered : ∀ t, Offers (states t) label (next t) := by
    intro t
    simpa [states, next, BlockWitness.states, BlockWitness.get] using
      offers.get t.val (by simp [BlockWitness.states, b.length])
  have summed : Resource.Sum scale ((List.finRange grid.threadsPerBlock).map owned) b.owned := by
    have h := b.summed
    rw [← b.get_all] at h
    simpa [owned, List.map_map, Function.comp_def] using h
  obtain ⟨phase, outgoing, summed', certificates⟩ := collective_redistribution valid
    b.index states next owned (fun t => Q ⟨b.index.val, t.val⟩)
    (fun t => R ⟨b.index.val, t.val⟩) proofs offered summed
  let participants : Fin grid.threadsPerBlock → Participant scale table Q R bound := fun t =>
    ⟨⟨b.index.val, t.val⟩, next t, outgoing t, (certificates t).2.2.2,
      Nat.le_trans ((offered t).loopBound (proofs t).kernel) (b.get t).bounded, by
        intro other different
        rw [(certificates t).2.1, (certificates t).2.2.1]
        exact ((b.get t).tokens.release) other (by simpa [b.get_key t] using different)⟩
  let b' : BlockWitness scale table grid Q R bound :=
    ⟨b.index, (List.finRange grid.threadsPerBlock).map participants,
      by simp [participants, List.map_map, Function.comp_def], _, by simpa [participants, List.map_map, Function.comp_def] using summed'⟩
  refine ⟨phase, b', rfl, ?_, rfl, ?_⟩
  · change ((List.finRange grid.threadsPerBlock).map participants).map Participant.state = resumed
    simpa [participants, List.map_map, Function.comp_def, next] using
      (List.finRange_get (xs := resumed) (n := grid.threadsPerBlock) (by
        rw [← offers.length]; simp [BlockWitness.states, b.length]))
  · have decreases : ∀ t, (participants t).measure < (b.get t).measure := by
      intro t
      exact (offered t).measure (proofs t).kernel (certificates t).1
    change (((List.finRange grid.threadsPerBlock).map participants).map Participant.measure).sum < _
    change _ < (b.participants.map Participant.measure).sum
    rw [← b.get_all]
    simp only [List.map_map, Function.comp_def]
    have sum_lt : ∀ (keys : List (Fin grid.threadsPerBlock)), keys ≠ [] →
        (keys.map (fun t => (participants t).measure)).sum <
          (keys.map (fun t => (b.get t).measure)).sum := by
      intro keys
      induction keys with
      | nil => simp
      | cons t ts ih =>
        intro _
        cases ts with
        | nil => simpa using decreases t
        | cons u us =>
          have h := ih (by simp)
          simp only [List.map_cons, List.sum_cons]
          have ht := decreases t
          simp only [List.map_cons, List.sum_cons] at h
          omega
    exact sum_lt _ (by intro eq; have h := congrArg List.length eq; simp at h; omega)


/-- A frame has no internal tokens for this block. -/
def Resource.Avoids (r : Resource) (block : Nat) : Prop :=
  ∀ key, key.block = block → r.phases key = none ∧ r.sync key = none

theorem Resource.Avoids.release_eq {r : Resource} {block phase : Nat}
    (avoids : r.Avoids block) : r.release block phase = r := by
  cases r with
  | mk memory credits phases sync =>
    unfold Resource.release
    congr 1 <;> funext key
    all_goals
      by_cases same : key.block = block
      · obtain ⟨hp, hs⟩ := avoids key same
        simp_all [Resource.release, TokenMap.mapBlock]
      · simp [Resource.release, TokenMap.mapBlock, same]

theorem Resource.Sum.avoids (sum : Resource.Sum scale resources total)
    (avoids : ∀ r ∈ resources, r.Avoids block) : total.Avoids block := by
  induction sum with
  | nil => intro key _; exact ⟨rfl, rfl⟩
  | @cons first rest total others joined sum ih =>
    have firstAvoids := avoids first (by simp)
    have restAvoids := ih (fun r member => avoids r (by simp [member]))
    intro key same
    obtain ⟨fp, fs⟩ := firstAvoids key same
    obtain ⟨rp, rs⟩ := restAvoids key same
    simp [joined.phases.2, joined.sync.2, TokenMap.union, fp, fs, rp, rs]

theorem BlockWitness.avoids (b : BlockWitness scale table grid Q R bound)
    (different : b.index.val ≠ block) : b.owned.Avoids block := by
  apply b.summed.avoids
  intro r member
  obtain ⟨p, memp, rfl⟩ := List.mem_map.mp member
  have memberKey : p.key ∈ b.participants.map Participant.key := List.mem_map.mpr ⟨p, memp, rfl⟩
  rw [b.layout] at memberKey
  obtain ⟨t, _, eq⟩ := List.mem_map.mp memberKey
  intro key same
  apply p.tokens key
  intro eqKey
  have keyBlock := congrArg ThreadKey.block eq
  simp only at keyBlock
  rw [← eqKey, same] at keyBlock
  exact different keyBlock

/-- The whole grid, including an unchanged caller frame. -/
structure GridWitness (scale : PermissionScale) (table : BarrierTable) (grid : Grid)
    (Q : ThreadKey → Assertion) (R : ThreadKey → ReturnAssertion)
    (bound : Nat) (frame : Resource) where
  blocks : List (BlockWitness scale table grid Q R bound)
  layout : blocks.map BlockWitness.index = List.finRange grid.blockCount
  total : Resource
  summed : Resource.Sum scale (blocks.map BlockWitness.owned ++ [frame]) total

def GridWitness.states (g : GridWitness scale table grid Q R bound frame) : List (List ThreadState) :=
  g.blocks.map BlockWitness.states

def GridWitness.measure (g : GridWitness scale table grid Q R bound frame) : Nat :=
  (g.blocks.map BlockWitness.measure).sum

/-- Every ordinary scheduler transition preserves the entire resource sum. -/
theorem GridWitness.thread (g : GridWitness scale table grid Q R bound frame)
    (shape : g.states = before ++ (left ++ active :: right) :: after)
    (concrete : g.total.memory.Realizes heap)
    (step : LocalStep active heap next final) :
    ∃ g' : GridWitness scale table grid Q R bound frame,
      g'.states = before ++ (left ++ next :: right) :: after ∧
      g'.total.memory.Realizes final ∧ g'.measure < g.measure ∧
      g'.total.credits ≤ g.total.credits := by
  obtain ⟨bs, b, cs, shape', hb, hs, hc⟩ := List.map_split_at shape
  have summed : Resource.Sum scale
      (bs.map BlockWitness.owned ++ b.owned :: (cs.map BlockWitness.owned ++ [frame])) g.total := by
    simpa [shape', List.map_append, List.append_assoc] using g.summed
  obtain ⟨outside, joined, rebuild⟩ := summed.replace_at
  obtain ⟨b', total', index, states, joined', concrete', smaller, credits, _, _⟩ :=
    b.step hs joined concrete step
  let g' : GridWitness scale table grid Q R bound frame :=
    ⟨bs ++ b' :: cs, by simpa [shape', index] using g.layout,
      total', by simpa [List.append_assoc] using rebuild _ _ joined'⟩
  refine ⟨g', ?_, concrete', ?_, credits⟩
  · simp [g', GridWitness.states, hb, hc, states]
  · simp only [GridWitness.measure, g', shape', List.map_append, List.map_cons,
      List.nat_sum_append, List.sum_cons]
    omega

/-- F.4's collective case also preserves every other block and the caller frame. -/
theorem GridWitness.release {states resumed : List ThreadState} (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree)
    (shape : g.states = before ++ states :: after)
    (offers : AllOffer label states resumed)
    (concrete : g.total.memory.Realizes heap) :
    ∃ g' : GridWitness scale table grid Q R bound frame,
      g'.states = before ++ resumed :: after ∧
      g'.total.memory.Realizes heap ∧ g'.measure < g.measure ∧
      g'.total.credits = g.total.credits := by
  obtain ⟨bs, b, cs, shape', hb, hs, hc⟩ := List.map_split_at shape
  obtain ⟨phase, b', index, states', owned', smaller⟩ :=
    b.release valid (by simpa [hs] using offers) nonempty
  have nodup : (bs.map BlockWitness.index ++ b.index :: cs.map BlockWitness.index).Nodup := by
    have h : (g.blocks.map BlockWitness.index).Nodup := by
      rw [g.layout]; exact List.finRange_nodup _
    simpa [shape'] using h
  have different : ∀ other ∈ bs ++ cs, other.index.val ≠ b.index.val := by
    intro other member same
    have equal : other.index = b.index := Fin.ext same
    rcases List.mem_append.mp member with member | member
    · have h := (List.pairwise_append.mp nodup).2.2
      exact h _ (List.mem_map.mpr ⟨other, member, equal⟩) _ (by simp) rfl
    · have h := (List.nodup_cons.mp (List.pairwise_append.mp nodup).2.1).1
      exact h (List.mem_map.mpr ⟨other, member, equal⟩)
  have bsUnchanged : (bs.map BlockWitness.owned).map (fun r => r.release b.index.val phase) =
      bs.map BlockWitness.owned := by
    simp only [List.map_map, Function.comp_def]
    apply List.map_congr_left
    intro other member
    exact (other.avoids (different other (by simp [member]))).release_eq
  have csUnchanged : (cs.map BlockWitness.owned).map (fun r => r.release b.index.val phase) =
      cs.map BlockWitness.owned := by
    simp only [List.map_map, Function.comp_def]
    apply List.map_congr_left
    intro other member
    exact (other.avoids (different other (by simp [member]))).release_eq
  have sum := g.summed.release (block := b.index.val) (nextPhase := phase)
  rw [shape'] at sum
  simp only [List.map_append, List.map_cons, List.map_nil] at sum
  rw [bsUnchanged, csUnchanged, Resource.release_tokenFree free, ← owned'] at sum
  let g' : GridWitness scale table grid Q R bound frame :=
    ⟨bs ++ b' :: cs, by simpa [shape', index] using g.layout,
      _, by simpa [List.append_assoc] using sum⟩
  refine ⟨g', ?_, concrete, ?_, rfl⟩
  · simp [g', GridWitness.states, hb, hc, states']
  · simp only [GridWitness.measure, g', shape', List.map_append, List.map_cons,
      List.nat_sum_append, List.sum_cons]
    omega


theorem BlockWitness.no_abort (b : BlockWitness scale table grid Q R bound) :
    ThreadState.abort ∉ b.states := by
  intro member
  obtain ⟨p, _, eq⟩ := List.mem_map.mp member
  have proof := p.proof
  rw [eq] at proof
  exact proof.no_abort

theorem GridWitness.no_abort (g : GridWitness scale table grid Q R bound frame)
    (shape : g.states = before ++ (left ++ .abort :: right) :: after) : False := by
  obtain ⟨_, b, _, _, _, states, _⟩ := List.map_split_at shape
  apply b.no_abort
  simp [states]

theorem BlockWitness.progress (b : BlockWitness scale table grid Q R bound)
    (nonempty : 0 < grid.threadsPerBlock)
    (normalExit : ∀ key s r, Q key s r → r.sync key = some [])
    (returnExit : ∀ key values r, R key values r → r.sync key = some [])
    (joined : Resource.Join scale b.owned outside total)
    (concrete : total.memory.Realizes heap) :
    (∃ results : List Outcome, b.states = results.map ThreadState.done) ∨
    (∃ t ∈ b.states, ∃ next final, LocalStep t heap next final) ∨
    (∃ label resumed, AllOffer label b.states resumed) := by
  have states : (List.finRange grid.threadsPerBlock).map (fun t => (b.get t).state) = b.states := by
    simpa [List.map_map, Function.comp_def, BlockWitness.states] using congrArg (List.map Participant.state) b.get_all
  have resources : (List.finRange grid.threadsPerBlock).map (fun t => (b.get t).owned) =
      b.participants.map Participant.owned := by
    simpa [List.map_map, Function.comp_def] using congrArg (List.map Participant.owned) b.get_all
  have proofs : ∀ t, ThreadProof scale table ⟨b.index.val, t.val⟩ (b.get t).state
      (b.get t).owned (Q ⟨b.index.val, t.val⟩) (R ⟨b.index.val, t.val⟩) := by
    intro t; simpa [← b.get_key t] using (b.get t).proof
  obtain ⟨next, step⟩ := block_progress nonempty (fun t => (b.get t).state)
    (fun t => (b.get t).owned) (fun t => Q ⟨b.index.val, t.val⟩)
    (fun t => R ⟨b.index.val, t.val⟩) proofs
    (fun t => normalExit _) (fun t => returnExit _)
    (by rw [resources]; exact b.summed) joined concrete
  have enabled := step.enabled
  simp only [Block.Finished] at enabled
  rw [states] at enabled
  rcases enabled with step | offers | abort | finished
  · exact .inr (.inl step)
  · exact .inr (.inr offers)
  · exact False.elim (b.no_abort abort)
  · exact .inl finished

/-- Progress is for the operational scheduler, including blocks that already finished. -/
theorem GridWitness.progress (g : GridWitness scale table grid Q R bound frame)
    (nonempty : 0 < grid.threadsPerBlock)
    (normalExit : ∀ key s r, Q key s r → r.sync key = some [])
    (returnExit : ∀ key values r, R key values r → r.sync key = some [])
    (concrete : g.total.memory.Realizes heap) (caller : State) :
    ∃ next final, LocalStep (.parallel g.states caller) heap next final := by
  classical
  by_cases advances : ∃ b ∈ g.blocks,
      (∃ t ∈ b.states, ∃ next final, LocalStep t heap next final) ∨
      (∃ label resumed, AllOffer label b.states resumed)
  · obtain ⟨b, member, advance⟩ := advances
    obtain ⟨before, after, shape, _⟩ := List.eq_append_cons_of_mem member
    rcases advance with ⟨t, member, next, final, step⟩ | ⟨label, resumed, offers⟩
    · obtain ⟨left, right, threads, _⟩ := List.eq_append_cons_of_mem member
      refine ⟨.parallel (before.map BlockWitness.states ++ (left ++ next :: right) :: after.map BlockWitness.states) caller, final, ?_⟩
      simpa only [GridWitness.states, shape, List.map_append, List.map_cons, threads] using
        LocalStep.parallelThread (before.map BlockWitness.states) (after.map BlockWitness.states)
          left right (caller := caller) step
    · have hne : b.states ≠ [] := by
        intro eq; have h := congrArg List.length eq
        simp [BlockWitness.states, b.length] at h; omega
      have hne' : resumed ≠ [] := by
        intro eq; have h := offers.length
        simp [eq, BlockWitness.states, b.length] at h; omega
      refine ⟨.parallel (before.map BlockWitness.states ++ resumed :: after.map BlockWitness.states) caller, heap, ?_⟩
      simpa only [GridWitness.states, shape, List.map_append, List.map_cons] using
        LocalStep.parallelRelease (before.map BlockWitness.states) (after.map BlockWitness.states)
          (caller := caller) offers hne hne'
  · have finished : ∀ b ∈ g.blocks, ∃ results : List Outcome, b.states = results.map ThreadState.done := by
      intro b member
      obtain ⟨outside, joined⟩ := g.summed.member_frame (by
        apply List.mem_append_left
        exact List.mem_map.mpr ⟨b, member, rfl⟩)
      rcases b.progress nonempty normalExit returnExit joined concrete with finished | advances'
      · exact finished
      · exact False.elim (advances ⟨b, member, advances'⟩)
    have assemble : ∀ bs : List (BlockWitness scale table grid Q R bound),
        (∀ b ∈ bs, ∃ results : List Outcome, b.states = results.map ThreadState.done) →
        ∃ results : List (List Outcome), bs.map BlockWitness.states = results.map (List.map ThreadState.done) := by
      intro bs
      induction bs with
      | nil => intro _; exact ⟨[], rfl⟩
      | cons b bs ih =>
        intro h
        obtain ⟨results, first⟩ := h b (by simp)
        obtain ⟨rest, tail⟩ := ih (fun b member => h b (by simp [member]))
        exact ⟨results :: rest, by simp [first, tail]⟩
    obtain ⟨results, shape⟩ := assemble g.blocks finished
    refine ⟨.done (.normal caller), heap, ?_⟩
    simpa only [GridWitness.states, shape] using LocalStep.parallelDone results (caller := caller) (heap := heap)

/-- F.4: all nonterminal scheduler steps preserve the invariant and decrease its measure. -/
theorem GridWitness.preservation (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (concrete : g.total.memory.Realizes heap)
    (step : LocalStep (.parallel g.states caller) heap next final) :
    (next = .done (.normal caller) ∧ final = heap ∧
      ∃ results : List (List Outcome), g.states = results.map (List.map ThreadState.done)) ∨
    ∃ g' : GridWitness scale table grid Q R bound frame,
      next = .parallel g'.states caller ∧ g'.total.memory.Realizes final ∧ g'.measure < g.measure ∧
      g'.total.credits ≤ g.total.credits := by
  generalize sourceEq : ThreadState.parallel g.states caller = source at step
  cases step with
  | parallelThread before after left right step =>
    obtain ⟨shape, rfl⟩ := ThreadState.parallel.inj sourceEq
    obtain ⟨g', shape', concrete', smaller, credits⟩ := g.thread shape concrete step
    exact .inr ⟨g', congrArg (fun states => ThreadState.parallel states caller) shape'.symm,
      concrete', smaller, by omega⟩
  | parallelRelease before after offers _ _ =>
    obtain ⟨shape, rfl⟩ := ThreadState.parallel.inj sourceEq
    obtain ⟨g', shape', concrete', smaller, credits⟩ := g.release valid nonempty free shape offers concrete
    exact .inr ⟨g', congrArg (fun states => ThreadState.parallel states caller) shape'.symm,
      concrete', smaller, by omega⟩
  | parallelAbort before after left right =>
    exact False.elim (g.no_abort (ThreadState.parallel.inj sourceEq).1)
  | parallelDone results =>
    obtain ⟨shape, rfl⟩ := ThreadState.parallel.inj sourceEq
    exact .inl ⟨rfl, rfl, results, shape⟩
  | _ => cases sourceEq

/-- F.5: every scheduler choice terminates with all thread exit policies established. -/
theorem GridWitness.sound (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree)
    (normalExit : ∀ key s r, Q key s r → r.sync key = some [])
    (returnExit : ∀ key values r, R key values r → r.sync key = some [])
    (concrete : g.total.memory.Realizes heap) (caller : State)
    (budget : g.total.credits ≤ credits) :
    Total (fun result final => result = .normal caller ∧
      ∃ g' : GridWitness scale table grid Q R bound frame,
        g'.total.memory.Realizes final ∧ g'.total.credits ≤ credits ∧
        ∃ results : List (List Outcome), g'.states = results.map (List.map ThreadState.done))
      (.parallel g.states caller) heap := by
  generalize measureEq : g.measure = measure
  induction measure using Nat.strongRecOn generalizing g heap with
  | ind measure ih =>
    refine Total.step (g.progress nonempty normalExit returnExit concrete caller) ?_
    intro next final step
    rcases g.preservation valid nonempty free concrete step with ⟨rfl, rfl, results, finished⟩ |
        ⟨g', rfl, concrete', smaller, spent⟩
    · exact .done ⟨rfl, g, concrete, budget, results, finished⟩
    · exact ih g'.measure (by omega) g' concrete' (by omega) rfl


/-- Read the asserted exit policy from a completed participant. -/
theorem BlockWitness.exits (b : BlockWitness scale table grid Q R bound)
    (finished : ∃ results : List Outcome, b.states = results.map ThreadState.done)
    (member : p ∈ b.participants) :
    ∃ result, p.state = .done result ∧
      match result with
      | .normal s => Q p.key s p.owned
      | .returned values => R p.key values p.owned := by
  obtain ⟨results, shape⟩ := finished
  have hm : p.state ∈ b.states := List.mem_map.mpr ⟨p, member, rfl⟩
  rw [shape] at hm
  obtain ⟨result, _, eq⟩ := List.mem_map.mp hm
  have proof := p.proof
  rw [← eq] at proof
  refine ⟨result, eq.symm, ?_⟩
  cases result <;> exact proof.finished

theorem Resource.Sum.expand {keys : List α} {resources : α → List Resource}
    {totals : α → Resource} (sum : Resource.Sum scale (keys.map totals) total)
    (parts : ∀ key ∈ keys, Resource.Sum scale (resources key) (totals key)) :
    Resource.Sum scale (keys.flatMap resources) total := by
  induction keys generalizing total with
  | nil => exact sum
  | cons key keys ih =>
    cases sum with
    | cons joined rest =>
      exact (parts key (by simp)).append
        (ih rest (fun key member => parts key (by simp [member]))) joined

theorem GridWitness.participants_sum (g : GridWitness scale table grid Q R bound frame) :
    Resource.Sum scale
      ((g.blocks.flatMap BlockWitness.participants).map Participant.owned ++ [frame]) g.total := by
  obtain ⟨a, b, blocks, rest, joined⟩ := g.summed.split_append
  have expanded := blocks.expand (fun block _ => block.summed)
  simpa [List.map_flatMap] using expanded.append rest joined

/-- Distinct scheduled participants cannot race, including across different blocks. -/
theorem GridWitness.race_free (g : GridWitness scale table grid Q R bound frame)
    (shape : g.blocks.flatMap BlockWitness.participants = before ++ writer :: between ++ reader :: after)
    (write : EnabledAccess writer.state address true)
    (access : EnabledAccess reader.state address writing) : False := by
  have summed := g.participants_sum
  rw [shape] at summed
  simp only [List.map_append, List.map_cons, List.append_assoc] at summed
  have wvalid := summed.valid_members writer.owned (by simp)
  have rvalid := summed.valid_members reader.owned (by simp)
  obtain ⟨v, share, hv, _, full⟩ := writer.proof.access_owned wvalid write
  obtain ⟨w, other, hw, _, _⟩ := reader.proof.access_owned rvalid access
  rw [full rfl] at hv
  apply Resource.Sum.no_write_read (before := before.map Participant.owned)
    (between := between.map Participant.owned)
    (after := after.map Participant.owned ++ [frame]) (total := g.total) _ hv hw
  simpa [List.append_assoc] using summed


/-- The same ownership contradiction when the writer occurs later in the grid. -/
theorem GridWitness.race_free_reverse (g : GridWitness scale table grid Q R bound frame)
    (shape : g.blocks.flatMap BlockWitness.participants = before ++ reader :: between ++ writer :: after)
    (access : EnabledAccess reader.state address reading)
    (write : EnabledAccess writer.state address true) : False := by
  have summed := g.participants_sum
  rw [shape] at summed
  simp only [List.map_append, List.map_cons, List.append_assoc] at summed
  have wvalid := summed.valid_members writer.owned (by simp)
  have rvalid := summed.valid_members reader.owned (by simp)
  obtain ⟨v, share, hv, _, full⟩ := writer.proof.access_owned wvalid write
  obtain ⟨w, other, hw, positive, _⟩ := reader.proof.access_owned rvalid access
  rw [full rfl] at hv
  have amount := summed.memory.amount address
  simp only [List.map_append, List.map_cons, List.map_map, Function.comp_def, List.nat_sum_append,
    List.sum_cons, hv, hw, OwnedCell.amount, Option.map_some, Option.getD_some] at amount
  have bounded : OwnedCell.amount (g.total.memory address) ≤ scale.denominator := by
    cases found : g.total.memory address with
    | none => simp [OwnedCell.amount]
    | some cell => exact (summed.valid.memory.2 address cell found).2
  simp only [OwnedCell.amount] at bounded
  omega

/-- The invariant also applies to the standalone grid scheduler used by the runtime API. -/
def GridInvariant (scale : PermissionScale) (table : BarrierTable) (grid : Grid)
    (Q : ThreadKey → Assertion) (R : ThreadKey → ReturnAssertion)
    (bound : Nat) (frame : Resource) (credits : Nat) : GridState → Prop
  | .running states heap => ∃ g : GridWitness scale table grid Q R bound frame,
      g.states = states ∧ g.total.memory.Realizes heap ∧ g.total.credits ≤ credits
  | .finished results heap => ∃ g : GridWitness scale table grid Q R bound frame,
      g.states = results.map (List.map ThreadState.done) ∧
      g.total.memory.Realizes heap ∧ g.total.credits ≤ credits
  | .abort => False

theorem GridInvariant.step
    (invariant : GridInvariant scale table grid Q R bound frame credits first)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (step : GridStep first next) :
    GridInvariant scale table grid Q R bound frame credits next := by
  cases step with
  | @advance first caller heap last final step =>
    obtain ⟨g, shape, concrete, budget⟩ := invariant
    rw [← shape] at step
    rcases g.preservation valid nonempty free concrete step with ⟨impossible, _⟩ |
        ⟨g', eq, concrete', _, spent⟩
    · cases impossible
    · have states := (ThreadState.parallel.inj eq).1
      exact ⟨g', states.symm, concrete', Nat.le_trans spent budget⟩
  | fault step =>
    obtain ⟨g, shape, concrete, _⟩ := invariant
    rw [← shape] at step
    rcases g.preservation valid nonempty free concrete step with ⟨impossible, _⟩ |
        ⟨_, impossible, _⟩ <;> cases impossible
  | finish results => exact invariant

/-- F.4: every finite execution prefix retains the certified ownership and continuations. -/
theorem GridInvariant.trace
    (invariant : GridInvariant scale table grid Q R bound frame credits first)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (trace : GridSteps first last) :
    GridInvariant scale table grid Q R bound frame credits last := by
  induction trace with
  | refl => exact invariant
  | cons step rest ih => exact ih (invariant.step valid nonempty free step)

theorem GridInvariant.no_fault
    (invariant : GridInvariant scale table grid Q R bound frame credits first)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (trace : GridSteps first .abort) : False :=
  invariant.trace valid nonempty free trace

theorem GridInvariant.no_deadlock
    (invariant : GridInvariant scale table grid Q R bound frame credits state)
    (nonempty : 0 < grid.threadsPerBlock)
    (normalExit : ∀ key s r, Q key s r → r.sync key = some [])
    (returnExit : ∀ key values r, R key values r → r.sync key = some []) :
    ¬ state.Deadlocked := by
  rintro ⟨⟨states, heap, rfl⟩, stuck⟩
  obtain ⟨g, rfl, concrete, _⟩ := invariant
  obtain ⟨next, final, step⟩ := g.progress nonempty normalExit returnExit concrete (fun _ => 0)
  apply stuck
  generalize sourceEq : ThreadState.parallel g.states (fun _ => 0) = source at step
  cases step with
  | parallelThread before after left right inner =>
    obtain ⟨shape, caller⟩ := ThreadState.parallel.inj sourceEq
    exact ⟨_, .advance (by simpa [shape] using LocalStep.parallelThread before after left right (caller := fun _ => 0) inner)⟩
  | parallelRelease before after offers hne hne' =>
    obtain ⟨shape, caller⟩ := ThreadState.parallel.inj sourceEq
    exact ⟨_, .advance (by simpa [shape] using LocalStep.parallelRelease before after (caller := fun _ => 0) offers hne hne')⟩
  | parallelAbort before after left right =>
    exact False.elim (g.no_abort (ThreadState.parallel.inj sourceEq).1)
  | parallelDone results =>
    obtain ⟨shape, _⟩ := ThreadState.parallel.inj sourceEq
    exact ⟨_, by simpa [shape] using GridStep.finish results (heap := heap)⟩
  | _ => cases sourceEq


/-- Each standalone scheduler step either completes the grid or decreases the same measure. -/
theorem GridWitness.scheduler_step (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (concrete : g.total.memory.Realizes heap)
    (step : GridStep (.running g.states heap) next) :
    (∃ results final, next = .finished results final) ∨
    ∃ g' : GridWitness scale table grid Q R bound frame, ∃ final,
      next = .running g'.states final ∧ g'.total.memory.Realizes final ∧ g'.measure < g.measure := by
  generalize sourceEq : GridState.running g.states heap = source at step
  cases step with
  | advance step =>
    obtain ⟨shape, rfl⟩ := GridState.running.inj sourceEq
    rw [← shape] at step
    rcases g.preservation valid nonempty free concrete step with ⟨impossible, _⟩ |
        ⟨g', eq, concrete', smaller, _⟩
    · cases impossible
    · exact .inr ⟨g', _, congrArg (fun states => GridState.running states _) (ThreadState.parallel.inj eq).1,
        concrete', smaller⟩
  | fault step =>
    obtain ⟨shape, rfl⟩ := GridState.running.inj sourceEq
    rw [← shape] at step
    rcases g.preservation valid nonempty free concrete step with ⟨impossible, _⟩ |
        ⟨_, impossible, _⟩ <;> cases impossible
  | finish results => exact .inl ⟨_, _, rfl⟩

/-- F.5 for the standalone grid API: no infinite schedule is possible. -/
theorem GridWitness.no_divergence (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (concrete : g.total.memory.Realizes heap) :
    ¬ GridDiverges (.running g.states heap) := by
  generalize measureEq : g.measure = measure
  induction measure using Nat.strongRecOn generalizing g heap with
  | ind measure ih =>
    rintro ⟨execution, start, steps⟩
    have first := steps 0
    rw [start] at first
    rcases g.scheduler_step valid nonempty free concrete first with ⟨results, final, finished⟩ |
        ⟨g', final, next, concrete', smaller⟩
    · have impossible := steps 1
      rw [finished] at impossible
      cases impossible
    · apply ih g'.measure (by omega) g' concrete' rfl
      exact ⟨fun n => execution (n + 1), next, fun n => steps (n + 1)⟩

end CatenaLean
