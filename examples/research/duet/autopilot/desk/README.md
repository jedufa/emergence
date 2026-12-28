# The decision desk

Open the generated Investigator.html in a local browser. All observations and visualizations travel with the file. The page has no attached compute or model. Review the strongest contrary result before choosing a comparison. The review action produces an editable decision file. Its note is data. The runner never evaluates the content as code. Save or export before closing the page.

Use the same record as an AI or terminal operator. Commands below work from the autopilot folder. Set BOOK to a completed campaign's review/book.json. Without --book the desk reads the five earlier guided and automatic examples from desk/example.json.

```sh
python3 -B -m desk --book "$BOOK" inbox
python3 -B -m desk --book "$BOOK" show "$CASE"
python3 -B -m desk --book "$BOOK" draft "$CASE" propose --groups 4 --note 'Compare matched branches and preserve failures.' > review.json
python3 -B -m desk --book "$BOOK" check review.json
python3 -B -m desk --book "$BOOK" record review.json "$LEDGER"
python3 -B -m desk --book "$BOOK" history "$LEDGER"
```

CASE is the stable ID shown in the inbox. LEDGER is the chosen directory for review decisions. The action may also be narrow, park or instrument. Omit groups for those actions. Reuse an identical submission safely. To amend a decision, read its latest ID from history and supply --after ID to draft. A static export from the original casebook creates a first review. A conflicting later export must be reconciled against the journal.

The operator and the AI can share these records. A proposed comparison has a complete arm list and a challenge-tick bound. The checker recomputes these from a trusted local casebook. A file digest detects edits to a snapshot and cannot authenticate the writer. Keep the casebook and ledger under operator control. Review actions schedule no work, transfer no money and grant no permission. A live campaign is launched separately with the local campaign runner.

## Fresh result files

The reader works directly from the validated casebook and includes a small fixture for development. It can render a fresh book independently of the live mission. Never merge cases from different books into one edition without preserving their scope.

```sh
python3 -B -m desk.render --book "$BOOK" --out Investigator.html
```

For completed single missions use `python3 -B -m desk.discover /path/to/Run1 --out book.json`. Use a simple alphanumeric output-directory name as the stable cohort label. This rechecks the mission before writing a new casebook. The optional digest-bound two-block observer is handled automatically by campaign.py. The optional historical compiler requires the private evidence archive.

## AI working agreement

1. Read the brief and honor its scope. State what changed and what observation could reverse it. Never treat a missing test as a failed test.
2. Ask for the case ID, controlled outcomes and strongest disconfirming row. Trace the provenance only as far as necessary. A repeated field is a paired context, not a new founding population.
3. Propose a permitted comparison with two distinguishable predictions. If none exists, ask for a new measurement with the instrument action. Prefer a tighter claim when the proposed experiment does not distinguish the rivals.
4. Save the decision, quote its ID and stop. No free text has execution authority. Starting another campaign requires a separate authorized invocation and new founder indices.

## Optional offline page verification

With Node.js 20+ available, set REVIEWDIR to a directory containing book.json and Investigator.html, then run the following command from the autopilot folder.

```sh
python3 -B -m desk.check_page "$REVIEWDIR"
```

The check validates the book revision and compares every HTML byte with a fresh render before executing any JavaScript. An offline Node DOM test double opens each case, compares the evidence export, navigates the coverage controls and tests search, budgets and all four review actions. The Python contract verifies each exported draft. This checks interaction logic only. It does not inspect pixels, authenticate the source evidence, write decisions or launch experiments.
