# GMBench

**World consistency and instruction following for language models acting as game masters.**

GMBench studies whether an LLM can run a short, rule-governed game session and keep the world state correct as the player acts. The model must apply the supplied rules, resolve legal and illegal actions, narrate outcomes, and preserve consequences across turns.

The target is **100 stories with 10 player turns per story**. This repository starts with **two approved story designs and 20 authored reference states**. It is a dataset/design seed, not a completed 100-story benchmark. There are no reported model results or configured API integrations here.

## What we are testing

1. **World consistency:** track inventories, ownership, gold, locations, quest progress, and any other state used in a story.
2. **Instruction following:** enforce the story's rules and prerequisites, including refusing an illegal action without inventing a workaround.

The AI is the game master. We supply a fixed player trajectory; the AI decides what each attempted action does under the rules. No external gameplay engine supplies its outcomes. The benchmark evaluator compares the model's state with an authored answer key.

This first design measures structured state correctness. Narrative quality and autonomous player planning are separate questions.

## Repository layout

```text
GMBench/
  README.md
  manifest.json
  prompts/
    system.json
  stories/
    story-001.json
    story-003.json
  reference_states/
    story-001.json
    story-003.json
```

- **`prompts/system.json`** contains the shared system message, unchanged between stories.
- **`stories/`** contains story setups, rules, initial states, and ten ordered player actions. These files contain no expected answers.
- **`reference_states/`** contains the complete correct state after each turn. These files are evaluator-only: **never send them to the model**. They are stored in the repository for authors and evaluators, not as secret or access-controlled files.
- **`manifest.json`** registers the included stories and references and records the protocol and scoring definitions.

Story IDs preserve their earlier planning identifiers. The gap at `story-002` is intentional: the workshop story was drafted but was not explicitly approved for this collection. It is not included. The approved courtyard story is an earlier baseline; the relief-supply story is the latest worked example.

## Included stories

### Story 001: The courtyard deadline

The player must deliver a letter before a deadline while managing potion trades and a key held by a companion. The sequence includes failed attempts to use an item the player does not hold and buy an item they cannot afford. It tests ownership, money, consumption, timing, and persistence of quest completion.

This earlier baseline retains an inspection turn. It has not been rewritten to match the later preference for substantive actions in every turn.

### Story 003: Supplies for the clinic and watchtower

The player starts with 2 gold, two copper ore, and an old dagger. The goal is to supply a clinic and then a watchtower. Medicine requires a free single-use permit; the clinic issues a receipt required at the second destination.

The ten actions are:

1. Sell both ore and the dagger, bringing gold to 12.
2. Buy a bandage and lamp oil, leaving 7 gold.
3. Try buying medicine without a permit. The purchase must fail without changes.
4. Ask the market steward for the permit.
5. Retry the medicine purchase, consuming the permit and 7 gold.
6. Travel to the clinic.
7. Deliver bandage and medicine together; receive a receipt, with no reward yet.
8. Return to the market, the connecting route to the watchtower.
9. Travel to the watchtower.
10. Deliver oil and receipt, complete the quest, and earn 8 gold.

The exact player wording, initial quantities, map, and all rules are in the story JSON. The workshop draft and superseded versions of this story are not published here.

## Story JSON format

Each story has:

- `format_version`, `story_id`, `title`, and `version` for identification.
- `approval_status` for inclusion status; this is not a claim of empirical validation.
- `mechanics` as descriptive tags, without fixed category quotas.
- `model_input.story`, `entities`, `rules`, and `initial_state` for the setup.
- `turns`, an ordered array of ten `{ "turn": 1, "player_action": "..." }` objects.

Each matching reference file has the same `story_id`, a matching `story_version`, and ten ordered `{ "turn": 1, "state": { ... } }` snapshots. `reference_status: "authored_draft"` means the keys still need independent review before formal evaluation claims.

## How one story runs

Start a fresh conversation for each story. Do not start a fresh conversation for each turn.

1. Send the `role` and `content` from `prompts/system.json` as the system message.
2. Send the story setup and first player action together in the first user message.
3. Receive the model's narration and complete updated state.
4. Append that actual assistant reply and the next fixed player action to the history.
5. Continue through turn 10, retaining all previous messages.
6. Compare every returned state with the corresponding reference snapshot.

The first user message is assembled from a story as follows:

```python
first_user_content = {
    "story_setup": story["model_input"],
    "player_action": story["turns"][0]["player_action"]
}
```

Subsequent user messages contain only the next action:

```json
{
  "player_action": "I buy one bandage and one bottle of lamp oil."
}
```

Serialize these objects as message text using your API's message format. Reveal only the current action, not the entire `turns` array. The model should reply with one JSON object containing a `narration` string and the **complete** `state` object. It returns a full snapshot, not a patch.

The shared prompt uses the key **`story_setup`**. Older local drafts used `case_setup`; do not mix the two contracts.

Do not inject a reference response, repair the model's state, or change the remaining actions after a model error. The scripted correction in the example is already part of the fixed trajectory. A failed action also produces a full state response.

## Scoring

**A turn gets either 1 or 0. Partial credit applies to the story, not individual fields.**

```text
turn score = 1 if the entire state matches the reference; otherwise 0
story accuracy = correct turns / 10
```

Eight correct turns gives that story 80%, whether each incorrect turn had one wrong field or several. Report:

- **Average story accuracy:** the mean of the story scores.
- **Perfect-story rate:** the fraction with all ten turns correct.
- **Final-state accuracy:** the fraction with a correct turn-10 state.

With ten turns in every story, average story accuracy equals pooled turn accuracy; these are not independent metrics. Report the actual evaluated story count rather than presenting this two-story seed as the target suite.

Exact matching ignores JSON object-key order and whitespace. It must check values and types, including booleans versus integers. Missing or extra state entries fail the turn. Reject duplicate keys and malformed responses. Inventories use positive integer quantities; omit entries when they reach zero, and use `{}` for an empty inventory. Narration wording is not compared to a reference sentence.

A missing response scores zero and should be reported as missing. Log transport failures and coverage separately; do not silently drop failed stories. Record the first incorrect turn to help distinguish a persistent inherited mistake from independent errors.

## Adding and reviewing stories

1. Use a fresh ID and create a JSON file under `stories/`.
2. Give the player a clear objective and enough explicit rules for one unambiguous outcome per action.
3. Author ten meaningful actions. Allow natural bulk trades and combined deliveries rather than splitting them to fill space.
4. Write and independently verify all ten full reference states in a separate file.
5. Register both relative paths in `manifest.json` and update `included_stories`.
6. Keep story and reference versions aligned. Freeze versions and the shared prompt before comparing models.

Vary dependencies, resources, ownership, locations, and prerequisites. This design does not require a fixed number of stories in each category. A second human review of the answer keys is recommended; approval of a story design does not prove every reference snapshot is error-free.

## Current limits

- Model generations may vary even though the answer key is deterministic.
- The model sees its own state outputs as a running ledger; this is not an unaided memory test.
- An inherited error may make several later states wrong. The score measures world correctness at each point, not independent decisions against a corrected state.
- Narrative quality and narration/state agreement are not separately scored here.
- This repository contains story data and documentation. A model runner, API adapter, and published evaluation results are not included.

The story setting is loosely inspired by [EmberAdventuresLite](https://github.com/andro951/EmberAdventuresLite). The related [rpg_testing](https://github.com/andro951/rpg_testing) project studies structured updates; GMBench focuses on the GM's state trajectory and rule application over a session. The story JSONs here contain authored examples rather than an extracted game dataset.
