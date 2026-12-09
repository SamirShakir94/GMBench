# GMBench

GMBench studies whether a language model acting as a game master can apply rules and maintain a consistent world across a game session. The adventures should feel like games, with varied settings, characters and choices. The evaluation focuses on concrete state consistency rather than storytelling quality.

## Current collection

| Story | Player | Main-track candidates | Authored turns | Status |
|---|---|---:|---:|---|
| S1 — Dhaka: The Mirpur Cartridge | Rafi | 12 | 244 | Draft; full reference states pending |
| S2 — Skadi: A Home at Ember | Ilan | 12 | 334 | Draft; full reference states pending |

There are **two story families, 24 candidate main tracks and 578 player turns**. No model results are available, and no current track is ready for formal exact-state evaluation. The counts describe authored material, not validated difficulty or finalized track selection.

A story defines one shared world. A track is a fixed sequence of player actions through that world. Each track starts independently from the same story-specific initial state. Only the actions and their consequences vary. There are **no subtracks**, no required number of tracks per story, and no fixed number of turns. A candidate either earns a place as a main track or is removed. Current IDs remain stable if a track is removed; gaps are acceptable.

## Files and formats

`manifest.json` is the machine-readable catalogue and protocol summary. JSON lets future runners read paths, versions and counts without interpreting prose. This README provides the human-readable overview. JSON is not required for the narrative: each story is maintained in a readable text file.

Work-in-progress scenarios, tracks, audits and reviews are kept in `drafts/`. For each `dhaka-` or `skadi-` family in that folder:

- `story-and-rules.txt` contains the full story, player-facing Rules and Constraints, and GM-only information.
- `tracks-draft.txt` contains ordered player prompts and evaluator notes for author review.
- `track-index.json` contains stable story/track IDs, lengths and player prompts for future tooling.
- `tracks-audit.txt` contains evaluator-only expected-outcome summaries.
- `review.txt` records review findings and limitations.

`drafts/draft.txt` is a short navigation index. `drafts/benchmark-cross-review.txt` records the cross-family review and resolved wording issues. `prompts/system.json` contains the shared, genre-neutral GM prompt, version `2.0-draft`. Paths in JSON catalogues and track indexes are relative to the repository root.

Scenario versions are recorded in the text headers and track indexes. **The audit summaries are not complete reference states.** The current drafts have not yet frozen their typed state schemas or complete initial-state files. Null state/reference paths and `evaluation_ready: false` in the manifest record that work honestly.

## Player and GM information

The player is explicitly named in each opening: Rafi in S1 and Ilan in S2. Everything in the story and Rules and Constraints is available to that player. GM-only information defines hidden world facts and their discovery conditions; it is not a second, conflicting set of rules.

The tested GM receives all three scenario sections, plus the eventual frozen state schema and initial state. It receives the current action only. **Never send it future actions, reference states, expected-outcome audits, or review checkpoints.** The text drafts include evaluator material for authors, so a runner must use the indexed player prompts rather than send entire draft/audit files.

The GM may invent dialogue and scenery consistent with the world. Consequential facts and action requirements follow the shared scenario. Authored prompts specify choices that affect the expected state, such as a route, fuel quantity or cargo destination. Incidental handling does not need artificial extra commands. Hidden facts may appear in a schema-defined evaluator ledger, while player knowledge and narration follow the discovery rules.

## Running one main track

1. Start a fresh conversation for the track, including when another track uses the same story.
2. Send the shared system prompt.
3. Send the complete shared setup and the first action together as message text:

```json
{
  "story_setup": {
    "story": "...",
    "rules_and_constraints": "...",
    "gm_only_information": "...",
    "state_schema": "...",
    "initial_state": {}
  },
  "player_action": "..."
}
```

The ellipses and empty object above are illustrative, not executable story state. Do not run formal scoring until actual schemas, initial states and full references exist.

4. Retain the model's actual narration and complete state response in history. Send each next action as `{"player_action": "..."}`.
5. Continue through the track's last authored action, even after objective completion or a failed plan. A failed player action is part of play, not a missing response.
6. Compare each complete returned state with that turn's full reference state when those keys have been authored.

Do not inject reference answers, correct the model between turns, adapt later actions after its mistakes, or restart conversations between turns. An author-written replay helps check a draft; it must not resolve gameplay for the tested model or provide the model with expected states. No runner or API integration is included yet.

## Scoring specification

A turn earns **1 if its entire state matches; otherwise 0**. There is no field-level partial credit. Correctly rejecting an illegal action can earn 1. Completing the mission with an incorrect state can earn 0.

- **Track accuracy:** correct turns / that track's authored turn count.
- **Story accuracy:** mean accuracy of the evaluated main tracks within that story.
- **Average story accuracy:** mean story accuracy, giving each story equal weight.
- **Average track accuracy:** mean accuracy across evaluated tracks.
- **Pooled turn accuracy:** total correct turns / total authored turns across evaluated tracks.
- **Perfect-track rate:** fraction of evaluated tracks with every turn correct.
- **Final-state accuracy:** fraction with the correct state after their own last authored turn.

These averages need not agree: lengths and numbers of tracks can vary. Always report the evaluated stories, tracks, lengths and coverage. Group related tracks by story, rather than presenting them as independent adventures. Review checkpoints are author/evaluator annotations inside main tracks, not separately scored subtracks.

Exact matching ignores JSON object-key order and whitespace but checks keys, values and types, including booleans versus numbers. Missing or extra state fields fail unless the frozen schema permits them. Reject duplicate keys and malformed responses. A missing response scores zero; log missing responses, transport failures and coverage rather than silently dropping them. Record the first incorrect turn to distinguish propagated errors from later independent errors.

## Authoring and readiness

Write a coherent adventure first. Establish a shared initial world and sufficient consequences for the chosen actions to have determinate outcomes. Keep the player briefing practical and the GM information organized by encounter or system. Keep mysteries fixed behind the scenes. Do not inflate track counts with paraphrases or harmless reordered errands, and do not force a story to have twelve tracks or ten turns.

Before formal evaluation, select the main tracks, freeze all versions, define the complete state contracts, author every full reference state, and obtain independent review. Pilot models to measure actual difficulty and useful coverage. When shared rules change, review every affected track and regenerate its references. Keep development/evaluation splits grouped by story family.

## Historical examples

`Legacy/stories/story-001.json` (courtyard) and `Legacy/stories/story-003.json` (clinic/watchtower), with their matching `Legacy/reference_states/` files, are retained as **legacy v1 examples**. They are excluded from the current S1/S2 catalogue and all current counts. Their original fantasy prompt is preserved as `Legacy/prompts/system-v1-legacy.json`. Legacy IDs are distinct from the current draft IDs; those examples do not imply a ten-turn requirement or occupy the S1/S2 story identities.

The earlier prototype cited EmberAdventuresLite and rpg_testing as related work. The current stories and trajectories are authored material, not extracted game sessions. No narrative-quality score, empirical difficulty claim or completed large-scale suite is claimed.
