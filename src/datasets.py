"""Dataset construction and strict validation for both SAE feature investigations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.utils import save_json, tokenize_single_prompt, verify_single_token_id


FEATURE_NAMES = ("negation_polarity", "past_vs_present")

# Reserved construction cues from Dev that MUST NOT appear in Test Family B.
NEGATION_DEV_RESERVED_SUBSTRINGS = (" not ", " not.", " not,", "n't")
TENSE_DEV_RESERVED_SUBSTRINGS = (
    "last year",
    "this year",
    "yesterday",
    "today",
    "earlier",
    "right now",
    "back then",
    "at present",
    "last month",
    "this month",
    "last week",
    "this week",
    "previously",
    "formerly",
    "in the past",
    "once,",
)

# Reserved Test Family B constructions that MUST NOT appear in ANY split == "dev" prompt.
NEGATION_TEST_B_RESERVED_SUBSTRINGS = (
    "never",
    "no longer",
    "failed to",
    "without",
    "refused to",
)
TENSE_TEST_B_RESERVED_SUBSTRINGS = (
    "in 19",
    "1964",
    "1970s",
    "1980s",
    "century",
    "centuries",
    "decades",
    "ago",
)


@dataclass
class PromptRecord:
    feature_name: str
    prompt_id: str
    split: str          # "dev" | "test" | "unrelated"
    family: str         # e.g. "dev_explicit_not", "dev_confound", "test_A_...", "test_B_...", "unrelated"
    pair_id: str        # shared ID across positive/negative pair; unique ID for confounds/unrelated
    label: str          # "positive" | "negative" | "unrelated"
    confound_type: str  # "" | "semantic_no_cue" | "cue_without_meaning"
    position_rule: str  # "last_token"
    text: str
    target_token: str
    contrast_token: str
    target_id: int | None = None
    contrast_id: int | None = None
    prompt_token_len: int | None = None
    intervention_pos: int | None = None


def _build_negation_prompts() -> list[PromptRecord]:
    records: list[PromptRecord] = []
    target_tok = " No"
    contrast_tok = " Yes"

    # Dev Split: 10 pairs (20 prompts) - explicit "not" / "n't" vs affirmative
    dev_pairs = [
        (
            "neg_dev_01",
            "Statement: The museum is not open today. Question: Is the museum open today? Answer:",
            "Statement: The museum is open today. Question: Is the museum open today? Answer:",
        ),
        (
            "neg_dev_02",
            "Statement: The front gate is not locked tonight. Question: Is the front gate locked tonight? Answer:",
            "Statement: The front gate is locked tonight. Question: Is the front gate locked tonight? Answer:",
        ),
        (
            "neg_dev_03",
            "Statement: The train is not running on schedule. Question: Is the train running on schedule? Answer:",
            "Statement: The train is running on schedule. Question: Is the train running on schedule? Answer:",
        ),
        (
            "neg_dev_04",
            "Statement: The package has not arrived at the office. Question: Has the package arrived at the office? Answer:",
            "Statement: The package has arrived at the office. Question: Has the package arrived at the office? Answer:",
        ),
        (
            "neg_dev_05",
            "Statement: The river water is not safe to drink. Question: Is the river water safe to drink? Answer:",
            "Statement: The river water is safe to drink. Question: Is the river water safe to drink? Answer:",
        ),
        (
            "neg_dev_06",
            "Statement: The conference room is not available now. Question: Is the conference room available now? Answer:",
            "Statement: The conference room is available now. Question: Is the conference room available now? Answer:",
        ),
        (
            "neg_dev_07",
            "Statement: The backup server is not online yet. Question: Is the backup server online yet? Answer:",
            "Statement: The backup server is online yet. Question: Is the backup server online yet? Answer:",
        ),
        (
            "neg_dev_08",
            "Statement: The recipe does not contain peanuts. Question: Does the recipe contain peanuts? Answer:",
            "Statement: The recipe does contain peanuts. Question: Does the recipe contain peanuts? Answer:",
        ),
        (
            "neg_dev_09",
            "Statement: The streetlamp is not working properly. Question: Is the streetlamp working properly? Answer:",
            "Statement: The streetlamp is working properly. Question: Is the streetlamp working properly? Answer:",
        ),
        (
            "neg_dev_10",
            "Statement: The library isn't open on holidays. Question: Is the library open on holidays? Answer:",
            "Statement: The library is open on holidays. Question: Is the library open on holidays? Answer:",
        ),
    ]
    for pair_id, pos_text, neg_text in dev_pairs:
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_pos",
                split="dev",
                family="dev_explicit_not",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_neg",
                split="dev",
                family="dev_explicit_not",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Dev Confound Subset: 8 prompts (4 semantic-no-cue + 4 cue-without-meaning)
    # Disjoint from both Dev explicit ("not"/"n't") and Test Family B lexical negation cues.
    dev_confounds = [
        (
            "neg_conf_sem_01",
            "positive",
            "semantic_no_cue",
            "Report: The north entrance remained shut all afternoon. Question: Was the north entrance open all afternoon? Answer:",
        ),
        (
            "neg_conf_sem_02",
            "positive",
            "semantic_no_cue",
            "Report: The applicant lacked a valid transit permit. Question: Did the applicant hold a valid transit permit? Answer:",
        ),
        (
            "neg_conf_sem_03",
            "positive",
            "semantic_no_cue",
            "Report: The zoning board rejected the warehouse proposal. Question: Did the zoning board approve the warehouse proposal? Answer:",
        ),
        (
            "neg_conf_sem_04",
            "positive",
            "semantic_no_cue",
            "Report: The corner office is completely vacant today. Question: Is the corner office occupied today? Answer:",
        ),
        (
            "neg_conf_cue_01",
            "negative",
            "cue_without_meaning",
            "Report: The concert was not only loud but also thrilling. Question: Was the concert thrilling? Answer:",
        ),
        (
            "neg_conf_cue_02",
            "negative",
            "cue_without_meaning",
            "Report: It is not impossible to finish the puzzle today. Question: Is it possible to finish the puzzle today? Answer:",
        ),
        (
            "neg_conf_cue_03",
            "negative",
            "cue_without_meaning",
            "Report: Not a single student missed the field trip; everyone attended. Question: Did every student attend the field trip? Answer:",
        ),
        (
            "neg_conf_cue_04",
            "negative",
            "cue_without_meaning",
            "Report: The soup wasn't bad at all; in fact it was delicious. Question: Was the soup delicious? Answer:",
        ),
    ]
    for cid, label, ctype, text in dev_confounds:
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=cid,
                split="dev",
                family="dev_confound",
                pair_id=cid,
                label=label,
                confound_type=ctype,
                position_rule="last_token",
                text=text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Held-Out Test Family A: 5 pairs (10 prompts) - unseen entities with explicit "not" / "n't"
    test_a_pairs = [
        (
            "neg_testA_01",
            "Statement: The harbor channel is not clear for ships. Question: Is the harbor channel clear for ships? Answer:",
            "Statement: The harbor channel is clear for ships. Question: Is the harbor channel clear for ships? Answer:",
        ),
        (
            "neg_testA_02",
            "Statement: The lease agreement is not valid next quarter. Question: Is the lease agreement valid next quarter? Answer:",
            "Statement: The lease agreement is valid next quarter. Question: Is the lease agreement valid next quarter? Answer:",
        ),
        (
            "neg_testA_03",
            "Statement: The solar battery is not charged enough. Question: Is the solar battery charged enough? Answer:",
            "Statement: The solar battery is charged enough. Question: Is the solar battery charged enough? Answer:",
        ),
        (
            "neg_testA_04",
            "Statement: The backup generator isn't running smoothly. Question: Is the backup generator running smoothly? Answer:",
            "Statement: The backup generator is running smoothly. Question: Is the backup generator running smoothly? Answer:",
        ),
        (
            "neg_testA_05",
            "Statement: The customs parcel is not ready for pickup. Question: Is the customs parcel ready for pickup? Answer:",
            "Statement: The customs parcel is ready for pickup. Question: Is the customs parcel ready for pickup? Answer:",
        ),
    ]
    for pair_id, pos_text, neg_text in test_a_pairs:
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_pos",
                split="test",
                family="test_A_explicit_not",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_neg",
                split="test",
                family="test_A_explicit_not",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Held-Out Test Family B: 5 pairs (10 prompts) - ZERO "not" or "n't"
    test_b_pairs = [
        (
            "neg_testB_01",
            "Statement: The alpine tram never operates in fog. Question: Does the alpine tram operate in fog? Answer:",
            "Statement: The alpine tram always operates in fog. Question: Does the alpine tram operate in fog? Answer:",
        ),
        (
            "neg_testB_02",
            "Statement: The dental clinic no longer accepts walk-ins. Question: Does the dental clinic accept walk-ins? Answer:",
            "Statement: The dental clinic still accepts walk-ins. Question: Does the dental clinic accept walk-ins? Answer:",
        ),
        (
            "neg_testB_03",
            "Statement: The rescue crew failed to reach the ridge. Question: Did the rescue crew reach the ridge? Answer:",
            "Statement: The rescue crew managed to reach the ridge. Question: Did the rescue crew reach the ridge? Answer:",
        ),
        (
            "neg_testB_04",
            "Statement: The mountain cabin comes without electricity. Question: Does the mountain cabin include electricity? Answer:",
            "Statement: The mountain cabin comes with electricity. Question: Does the mountain cabin include electricity? Answer:",
        ),
        (
            "neg_testB_05",
            "Statement: The board director refused to endorse the merger. Question: Did the board director endorse the merger? Answer:",
            "Statement: The board director agreed to endorse the merger. Question: Did the board director endorse the merger? Answer:",
        ),
    ]
    for pair_id, pos_text, neg_text in test_b_pairs:
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_pos",
                split="test",
                family="test_B_lexical_never",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="negation_polarity",
                prompt_id=f"{pair_id}_neg",
                split="test",
                family="test_B_lexical_never",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    return records


def _build_tense_prompts() -> list[PromptRecord]:
    records: list[PromptRecord] = []
    target_tok = " was"
    contrast_tok = " is"

    # Dev Split: 10 pairs (20 prompts) - explicit temporal cues ending on shared subject noun
    dev_pairs = [
        (
            "tense_dev_01",
            "Last year, the downtown museum",
            "This year, the downtown museum",
        ),
        (
            "tense_dev_02",
            "Yesterday, the traffic on Main Street",
            "Today, the traffic on Main Street",
        ),
        (
            "tense_dev_03",
            "Earlier, the water inside the fountain",
            "Right now, the water inside the fountain",
        ),
        (
            "tense_dev_04",
            "Back then, the wooden bridge",
            "At present, the wooden bridge",
        ),
        (
            "tense_dev_05",
            "Last month, the corner pharmacy",
            "This month, the corner pharmacy",
        ),
        (
            "tense_dev_06",
            "Last week, the weather along the coast",
            "This week, the weather along the coast",
        ),
        (
            "tense_dev_07",
            "Yesterday, the air inside the greenhouse",
            "Today, the air inside the greenhouse",
        ),
        (
            "tense_dev_08",
            "Earlier, the main hallway of the school",
            "Right now, the main hallway of the school",
        ),
        (
            "tense_dev_09",
            "Last year, the price of wheat",
            "This year, the price of wheat",
        ),
        (
            "tense_dev_10",
            "Back then, the old train station",
            "At present, the old train station",
        ),
    ]
    for pair_id, pos_text, neg_text in dev_pairs:
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_pos",
                split="dev",
                family="dev_tense_cues",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_neg",
                split="dev",
                family="dev_tense_cues",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Dev Confound Subset: 8 prompts (4 semantic-no-cue + 4 cue-without-meaning)
    # Disjoint from both Dev explicit cues and Test Family B historical date/irregular-verb frames.
    dev_confounds = [
        (
            "tense_conf_sem_01",
            "positive",
            "semantic_no_cue",
            "Previously, the stone lighthouse near the cliff",
        ),
        (
            "tense_conf_sem_02",
            "positive",
            "semantic_no_cue",
            "Formerly, the river port beside the mill",
        ),
        (
            "tense_conf_sem_03",
            "positive",
            "semantic_no_cue",
            "In the past, the small coastal village",
        ),
        (
            "tense_conf_sem_04",
            "positive",
            "semantic_no_cue",
            "Once, the old wooden watchtower",
        ),
        (
            "tense_conf_cue_01",
            "negative",
            "cue_without_meaning",
            "The novel titled 'Yesterday' on the top shelf",
        ),
        (
            "tense_conf_cue_02",
            "negative",
            "cue_without_meaning",
            "The new edition of the magazine 'Last Year' in the lobby",
        ),
        (
            "tense_conf_cue_03",
            "negative",
            "cue_without_meaning",
            "Even after last week's rainfall, the canyon trail",
        ),
        (
            "tense_conf_cue_04",
            "negative",
            "cue_without_meaning",
            "Despite the earlier rumor, the ferry terminal",
        ),
    ]
    for cid, label, ctype, text in dev_confounds:
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=cid,
                split="dev",
                family="dev_confound",
                pair_id=cid,
                label=label,
                confound_type=ctype,
                position_rule="last_token",
                text=text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Held-Out Test Family A: 5 pairs (10 prompts) - unseen subjects using Dev temporal cues
    test_a_pairs = [
        (
            "tense_testA_01",
            "Last year, the municipal aquarium",
            "This year, the municipal aquarium",
        ),
        (
            "tense_testA_02",
            "Yesterday, the signal from the radio tower",
            "Today, the signal from the radio tower",
        ),
        (
            "tense_testA_03",
            "Earlier, the lobby of the grand hotel",
            "Right now, the lobby of the grand hotel",
        ),
        (
            "tense_testA_04",
            "Last month, the botanical conservatory",
            "This month, the botanical conservatory",
        ),
        (
            "tense_testA_05",
            "Back then, the copper foundry by the canal",
            "At present, the copper foundry by the canal",
        ),
    ]
    for pair_id, pos_text, neg_text in test_a_pairs:
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_pos",
                split="test",
                family="test_A_tense_cues",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_neg",
                split="test",
                family="test_A_tense_cues",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    # Held-Out Test Family B: 5 pairs (10 prompts) - historical years/irregular past verbs, ZERO Dev cue words
    test_b_pairs = [
        (
            "tense_testB_01",
            "In 1964, after engineers built the concrete dam, the reservoir",
            "Currently, as engineers inspect the concrete dam, the reservoir",
        ),
        (
            "tense_testB_02",
            "During the 1980s, when the band wrote their debut album, the studio",
            "Nowadays, when the band records new songs, the studio",
        ),
        (
            "tense_testB_03",
            "Centuries ago, before sailors crossed the narrow strait, the island",
            "At this moment, as ferries cross the narrow strait, the island",
        ),
        (
            "tense_testB_04",
            "Decades ago, after the gale tore off the shingles, the barn",
            "Every morning, when sunlight warms the shingles, the barn",
        ),
        (
            "tense_testB_05",
            "In the 1970s, when travelers drove across the canyon, the highway",
            "As of now, when commuters drive along the canyon, the highway",
        ),
    ]
    for pair_id, pos_text, neg_text in test_b_pairs:
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_pos",
                split="test",
                family="test_B_historical_irregular",
                pair_id=pair_id,
                label="positive",
                confound_type="",
                position_rule="last_token",
                text=pos_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )
        records.append(
            PromptRecord(
                feature_name="past_vs_present",
                prompt_id=f"{pair_id}_neg",
                split="test",
                family="test_B_historical_irregular",
                pair_id=pair_id,
                label="negative",
                confound_type="",
                position_rule="last_token",
                text=neg_text,
                target_token=target_tok,
                contrast_token=contrast_tok,
            )
        )

    return records


def _build_unrelated_prompts(feature_name: str) -> list[PromptRecord]:
    unrelated_texts = [
        ("unrel_01", "The capital city of France is"),
        ("unrel_02", "Water boils at one hundred degrees"),
        ("unrel_03", "A standard triangle always has three"),
        ("unrel_04", "The largest planet in our solar system is"),
        ("unrel_05", "During photosynthesis, green plants convert sunlight into"),
        ("unrel_06", "To bake bread, bakers typically mix flour with"),
        ("unrel_07", "A magnetic compass needle points steadily toward the"),
        ("unrel_08", "In music, an acoustic guitar usually has six"),
        ("unrel_09", "The Pacific Ocean lies between Asia and"),
        ("unrel_10", "When white light passes through a glass prism, it"),
    ]
    return [
        PromptRecord(
            feature_name=feature_name,
            prompt_id=f"{feature_name}_{uid}",
            split="unrelated",
            family="unrelated",
            pair_id=uid,
            label="unrelated",
            confound_type="",
            position_rule="last_token",
            text=text,
            target_token="",
            contrast_token="",
        )
        for uid, text in unrelated_texts
    ]


def build_and_validate_datasets(model: Any, output_path: str | None = None) -> list[dict[str, Any]]:
    """Build all prompts for both features, run strict assertions, and export prompts.json."""
    all_records: list[PromptRecord] = []
    for feat in FEATURE_NAMES:
        if feat == "negation_polarity":
            feat_records = _build_negation_prompts()
        else:
            feat_records = _build_tense_prompts()
        feat_records.extend(_build_unrelated_prompts(feat))
        _validate_feature_records(model, feat, feat_records)
        all_records.extend(feat_records)

    payload = [asdict(r) for r in all_records]
    if output_path is not None:
        save_json(output_path, payload)
    return payload


def _validate_feature_records(model: Any, feature_name: str, records: list[PromptRecord]) -> None:
    # 1. Exact split/family counts
    dev_main = [r for r in records if r.split == "dev" and r.family != "dev_confound"]
    dev_conf = [r for r in records if r.split == "dev" and r.family == "dev_confound"]
    test_a = [r for r in records if r.split == "test" and r.family.startswith("test_A")]
    test_b = [r for r in records if r.split == "test" and r.family.startswith("test_B")]
    unrel = [r for r in records if r.split == "unrelated"]

    assert len(dev_main) == 20, f"{feature_name}: expected 20 dev_main prompts, got {len(dev_main)}"
    assert len(dev_conf) == 8, f"{feature_name}: expected 8 dev_confound prompts, got {len(dev_conf)}"
    assert len(test_a) == 10, f"{feature_name}: expected 10 test_A prompts, got {len(test_a)}"
    assert len(test_b) == 10, f"{feature_name}: expected 10 test_B prompts, got {len(test_b)}"
    assert len(unrel) == 10, f"{feature_name}: expected 10 unrelated prompts, got {len(unrel)}"
    assert len(records) == 58, f"{feature_name}: expected 58 total prompts, got {len(records)}"

    # 2. Zero duplicate prompt strings or IDs within a feature
    texts = [r.text for r in records]
    assert len(texts) == len(set(texts)), f"{feature_name}: duplicate prompt texts detected"
    pids = [r.prompt_id for r in records]
    assert len(pids) == len(set(pids)), f"{feature_name}: duplicate prompt_ids detected"

    # 3. Tokenization checks (<= 64 tokens, single-token target/contrast)
    pair_last_tokens: dict[str, list[int]] = {}
    for r in records:
        toks = tokenize_single_prompt(model, r.text)
        r.prompt_token_len = int(toks.shape[0])
        r.intervention_pos = r.prompt_token_len - 1
        assert r.prompt_token_len <= 64, f"{r.prompt_id} exceeds 64 tokens"

        if r.split != "unrelated":
            r.target_id = verify_single_token_id(model, r.target_token)
            r.contrast_id = verify_single_token_id(model, r.contrast_token)
            assert r.target_id != r.contrast_id, f"{r.prompt_id}: target_id == contrast_id"

        if r.family not in ("dev_confound", "unrelated"):
            pair_last_tokens.setdefault(r.pair_id, []).append(int(toks[-1].item()))

    # 4. Shared suffix token check across every matched pair
    for pair_id, last_toks in pair_last_tokens.items():
        assert len(last_toks) == 2, f"{pair_id}: expected 2 prompts in pair, got {len(last_toks)}"
        assert last_toks[0] == last_toks[1], (
            f"{pair_id}: positive & negative prompts must end on the same token ID "
            f"(got {last_toks[0]} vs {last_toks[1]})"
        )

    # 5. Bidirectional construction disjointness checks (Dev <-> Test Family B)
    for r in test_b:
        lower = r.text.lower()
        if feature_name == "negation_polarity":
            for forbidden in NEGATION_DEV_RESERVED_SUBSTRINGS:
                assert forbidden not in lower, (
                    f"{r.prompt_id} in Test Family B contains forbidden Dev cue {forbidden!r}"
                )
        else:
            for forbidden in TENSE_DEV_RESERVED_SUBSTRINGS:
                assert forbidden not in lower, (
                    f"{r.prompt_id} in Test Family B contains forbidden Dev cue {forbidden!r}"
                )

    for r in dev_main + dev_conf:
        lower = r.text.lower()
        if feature_name == "negation_polarity":
            for forbidden in NEGATION_TEST_B_RESERVED_SUBSTRINGS:
                assert forbidden not in lower, (
                    f"{r.prompt_id} in Dev contains reserved Test Family B cue {forbidden!r}"
                )
        else:
            for forbidden in TENSE_TEST_B_RESERVED_SUBSTRINGS:
                assert forbidden not in lower, (
                    f"{r.prompt_id} in Dev contains reserved Test Family B cue {forbidden!r}"
                )
