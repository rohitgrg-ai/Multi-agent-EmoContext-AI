"""Unit tests for the P5a negation-aware consistency check (evaluation code).   pytest eval/test_score_phase7.py

Examples are invented sentences in the same style as the system's explanations, not eval-set explanations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_phase7 import claims, inconsistent, legacy_inconsistent   # noqa: E402

LITERAL, SARCASTIC = False, True


def test_plural_negation_is_not_a_sarcasm_claim():
    text = "The tone is purely informational, with no signs of sarcasm or strong emotion."
    assert claims(text) == {"says_sarcastic": False, "says_literal": True}
    assert not inconsistent(text, LITERAL)
    assert legacy_inconsistent(text, LITERAL)


def test_distant_negation_within_window():
    text = "The sentiment is positive, and there are no emojis or obvious signs of sarcasm in the text."
    assert not inconsistent(text, LITERAL)


def test_other_negators():
    for text in ("The writer is not being sarcastic.", "It reads as sincere, without any sarcasm.",
                 "There is no indication of irony here.", "The post isn't ironic."):
        assert not claims(text)["says_sarcastic"], text


def test_explicit_claims_are_still_flagged_against_a_literal_reading():
    for text in ("The writer might be being sarcastic about the weekend.",
                 "The writer might be using an ironic tone when asking.",
                 "This is clearly sarcasm."):
        assert inconsistent(text, LITERAL), text


def test_negation_does_not_cross_a_sentence_break():
    assert inconsistent("There are no emojis. The writer is being sarcastic.", LITERAL)


def test_negation_outside_the_window_is_ignored():
    text = "There is no reason to doubt that this short and rather playful post is sarcastic."
    assert claims(text)["says_sarcastic"]


def test_affirming_phrases_are_not_negations():
    assert claims("There is no doubt the post is sarcastic.")["says_sarcastic"]


def test_negated_literal_word_is_not_a_literal_claim():
    text = "The thanks is not genuine."
    assert claims(text) == {"says_sarcastic": False, "says_literal": False}
    assert not inconsistent(text, SARCASTIC)


def test_literal_claim_against_a_sarcastic_reading_is_flagged():
    assert inconsistent("The writer is genuinely pleased about the delay.", SARCASTIC)
    assert not inconsistent("The praise is sarcastic, so the writer is annoyed, not genuinely pleased.", SARCASTIC)


def test_score_mention_still_counts_as_mentioning_sarcasm():
    assert inconsistent("Although the sarcasm probability is 52%, the intent is genuine.", LITERAL)


def test_identical_to_phase6_when_no_negation_is_present():
    for text, ctx in (("The writer is being sarcastic.", LITERAL), ("A plain factual statement.", LITERAL),
                      ("The writer is sincere.", SARCASTIC), ("The writer is sarcastic.", SARCASTIC)):
        assert inconsistent(text, ctx) == legacy_inconsistent(text, ctx), text
