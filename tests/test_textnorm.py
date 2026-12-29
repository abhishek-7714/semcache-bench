import pytest

from semcache_bench.adapters.exact import normalise as exact_normalise
from semcache_bench.packs._pairs import group_texts
from semcache_bench.textnorm import same_question_key as key


@pytest.mark.parametrize(
    "a, b",
    [
        ("What's the nicest beach?", "what is the nicest beach"),
        ("I don’t know", "I do not know"),  # curly apostrophe
        ("Won't it rain", "will not it rain"),
        ("Can't stop", "cannot stop"),
        ("They're late", "they are late"),
        ("  Where's   the   station ? ", "where is the station"),
        ("Ｗｈａｔ is this", "what is this"),  # full-width letters (unicode form)
    ],
)
def test_written_differently_is_the_same_question(a, b):
    assert key(a) == key(b)


@pytest.mark.parametrize(
    "a, b",
    [
        ("How is a knee scan done?", "Why is a knee scan done?"),
        ("Drive from Ohio to Utah", "Drive from Utah to Ohio"),
        ("Is it safe", "Is it not safe"),
        ("John's car", "John is car"),  # possessive "'s" is left alone
        ("Is C# hard", "Is C hard"),
        ("???", ""),
    ],
)
def test_a_real_difference_stays_different(a, b):
    assert key(a) != key(b)


@pytest.mark.parametrize(
    "a, b", [("What is X?", "what is x"), ("Hello  world.", "hello world"), ("a!?", "A")]
)
def test_grader_is_at_least_as_loose_as_the_exact_cache(a, b):
    assert exact_normalise(a) == exact_normalise(b)
    assert key(a) == key(b)


def test_pairs_written_differently_share_a_group():
    pairs = [
        ("p0", "What's the nicest beach?", "Best beach?", False),
        ("p1", "x", "what is the nicest beach", False),
    ]
    groups, conflicts = group_texts(pairs)
    assert groups[key("what is the nicest beach")] == "p0:a"
    assert conflicts == 0
