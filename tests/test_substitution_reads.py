"""The substitution of `evalkit.scaling.substitution`: what the asker reads is unchanged and `SB.check` accepts the result."""


from evalkit.scaling import substitution as SB
from test_substitution_hunt import FIRST, ORIG, POOL, READABLE, VERSIONS, corpus


def test_what_the_asker_reads_is_unchanged_and_check_accepts_it():
    rows, vecs = corpus(ORIG)
    rows_y, vecs_y, used = SB.substituted(rows, vecs, READABLE, FIRST, POOL)
    assert SB.check(rows, vecs, rows_y, vecs_y, READABLE, used, VERSIONS) == 7
    assert [(d, v) for d, v in rows_y if d in READABLE] == [(d, v) for d, v in rows if d in READABLE]


