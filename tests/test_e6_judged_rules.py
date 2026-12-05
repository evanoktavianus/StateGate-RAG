"""The rules of `evalkit.e6.guidance`, which `guidance judge` gives the judges: the judged-rules digest of the agent runs, and no sentence on what counts as use in any rule."""


from evalkit.e6 import guidance as G

NOTE = "A document counts as used only when the answer relies on its content to answer the question; naming or listing it, or quoting a figure from it only to say that it is not what was asked, is not use."


def test_guidance_py_holds_the_rules_the_judges_read():
    assert G.judged_rules_digest() == G.JUDGED_DIGEST == "bcf7187fae34"
    assert not any(NOTE in t for t in G.RUBRIC.values())
    assert len(G.rubric_digest()) == 12
