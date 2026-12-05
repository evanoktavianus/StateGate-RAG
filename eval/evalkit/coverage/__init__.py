"""Further walks, casts and checks for the request grid.

The suite of `evalkit.paths` gives every document one walk. This package adds, and runs through the same request grid
(`evalkit.run`, subclassed here, never edited) against the same independent oracle:

  returns    walks that send a document back to an earlier state and upload a new version in between, twice, then move on; `mixed`: through two
             different cycles one after the other
  variants   the same standard walks, and the returns, with another cast: an assigned person who is not the author, an approver of another unit, another
             order of approvers, an invited person; a variant may add requests of its own (`checks`)
  versions   in every situation every version number of the document is requested, and a number that does not exist
  moves      a person moves to another unit or changes position partway through a walk (a host call: `World.add_user` again)
  concurrent several people approve one action at once (`evalkit.coverage.concurrent`)

Each workflow's `eval/evalkit/worlds/<workflow>.yml` may hold a `coverage:` section (people, variants, moves); `suite.py` lists the sets, `walkfile.py` stores them, `final.py` runs them all; `load_spec` does not read it.
"""
