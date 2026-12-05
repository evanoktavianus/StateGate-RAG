"""A folder of workflow files read again whenever a file is added, removed or saved: a file is only staged, and goes live when it is
released (`World.release`) and a second person approves it; a broken file is not staged; the released workflow stays in force meanwhile."""

import logging
import os
import shutil
from pathlib import Path

from docflow import Machine
from docflow.stores.workflow_files import WorkflowFiles
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world import World
from test_workflow_release import go_live

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def copy(tmp_path, name, to=None):
    target = tmp_path / (to or name)
    shutil.copy(WORKFLOWS / name, target)
    return target


def stored(*names):
    """What a repository holds as released for these workflows (a restart with them in force)."""
    texts = {n: (WORKFLOWS / f"{n}.yml").read_text(encoding="utf-8") for n in names}
    return {n: (t, sha256_text(t)) for n, t in texts.items()}


def touch(path):
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # a later modification time, whatever the clock resolution


def people(world):
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1")
    for u in ("m1", "m2"):
        world.add_user(u, "O1", unit="U1")


def test_every_file_is_staged_and_the_released_ones_are_a_mapping_by_name(tmp_path):
    copy(tmp_path, "knowledge_asset.yml")
    copy(tmp_path, "card1_policy_analysis_simple.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset"))
    assert list(files) == ["knowledge_asset"] and files.staged("card1_policy_analysis_simple") is not None  # a new file is only staged
    assert len(files) == 1 and files["knowledge_asset"].initial == Machine.load(WORKFLOWS / "knowledge_asset.yml").initial and "nothing" not in files


def test_a_file_added_later_is_staged_and_a_workflow_once_released(tmp_path):
    copy(tmp_path, "knowledge_asset.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset"))
    world = World(workflows=files)
    people(world)
    assert len(files) == 1
    copy(tmp_path, "regulation_single.yml")
    assert "regulation_single" not in files and files.staged("regulation_single") is not None  # staged, not live
    assert go_live(world, "regulation_single", by="m1")["accepted"]  # its first release, approved by a second person
    assert "regulation_single" in files and len(files) == 2


def test_a_file_saved_again_is_staged_and_changes_its_workflow_once_released(tmp_path):
    path = copy(tmp_path, "knowledge_asset.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset"))
    world = World(workflows=files)
    people(world)
    before = files["knowledge_asset"].guidance
    path.write_text(path.read_text().replace("Unapproved working document; do not present it as a knowledge asset.", "Working document, not approved."))
    touch(path)
    assert files["knowledge_asset"].guidance == before and "Working document, not approved." in files.staged("knowledge_asset")
    assert go_live(world, "knowledge_asset", by="m1")["accepted"]  # guidance is part of the rules: a second person approves it
    assert files["knowledge_asset"].guidance != before and "Working document, not approved." in files["knowledge_asset"].guidance.values()


def test_a_broken_file_is_not_staged_keeps_the_released_workflow_and_says_why(tmp_path, caplog):
    path = copy(tmp_path, "knowledge_asset.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset"))
    good = files["knowledge_asset"]
    path.write_text("name: knowledge_asset\nstates: {}\n")
    touch(path)
    with caplog.at_level(logging.WARNING):
        assert files["knowledge_asset"] is good and files.staged("knowledge_asset") is None  # the released workflow stays; nothing staged
    assert any("was not loaded" in r.message for r in caplog.records) and list(files.rejected) == [str(path)] and files.rejected[str(path)]
    path.write_text((WORKFLOWS / "knowledge_asset.yml").read_text())  # saved correctly again: the same text as the released version
    touch(path)
    touch(path)
    assert files["knowledge_asset"] is good and files.rejected == {} and files.staged("knowledge_asset") is None


def test_a_file_that_was_never_read_correctly_gives_no_workflow(tmp_path):
    (tmp_path / "broken.yml").write_text("name: broken\nstates: not a mapping\n")
    files = WorkflowFiles(tmp_path)
    assert len(files) == 0 and len(files.rejected) == 1


def test_a_file_that_is_gone_leaves_its_released_workflow_in_force(tmp_path):
    path = copy(tmp_path, "knowledge_asset.yml")
    copy(tmp_path, "regulation_single.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset", "regulation_single"))
    assert len(files) == 2
    released = files["knowledge_asset"]
    path.unlink()
    assert sorted(files) == ["knowledge_asset", "regulation_single"] and files["knowledge_asset"] is released and files.missing == {"knowledge_asset"}


def test_a_workflow_that_is_not_a_file_can_be_registered_and_removed(tmp_path):
    copy(tmp_path, "knowledge_asset.yml")
    files = WorkflowFiles(tmp_path, stored=stored("knowledge_asset"))
    built = Machine.load(WORKFLOWS / "regulation_single.yml")
    files.register("regulation_single", built)
    assert files["regulation_single"] is built and len(files) == 2
    files.unregister("regulation_single")
    assert list(files) == ["knowledge_asset"]


def test_an_existing_document_follows_its_workflow_once_a_saved_file_is_released(tmp_path):
    """An existing document's ACCESS (not only the mapping): unchanged after a save, changed after the release."""
    path = copy(tmp_path, "card1_policy_analysis_simple.yml", "simple.yml")
    files = WorkflowFiles(tmp_path)
    world = World(workflows=files)
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1"), world.add_user("u1", "O1", unit="U1"), world.add_user("u2", "O1", unit="U1")
    world.add_workspace("W1", "O1", members={"u1": "editor", "u2": "viewer"})
    assert go_live(world, "simple", by="u1")["accepted"]  # the first release, approved by a second person
    world.add_document("d1", "W1", "u1", "simple")
    before = world.workflows["simple"]
    assert world.readable_version("d1", "u2") is None
    path.write_text(path.read_text().replace("      - { who: author, serve: latest, find: latest }", "      - { who: [author, unit], serve: latest, find: latest }"))
    touch(path)
    assert world.workflows["simple"] is before and world.readable_version("d1", "u2") is None  # saved: staged only
    assert go_live(world, "simple", by="u1")["accepted"]
    assert world.workflows["simple"] is not before and world.readable_version("d1", "u2") == 1 and world.state_of("d1") == before.initial
