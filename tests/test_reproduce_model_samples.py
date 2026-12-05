"""`python -m evalkit.reproduce` with a key runs its E6 and E7 samples with the configurations the README's model-run lines name. Shown without a
model call: with the key check of `reproduce` passed over and no key in the environment, each sample's command gets past every argument check of
its runner and stops only at the runner's own refusal for the missing key, which `reproduce` shows in its error."""

import pytest

from evalkit import datasha
from evalkit import reproduce as R

KEY_REFUSAL = "OPENROUTER_API_KEY is not set: a run that calls the model needs it in the environment"


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(R, "needs_key", lambda scripted: None)


def test_the_e6_sample_with_a_model_uses_the_stored_configuration_and_stops_only_at_the_key(no_key, tmp_path):
    assert R.model_args(R.E6_CONFIG, False, ("--cap", "0.5"), ("--workers", "1"))[:2] == ("--config", str(R.E6_CONFIG))
    with pytest.raises(RuntimeError) as e:
        R.e6_sample(tmp_path, 1, scripted=False)
    assert "evalkit.e6.runner" in str(e.value) and "--config" in str(e.value) and KEY_REFUSAL in str(e.value)


def test_the_e7_sample_with_a_model_uses_its_configuration_and_stops_only_at_the_key(no_key, tmp_path):
    if missing := datasha.required_problems():   # the runner checks the data before the key
        pytest.skip("the data is not set up: " + "; ".join(missing))
    with pytest.raises(RuntimeError) as e:
        R.e7_sample(tmp_path, 1, scripted=False)
    assert "evalkit.e7.run" in str(e.value) and "--config" in str(e.value) and KEY_REFUSAL in str(e.value)


@pytest.mark.parametrize("config, records", [
    (R.E7_CONFIG, R.STORED / "e7" / "runs" / "glm_r1" / "results.jsonl.gz"),
    (R.E7_CONFIG.with_name("e7_config.deepseek.example.json"), R.STORED / "e7" / "runs" / "ds_r1" / "results.jsonl.gz"),
    (R.E6_CONFIG, R.STORED / "e6" / "results.jsonl.gz"),
])
def test_each_shipped_configuration_has_the_config_sha_of_the_stored_records_it_names(config, records):
    """The config_sha of the configuration (`runcheck.load_config`, the rule the runners use) is the one that the stored records carry."""
    import gzip
    import json

    from evalkit.e6 import runcheck

    with gzip.open(records, "rt", encoding="utf-8") as f:
        stored = json.loads(f.readline())["config_sha"]
    assert runcheck.load_config(config)[1] == stored
