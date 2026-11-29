"""Registro de versiones, alias, integridad y promoción, sobre un registro temporal."""

import pytest

from tonos.registry import (
    RegistryError,
    check_signature,
    decide_promotion,
    load_registry,
    promote_challenger,
    register_version,
    resolve_model_file,
    signature_for,
)

ARTIFACT = {"n_points": 64, "tones": [1, 2, 3, 4]}


def metrics(accuracy: float, worst_speaker: float) -> dict:
    return {"accuracy_hablante_no_visto": accuracy, "accuracy_peor_hablante": worst_speaker}


def register(registry_dir, tmp_path, name: str, accuracy: float, worst_speaker: float) -> int:
    artifact_file = tmp_path / f"{name}.pt"
    artifact_file.write_bytes(name.encode())
    return register_version(registry_dir, artifact_file, {"metrics": metrics(accuracy, worst_speaker),
                                                          "signature": signature_for(ARTIFACT)}, "2026-11-29")


@pytest.fixture
def registry_dir(tmp_path):
    return tmp_path / "registry"


class TestRegisterVersion:
    def test_first_version_is_baseline_and_champion(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.98, 0.96)

        assert load_registry(registry_dir)["aliases"] == {"baseline": 1, "champion": 1}

    def test_later_versions_become_challenger(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.98, 0.96)
        register(registry_dir, tmp_path, "v2", 0.99, 0.97)

        assert load_registry(registry_dir)["aliases"] == {"baseline": 1, "champion": 1, "challenger": 2}

    def test_resolves_the_file_of_an_alias(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.98, 0.96)

        path, entry = resolve_model_file(registry_dir, "champion")

        assert path.read_bytes() == b"v1"
        assert entry["version"] == 1

    def test_rejects_an_artifact_modified_after_registration(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.98, 0.96)
        (registry_dir / "v1" / "model.pt").write_bytes(b"otro")

        with pytest.raises(RegistryError, match="hash"):
            resolve_model_file(registry_dir, "champion")

    def test_unassigned_alias_is_an_error(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.98, 0.96)

        with pytest.raises(RegistryError, match="challenger"):
            resolve_model_file(registry_dir, "challenger")


class TestSignature:
    def test_accepts_a_matching_artifact(self):
        check_signature(signature_for(ARTIFACT), ARTIFACT)

    def test_rejects_a_different_input_length(self):
        with pytest.raises(RegistryError):
            check_signature(signature_for(ARTIFACT), {"n_points": 32, "tones": [1, 2, 3, 4]})


class TestDecidePromotion:
    def test_promotes_a_clear_improvement(self):
        assert decide_promotion(metrics(0.980, 0.95), metrics(0.990, 0.96)).promote

    def test_keeps_the_champion_when_the_gain_is_noise(self):
        assert not decide_promotion(metrics(0.980, 0.95), metrics(0.981, 0.96)).promote

    def test_keeps_the_champion_when_the_worst_speaker_gets_worse(self):
        decision = decide_promotion(metrics(0.980, 0.95), metrics(0.990, 0.94))

        assert not decision.promote
        assert "empeora" in decision.reason


class TestPromoteChallenger:
    def test_moves_champion_and_records_the_decision(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.980, 0.95)
        register(registry_dir, tmp_path, "v2", 0.990, 0.96)

        assert promote_challenger(registry_dir, "2026-11-29").promote
        registry = load_registry(registry_dir)
        assert registry["aliases"]["champion"] == 2
        assert registry["aliases"]["baseline"] == 1
        assert registry["promotions"][-1]["promoted"] is True

    def test_rejected_challenger_leaves_champion_in_place(self, registry_dir, tmp_path):
        register(registry_dir, tmp_path, "v1", 0.980, 0.95)
        register(registry_dir, tmp_path, "v2", 0.975, 0.95)

        assert not promote_challenger(registry_dir, "2026-11-29").promote
        registry = load_registry(registry_dir)
        assert registry["aliases"]["champion"] == 1
        assert registry["promotions"][-1]["promoted"] is False
