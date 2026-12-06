import json

import pytest

from occ.cli import main
from occ.config import RunConfig


@pytest.mark.parametrize(
    "patch", [{"seed": True}, {"seed": -1}, {"run_name": " "}, {"output_dir": None}, {"unknown": 1}]
)
def test_invalid_config(tmp_path, patch):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"run_name": "test", "seed": 42, "output_dir": "results/test", **patch}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        RunConfig.load(path)


def test_preview_has_no_output_side_effects(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    output = tmp_path / "results"
    path.write_text(
        json.dumps({"run_name": "test", "seed": 42, "output_dir": str(output)}), encoding="utf-8"
    )
    monkeypatch.setattr("sys.argv", ["occ", "--config", str(path), "--dry-run"])
    main()
    assert json.loads(capsys.readouterr().out)["training_implemented"] is False
    assert not output.exists()
    monkeypatch.setattr("sys.argv", ["occ", "--config", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not output.exists()
