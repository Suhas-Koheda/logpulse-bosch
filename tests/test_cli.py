import pytest

from logpulse.cli import main


def test_help_lists_only_day2_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    for command in ("onboard", "query", "describe", "draft-profile"):
        assert command in output
    for legacy_command in ("build", "detect", "signals", "page"):
        assert legacy_command not in output


def test_legacy_commands_are_rejected():
    with pytest.raises(SystemExit) as exc:
        main(["build"])
    assert exc.value.code == 2
