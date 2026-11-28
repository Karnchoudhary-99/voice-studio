from voice_studio.cli import main


def test_smoke(capsys):
    assert main([]) == 0
    assert "analyse a reference clip, then clone a voice" in capsys.readouterr().out


def test_list_voices_empty(capsys):
    assert main(["--list-voices"]) == 0
    assert "No cloned voices yet" in capsys.readouterr().out
