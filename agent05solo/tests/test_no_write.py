"""An EchoClient h60 episode writes nothing the world owns (ch10.7): selfcheck.manifest() is the same before and
after, and git status of the protected paths stays empty."""
from agent05solo import selfcheck
from agent05solo.tests.conftest import needs_world, run_echo

pytestmark = needs_world


def test_episode_leaves_protected_files_alone(tmp_path):
    before = selfcheck.manifest()
    assert before and any(p.startswith('sim05/') for p in before)
    res, agent, rec = run_echo(trace_dir=tmp_path / 'nw')
    assert res.days_run == 60
    assert selfcheck.manifest() == before
    assert selfcheck.check_git_clean() == []
    assert selfcheck.check_params()
