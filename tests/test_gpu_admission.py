"""Neither asking for usage nor omitting the live flag may spend GPU time."""

import pytest

from infra.gemma import check as independent
from infra.lfm import check as generator


@pytest.mark.parametrize("module", [generator, independent])
@pytest.mark.parametrize("argv, code", [(["--help"], 0), ([], 2), (["--unknown"], 2)])
def test_no_gpu_for_cli_help_or_errors(module, argv, code, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A non-live invocation attempted to start a GPU integration check")

    monkeypatch.setattr(module, "serve", unexpected)
    if hasattr(module, "run"):
        monkeypatch.setattr(module, "run", unexpected)
    else:
        monkeypatch.setattr(module.record, "run", unexpected)
    with pytest.raises(SystemExit) as result:
        module.main(argv)
    assert result.value.code == code
