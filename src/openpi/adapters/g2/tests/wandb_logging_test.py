from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openpi.adapters.g2 import wandb_logging


@pytest.fixture(autouse=True)
def restore_logging(monkeypatch):
    monkeypatch.setattr(wandb_logging.wandb, "init", wandb_logging.wandb.init)
    monkeypatch.setattr(wandb_logging.wandb, "log", wandb_logging.wandb.log)
    yield
    wandb_logging.uninstall()


def _config(tmp_path, *, project="G2_openpi", exp_name="exp"):
    checkpoint_dir = tmp_path / "exp" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    return SimpleNamespace(
        checkpoint_dir=checkpoint_dir,
        project_name=project,
        exp_name=exp_name,
    )


def test_experiment_wandb_dir_sits_next_to_checkpoints(tmp_path):
    checkpoint_dir = tmp_path / "run" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    assert wandb_logging.experiment_wandb_dir(checkpoint_dir) == tmp_path / "run"


def test_install_converts_must_resume_and_writes_id(tmp_path, monkeypatch):
    config = _config(tmp_path)
    run = SimpleNamespace(id="newid", step=0, log=Mock())
    init = Mock(return_value=run)
    monkeypatch.setattr(wandb_logging, "_original_init", init)
    monkeypatch.setattr(wandb_logging.wandb, "run", run)
    monkeypatch.setattr(wandb_logging, "backfill_history", Mock(return_value=0))
    wandb_logging.uninstall()
    wandb_logging.install(config)
    wandb_logging._patched_init(id="old", resume="must", project="G2_openpi")
    assert init.call_args.kwargs["resume"] == "allow"
    assert init.call_args.kwargs["dir"] == str(tmp_path / "exp")
    assert (config.checkpoint_dir / "wandb_id.txt").read_text() == "newid"
    wandb_logging.uninstall()


def test_resume_failure_starts_a_new_run(tmp_path, monkeypatch):
    config = _config(tmp_path)
    run = SimpleNamespace(id="fresh", step=0, log=Mock())
    init = Mock(side_effect=[RuntimeError("deleted"), run])
    monkeypatch.setattr(wandb_logging, "_original_init", init)
    monkeypatch.setattr(wandb_logging.wandb, "run", run)
    monkeypatch.setattr(wandb_logging, "backfill_history", Mock(return_value=0))
    wandb_logging.uninstall()
    wandb_logging.install(config)
    wandb_logging._patched_init(id="gone", resume="must", project="G2_openpi")
    assert init.call_count == 2
    assert "id" not in init.call_args.kwargs
    assert (config.checkpoint_dir / "wandb_id.txt").read_text() == "fresh"
    wandb_logging.uninstall()


def test_log_remaps_step_zero_after_resume(monkeypatch):
    log = Mock()
    monkeypatch.setattr(wandb_logging.wandb, "run", SimpleNamespace(id="r", step=3701, log=log))
    wandb_logging._patched_log({"camera_views": "img"}, step=0)
    assert log.call_args.kwargs["step"] == 3701


def test_init_backfills_through_run_and_preserves_log_wrapper(tmp_path, monkeypatch):
    config = _config(tmp_path)
    run = SimpleNamespace(id="resumed", step=10, log=Mock())
    preinit_log = Mock(side_effect=AssertionError("cached pre-init log must not be called"))
    monkeypatch.setattr(wandb_logging, "_original_log", preinit_log)
    monkeypatch.setattr(wandb_logging.wandb, "run", None)

    def init(**kwargs):
        # Match the SDK: init publishes the run and overwrites wandb.log.
        wandb_logging.wandb.run = run
        wandb_logging.wandb.log = run.log
        return run

    monkeypatch.setattr(wandb_logging, "_original_init", init)
    monkeypatch.setattr(wandb_logging, "local_scalar_history", Mock(return_value={
        5: {"loss": 3.0}, 20: {"loss": 2.0}, 30: {"loss": 1.0},
    }))
    wandb_logging.install(config)
    assert wandb_logging.wandb.init(id="resumed", resume="must") is run
    assert [call.kwargs["step"] for call in run.log.call_args_list] == [20, 30]
    wandb_logging.wandb.log({"camera_views": "img"}, step=0)
    run.log.assert_called_with({"camera_views": "img"}, step=10)
    preinit_log.assert_not_called()


def test_log_retry_uses_reconnected_run_and_keeps_wrapper(tmp_path, monkeypatch):
    config = _config(tmp_path)
    failed_run = SimpleNamespace(id="same", step=10, log=Mock(side_effect=BrokenPipeError()))
    resumed_run = SimpleNamespace(id="same", step=10, log=Mock())
    monkeypatch.setattr(wandb_logging.wandb, "run", failed_run)

    def finish():
        wandb_logging.wandb.run = None

    def init(**kwargs):
        assert kwargs["id"] == "same"
        wandb_logging.wandb.run = resumed_run
        wandb_logging.wandb.log = resumed_run.log
        return resumed_run

    monkeypatch.setattr(wandb_logging.wandb, "finish", finish)
    monkeypatch.setattr(wandb_logging, "_original_init", init)
    monkeypatch.setattr(wandb_logging, "local_scalar_history", Mock(return_value={20: {"loss": 2.0}}))
    wandb_logging.install(config)
    wandb_logging.wandb.log({"loss": 1.0}, step=30)
    assert [call.kwargs["step"] for call in resumed_run.log.call_args_list] == [20, 30]
    wandb_logging.wandb.log({"camera_views": "img"}, step=0)
    resumed_run.log.assert_called_with({"camera_views": "img"}, step=10)
    failed_run.log.assert_called_once()


def test_failed_reconnect_keeps_log_wrapper_survives_outage_and_recovers(tmp_path, monkeypatch):
    config = _config(tmp_path)
    (config.checkpoint_dir / "wandb_id.txt").write_text("q7z8wmuu")
    initial_run = SimpleNamespace(id="q7z8wmuu", step=45000, log=Mock())
    recovered_run = SimpleNamespace(id="q7z8wmuu", step=45000, log=Mock())
    preinit_log = Mock(side_effect=wandb_logging.wandb.Error("You must call wandb.init() before wandb.log()"))
    monkeypatch.setattr(wandb_logging.wandb, "run", initial_run)

    def finish():
        # Match real W&B SDK behavior: finish clears wandb.run and restores preinit_wrapper.
        wandb_logging.wandb.run = None
        wandb_logging.wandb.log = preinit_log

    attempts = 0

    def flaky_init(**kwargs):
        nonlocal attempts
        attempts += 1
        assert kwargs["id"] == "q7z8wmuu"
        if attempts <= 2:
            raise RuntimeError("returned error 403: Forbidden")
        wandb_logging.wandb.run = recovered_run
        wandb_logging.wandb.log = recovered_run.log
        return recovered_run

    monkeypatch.setattr(wandb_logging.wandb, "finish", finish)
    monkeypatch.setattr(wandb_logging, "_original_init", flaky_init)
    monkeypatch.setattr(wandb_logging, "local_scalar_history", Mock(return_value={}))

    wandb_logging.install(config)

    # 1. Checkpoint save triggers reconnect; W&B transiently returns 403.
    wandb_logging.reconnect()
    assert wandb_logging.wandb.run is None
    assert wandb_logging.wandb.log is wandb_logging._patched_log  # noqa: SLF001

    # 2. Next log at step 45050 retries reconnect (still 403), skips gracefully without crashing training.
    wandb_logging.wandb.log({"loss": 0.0136}, step=45050)
    assert wandb_logging.wandb.run is None
    preinit_log.assert_not_called()

    # 3. Network recovers at step 45100; reconnect succeeds and resumes logging automatically.
    wandb_logging.wandb.log({"loss": 0.0120}, step=45100)
    assert wandb_logging.wandb.run is recovered_run
    recovered_run.log.assert_called_once_with({"loss": 0.0120}, step=45100)
    assert attempts == 3


def test_disabled_wandb_skips_reconnect_and_log(tmp_path, monkeypatch):
    config = _config(tmp_path)
    (config.checkpoint_dir / "wandb_id.txt").write_text("old_run")
    init = Mock(return_value=SimpleNamespace(id=None, step=0, log=Mock()))
    monkeypatch.setattr(wandb_logging, "_original_init", init)
    monkeypatch.setattr(wandb_logging.wandb, "run", None)

    wandb_logging.install(config)
    wandb_logging.wandb.init(mode="disabled")
    wandb_logging.reconnect()
    wandb_logging.wandb.log({"loss": 0.1}, step=50)
    assert init.call_count == 1
