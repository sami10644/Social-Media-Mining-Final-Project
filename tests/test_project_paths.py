import importlib


def test_default_paths_are_repo_relative():
    from fos_project import paths as project_paths

    assert project_paths.FOS_DATA_DIR == project_paths.ROOT_DIR / "fos" / "Art_Business"
    assert project_paths.RESULTS_DIR == project_paths.ROOT_DIR / "results"
    assert project_paths.RESULTS_DATA_DIR == project_paths.RESULTS_DIR / "data"
    assert project_paths.PLOTS_DIR == project_paths.RESULTS_DIR / "plots"


def test_environment_path_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("FOS_DATA_DIR", str(tmp_path / "custom_data"))
    monkeypatch.setenv("FOS_RESULTS_DIR", str(tmp_path / "custom_results"))

    from fos_project import paths as project_paths

    reloaded = importlib.reload(project_paths)

    assert reloaded.FOS_DATA_DIR == tmp_path / "custom_data"
    assert reloaded.RESULTS_DIR == tmp_path / "custom_results"
    assert reloaded.RESULTS_DATA_DIR == tmp_path / "custom_results" / "data"
    assert reloaded.PLOTS_DIR == tmp_path / "custom_results" / "plots"
