from config import SRC, Config


def test_example_config_paths_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config.from_json(SRC.parent / "config.example.json")
    assert config.data_path == SRC.parent / "data" / "data.txt"
    assert config.output_dir == SRC / "outputs"
