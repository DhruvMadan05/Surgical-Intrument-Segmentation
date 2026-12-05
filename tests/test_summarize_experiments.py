"""Tests for the validation-ablation summary table."""

from scripts.analysis.summarize_experiments import LAST_K, read_run, table_rows


def _write_log(path, values):
    lines = ["epoch,mean_loss,val_iou,seconds"]
    lines += [f"{i + 1},0.1,{v},60" for i, v in enumerate(values)]
    path.write_text("\n".join(lines) + "\n")


def test_table_row_reports_last_best_and_tail_mean(tmp_path):
    values = [0.5] * 10 + [0.9, 0.8, 0.9, 0.8, 0.7]
    _write_log(tmp_path / "E9_test.csv", values)
    (tmp_path / "E9_test.json").write_text(
        '{"loss": "dice", "augment": true, "seed": 1}'
    )
    run = read_run(tmp_path / "E9_test.csv", tmp_path)
    (row,) = table_rows([run])
    assert row[:4] == ["E9_test", "dice", "yes", 1]
    assert row[4] == "0.7000"  # last epoch
    tail = values[-LAST_K:]
    assert row[5] == f"{sum(tail) / LAST_K:.4f} (min 0.7000)"
    assert row[6] == "0.9000 (epoch 11)"
    assert row[8] == "15"  # 15 epochs x 60 s


def test_missing_config_falls_back_to_placeholders(tmp_path):
    _write_log(tmp_path / "run.csv", [0.3, 0.4])
    (row,) = table_rows([read_run(tmp_path / "run.csv", tmp_path)])
    assert row[1:4] == ["?", "no", "?"]


def test_setting_rows_average_over_seeds(tmp_path):
    from scripts.analysis.summarize_experiments import setting_rows

    for seed, last in ((0, 0.90), (1, 0.92)):
        name = f"run{seed}"
        _write_log(tmp_path / f"{name}.csv", [0.5, last])
        (tmp_path / f"{name}.json").write_text(
            f'{{"loss": "dice", "augment": false, "seed": {seed}}}'
        )
    runs = [read_run(tmp_path / f"run{s}.csv", tmp_path) for s in (0, 1)]
    (row,) = setting_rows(runs)
    assert row[:4] == ["Dice, no augmentation", 2, "0.9100", "0.9000-0.9200"]


def test_test_rows_split_held_out_and_seen_sequences(tmp_path):
    import json

    from scripts.analysis.summarize_experiments import test_rows

    _write_log(tmp_path / "run.csv", [0.5])
    per_sequence = {
        str(n): {"mean_iou": 0.5 if n == 7 else 0.9, "num_frames": 10}
        for n in range(1, 11)
    }
    (tmp_path / "test_run.json").write_text(
        json.dumps({"per_sequence": per_sequence})
    )
    (row,) = test_rows([read_run(tmp_path / "run.csv", tmp_path)], tmp_path)
    assert row[2] == f"{(9 * 0.9 + 0.5) / 10:.4f}"  # all 10
    assert row[3] == "0.9000"  # held-out 9-10
    assert row[4] == f"{(7 * 0.9 + 0.5) / 8:.4f}"  # sequences 1-8
    assert row[5] == "0.5000"  # sequence 7
