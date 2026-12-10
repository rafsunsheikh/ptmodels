"""Small, offline tests for ptmodels.

They use tiny models with random weights (weights=None), so no ImageNet
weights are downloaded and the tests run in seconds on a laptop CPU.
"""
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ptmodels.Classifier import PreTrainedModels

ROOT = Path(__file__).resolve().parents[1]


def tiny_base_model():
    return tf.keras.applications.MobileNetV2(
        weights=None, include_top=False, alpha=0.35, input_shape=(32, 32, 3))


def tiny_data(n_train=24, n_test=12, classes=3):
    rng = np.random.default_rng(0)
    x_train = rng.random((n_train, 32, 32, 3), dtype=np.float32)
    x_test = rng.random((n_test, 32, 32, 3), dtype=np.float32)
    y_train = np.arange(n_train) % classes
    y_test = np.arange(n_test) % classes
    return x_train, y_train, x_test, y_test


def model_with(names, num_classes=3):
    m = PreTrainedModels(NUM_CLASSES=num_classes, BATCH_SIZE=8, EPOCHS=1)
    m.base_models = [tiny_base_model() for _ in names]
    m.base_models_name = list(names)
    return m


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    # The library writes checkpoints and CSV files to the current folder.
    monkeypatch.chdir(tmp_path)


def test_models_name_lists_23_models():
    names = PreTrainedModels().models_name()
    assert len(names) == 23
    assert names[0] == "VGG16" and names[-1] == "ConvNeXtXLarge"


def test_load_models_refuses_unknown_name_and_says_which():
    m = PreTrainedModels()
    x = np.zeros((1, 32, 32, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown model name\\(s\\): NotAModel"):
        m.load_models(x, model_names=["NotAModel"])


def test_fit_returns_one_row_per_model():
    x_train, y_train, x_test, y_test = tiny_data()
    m = model_with(["TinyA", "TinyB"])
    df = m.fit(x_train, y_train, x_test, y_test)
    assert list(df["Models"]) == ["TinyA", "TinyB"]
    assert len(df.columns) == 9
    assert os.path.exists("Predictions.csv")


def test_train_specific_model_returns_a_single_clean_row():
    # Before the fix, zip() over strings split "TinyA" into letters.
    x_train, y_train, x_test, y_test = tiny_data()
    m = model_with(["TinyA"])
    df = m.train_specific_model(x_train, y_train, x_test, y_test,
                                model_name="TinyA", num_classes=3,
                                batch_size=8, epochs=1)
    assert df.shape == (1, 9)
    assert df.loc[0, "Model"] == "TinyA"
    assert 0.0 <= float(df.loc[0, "Accuracy test"]) <= 1.0


def test_train_specific_model_refuses_unloaded_name_and_says_which():
    x_train, y_train, x_test, y_test = tiny_data()
    m = model_with(["TinyA"])
    with pytest.raises(ValueError, match="Unknown or not loaded model name: VGG16"):
        m.train_specific_model(x_train, y_train, x_test, y_test,
                               model_name="VGG16", num_classes=3)


def test_saved_model_can_be_evaluated_and_used_to_predict(tmp_path):
    x_train, y_train, x_test, y_test = tiny_data()
    m = model_with(["TinyA"])
    m.train_specific_model(x_train, y_train, x_test, y_test,
                           model_name="TinyA", num_classes=3,
                           batch_size=8, epochs=1, SAVE_MODEL=True)
    assert os.path.exists("model.json") and os.path.exists("model.weights.h5")

    acc = m.evaluate_saved_model(x_test, y_test)
    assert 0.0 <= acc <= 1.0

    img_path = tmp_path / "one.png"
    tf.keras.utils.save_img(str(img_path), x_test[0])
    pred = m.predict_image_saved_model(str(img_path), 32, 32)
    assert pred.shape == (1, 3)
    assert np.isclose(pred.sum(), 1.0, atol=1e-4)


def test_package_depends_on_scikit_learn_not_the_dead_sklearn_name():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = meta["project"]["dependencies"]
    assert "scikit-learn" in deps
    assert "sklearn" not in deps
