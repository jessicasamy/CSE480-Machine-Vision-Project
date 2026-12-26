"""Unit tests for Milestone 2 classifier builders, freeze policies, metrics, and search sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.classifiers import (
    CLASSIFIER_SPECS,
    COMPARISON_SEARCH_SPACE,
    MODEL_ORDER,
    RANDOM_SEARCH_SPACE,
    PetClassificationDataset,
    _lr_lambda,
    build_dataloader,
    build_pretrained_classifier,
    build_transforms,
    compute_classification_metrics,
    configure_trainable_parameters,
    load_trial_model,
    normalize_trial_config,
    sample_random_trials,
    state_dict_size_mb,
)


def test_metrics_accuracy_macro_f1_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 1, 2, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 2, 2, 0], dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=3)

    assert metrics["accuracy"] == pytest.approx(4.0 / 6.0)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 2.0 / 3.0 + 0.8) / 3.0)
    expected_cm = np.array(
        [
            [1, 1, 0],
            [0, 1, 0],
            [1, 0, 2],
        ],
        dtype=np.int64,
    )
    assert np.array_equal(metrics["confusion_matrix"], expected_cm)


def test_metrics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_classification_metrics(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    with pytest.raises(ValueError):
        compute_classification_metrics(np.array([0, 1]), np.array([0]))


def test_random_search_spaces_cover_required_hyperparameters() -> None:
    assert set(MODEL_ORDER) == {"resnet50", "swin_t", "convnext_tiny"}
    assert len(COMPARISON_SEARCH_SPACE) >= 1
    assert len(RANDOM_SEARCH_SPACE) >= 5
    for expected in ("lr", "weight_decay", "dropout", "label_smoothing", "aug_strength", "freeze_mode"):
        assert expected in RANDOM_SEARCH_SPACE


def test_sample_random_trials_is_deterministic_and_respects_bounds() -> None:
    configs_a = sample_random_trials(RANDOM_SEARCH_SPACE, n_trials=8, seed=42)
    configs_b = sample_random_trials(RANDOM_SEARCH_SPACE, n_trials=8, seed=42)
    configs_c = sample_random_trials(RANDOM_SEARCH_SPACE, n_trials=8, seed=43)

    assert configs_a == configs_b
    assert configs_a != configs_c
    assert len(configs_a) == 8

    for cfg in configs_a:
        assert set(cfg) == set(RANDOM_SEARCH_SPACE)
        assert 1e-5 <= cfg["lr"] <= 3e-3
        assert 1e-6 <= cfg["weight_decay"] <= 1e-2
        assert 0.0 <= cfg["dropout"] <= 0.5
        assert 0.0 <= cfg["label_smoothing"] <= 0.15
        assert cfg["aug_strength"] in ("mild", "moderate", "strong")
        assert cfg["freeze_mode"] in ("head_only", "partial", "full")
        assert cfg["warmup_epochs"] in (0, 1, 2)
        merged = normalize_trial_config({**cfg, "model_name": "resnet50"})
        assert merged["model_name"] == "resnet50"
        assert merged["epochs"] >= 1


def test_sample_random_trials_validation() -> None:
    with pytest.raises(ValueError):
        sample_random_trials(RANDOM_SEARCH_SPACE, n_trials=0)
    with pytest.raises(ValueError):
        sample_random_trials({}, n_trials=2)
    with pytest.raises(ValueError):
        sample_random_trials({"x": {"type": "unknown"}}, n_trials=1)


def test_transform_and_dataset_output_contract() -> None:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(4, 224, 224, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2, 3], dtype=np.int64)

    eval_tf = build_transforms(train=False)
    train_tf = build_transforms(train=True, aug_strength="moderate")
    dataset_eval = PetClassificationDataset(images, labels, transform=eval_tf)
    dataset_train = PetClassificationDataset(images, labels, transform=train_tf)

    x_eval_1, y = dataset_eval[2]
    x_eval_2, _ = dataset_eval[2]
    x_train, y_train = dataset_train[1]
    assert y == 2 and y_train == 1
    assert x_eval_1.shape == (3, 224, 224)
    assert x_eval_1.dtype == torch.float32
    assert torch.allclose(x_eval_1, x_eval_2)
    assert x_train.shape == (3, 224, 224)
    assert torch.isfinite(x_train).all()

    loader = build_dataloader(images, labels, train=False, batch_size=2, num_workers=0, seed=42)
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (2, 3, 224, 224)
    assert batch_y.shape == (2,)

    with pytest.raises(ValueError):
        PetClassificationDataset(images[:, :, :, :2], labels)
    with pytest.raises(ValueError):
        build_transforms(train=True, aug_strength="extreme")


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_classifiers_build_forward_and_freeze_policies(model_name: str) -> None:
    model, meta = build_pretrained_classifier(
        model_name=model_name,
        num_classes=37,
        dropout=0.2,
        freeze_mode="partial",
        pretrained=False,
    )
    assert model_name in CLASSIFIER_SPECS
    assert meta["freeze_mode"] == "partial"
    assert meta["total_params"] == meta["trainable_params"] + meta["frozen_params"]
    assert meta["frozen_params"] > 0
    assert meta["trainable_params"] > 0
    assert meta["model_size_mb"] > 0.0
    assert len(meta["trainable_groups"]) == CLASSIFIER_SPECS[model_name]["partial_unfreeze_last_groups"]

    head_only = configure_trainable_parameters(model, model_name, freeze_mode="head_only")
    partial = configure_trainable_parameters(model, model_name, freeze_mode="partial")
    full = configure_trainable_parameters(model, model_name, freeze_mode="full")
    assert head_only["trainable_params"] < partial["trainable_params"] < full["trainable_params"]
    assert full["frozen_groups"] == []
    assert full["trainable_params"] == full["total_params"]
    assert head_only["trainable_groups"] == ["head"]

    # Head parameters must always stay trainable in every freeze mode.
    configure_trainable_parameters(model, model_name, freeze_mode="head_only")
    head_params = [p for p in getattr(model, "head" if model_name == "swin_t" else ("fc" if model_name == "resnet50" else "classifier")).parameters()]
    assert all(p.requires_grad for p in head_params)

    # Forward pass with the partial configuration must yield 37 logits.
    configure_trainable_parameters(model, model_name, freeze_mode="partial")
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 224, 224))
    assert logits.shape == (2, 37)


def test_load_trial_model_roundtrip(tmp_path: Path) -> None:
    model, _ = build_pretrained_classifier(
        model_name="resnet50", num_classes=37, dropout=0.1, freeze_mode="partial", pretrained=False
    )
    config = {
        "model_name": "resnet50",
        "num_classes": 37,
        "dropout": 0.1,
        "freeze_mode": "partial",
        "epochs": 1,
        "lr": 1e-4,
    }
    trial_dir = tmp_path / "trial_demo"
    trial_dir.mkdir()
    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": config,
            "epoch": 1,
            "val_accuracy": 0.1,
            "val_macro_f1": 0.1,
        },
        trial_dir / "best.pt",
    )
    (trial_dir / "meta.json").write_text(json.dumps({"completed": True}), encoding="utf-8")

    loaded, loaded_cfg, ckpt = load_trial_model(trial_dir, device="cpu")
    assert loaded_cfg["model_name"] == "resnet50"
    assert ckpt["epoch"] == 1
    loaded.eval()
    with torch.no_grad():
        out = loaded(torch.zeros(1, 3, 224, 224))
    assert out.shape == (1, 37)


def test_lr_lambda_warmup_and_cosine_decay() -> None:
    lr0 = _lr_lambda(0, epochs=10, warmup_epochs=2)
    lr1 = _lr_lambda(1, epochs=10, warmup_epochs=2)
    lr2 = _lr_lambda(2, epochs=10, warmup_epochs=2)
    lr_last = _lr_lambda(9, epochs=10, warmup_epochs=2)
    assert lr0 < lr1 < lr2 == pytest.approx(1.0)
    assert lr_last < lr2
    assert _lr_lambda(0, epochs=10, warmup_epochs=0) == pytest.approx(1.0)
    assert state_dict_size_mb(torch.nn.Linear(4, 4)) > 0.0
