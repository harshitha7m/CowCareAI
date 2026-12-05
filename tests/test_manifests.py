"""Manifest integrity and leakage checks (fast; no audio decoding)."""
from pathlib import Path

import pandas as pd
import pytest

from backend import config

MD = config.MANIFEST_DIR


@pytest.fixture(scope="module")
def bt():
    return pd.read_csv(MD / "bovinetalk_annotated.csv", dtype={"cow_id": str})


@pytest.fixture(scope="module")
def cr():
    return pd.read_csv(MD / "cowrumia.csv")


@pytest.fixture(scope="module")
def cbvd():
    return pd.read_csv(MD / "cbvd_boxes.csv")


def test_bovinetalk_counts_and_labels(bt):
    assert len(bt) == 1089
    assert bt.label.value_counts().to_dict() == {"HFC": 920, "LFC": 169}
    assert bt.path.is_unique
    assert (bt.label == bt.folder_label).all()
    assert bt.readable.all()


def test_bovinetalk_paths_exist(bt):
    missing = [p for p in bt.path if not Path(p).exists()]
    assert not missing


def test_bovinetalk_split_grouped_by_cow(bt):
    tr = set(bt[bt.split == "train"].cow_id)
    te = set(bt[bt.split == "test"].cow_id)
    assert tr and te and not (tr & te)
    assert (bt[bt.split == "test"].label == "LFC").sum() >= 25


def test_bovinetalk_unverified_kept_separate(bt):
    unv = pd.read_csv(MD / "bovinetalk_unverified.csv")
    assert len(unv) == 59
    assert not set(unv.path) & set(bt.path)


def test_cowrumia_counts(cr):
    assert len(cr) == 624
    assert cr.original_label.value_counts().to_dict() == {"estres_leche": 350, "estres_engorda": 194,
                                                          "no_estres_leche": 41, "no_estres_engorda": 39}
    assert cr.label.value_counts().to_dict() == {"stressed": 544, "calm": 80}


def test_cowrumia_bovinetalk_copies_excluded(cr):
    copies = cr[cr.bovinetalk_copy_of.fillna("") != ""]
    assert len(copies) == 25
    assert (copies.split == "excluded").all()
    assert not copies.include_default.any()


def test_cowrumia_shared_audio_never_crosses_split(cr):
    inc = cr[cr.split.isin(["train", "test"])]
    per_group = inc.groupby("shared_group").split.nunique()
    assert (per_group == 1).all()
    assert not inc.duplicated("md5").any()


def test_cbvd_split_by_video(cbvd):
    per_vid = cbvd.groupby("vid").split.nunique()
    assert (per_vid == 1).all()
    assert set(cbvd.split) == {"train", "val", "test"}


def test_cbvd_images_exist_and_labels_valid(cbvd):
    u = cbvd[cbvd.usable]
    assert len(u) > 25000
    assert u.image_exists.all()
    assert set(u.primary_behavior) == {"Standing", "Lying_Down", "Foraging", "Drinking_Water", "Rumination"}
    assert set(u.posture) == {"stand", "lying"}
