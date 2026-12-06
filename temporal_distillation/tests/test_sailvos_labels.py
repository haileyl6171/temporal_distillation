import json
import zipfile

from temporal_distillation.sailvos_labels import describe_folder, build_labels
from temporal_distillation.mose_dataset import MoseDataset


def test_label_names():
    assert describe_folder("0001_Ped_0000001_0000002_00")["prompt"] == "person"
    assert describe_folder("0002_Vehicle_0000001_0000002")["prompt"] == "vehicle"
    chair = describe_folder("0215_Prop_v_corp_offchair_000000000029186")
    assert chair["prompt"] == "office chair"
    assert chair["model_name"] == "v_corp_offchair"
    assert chair["prompt_source"] == "asset_name_heuristic"
    assert describe_folder("0017_Prop_p_lev_sofa_s_000000000195842")["prompt"] == "sofa"
    assert describe_folder("0003_Prop_uninterpretable_0001")["prompt"] is None
    assert describe_folder("0004_Prop_prop_bucket_02a_0001")["prompt"] == "bucket"
    assert describe_folder("0005_Prop_prop_barrier_work06a_0001")["prompt"] == "barrier"


def test_recover_and_read(tmp_path):
    zip_path = tmp_path / "annotation.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("v/0001_Ped_1_2_00/000000.png", b"")
        z.writestr("v/0002_Prop_p_lev_sofa_s_1/000000.png", b"")
        z.writestr("v/0003_Ped_3_4_00/000000.png", b"")
    manifest = {"version": 1, "seed": 0, "band_cutoffs": [0.2, 0.4, 0.6], "videos": {
        "v": {"source": zip_path.name, "split": "train", "selected_frame_ids": ["000000"],
              "frames": [{"frame_id": "000000", "level": "high", "object_scores": {"1": .5, "2": .2, "3": .5}},
                         {"frame_id": "000001", "object_scores": {}, "unscored_object_ids": [4]}]}
    }}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    build_labels(tmp_path, [zip_path])
    ds = MoseDataset(tmp_path)
    labels = ds.object_labels("v")
    assert labels[1]["prompt"] == "person"
    assert labels[2]["prompt"] == "sofa"
    assert labels[4]["category"] == "unknown"
    assert ds.object_ids_for_prompt("v", "person") == (1, 3)
    assert json.loads((tmp_path / "prompts.json").read_text()) == {"v": ["person"]}
    targets = json.loads((tmp_path / "target_instances.json").read_text())
    assert len(targets) == 1 and targets[0]["target_object_id"] == 1
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"p_lev_sofa_s": "couch"}))
    build_labels(tmp_path, [zip_path], manual)
    assert MoseDataset(tmp_path).object_labels("v")[2]["prompt"] == "couch"
