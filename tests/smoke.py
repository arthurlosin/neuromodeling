"""Сквозная проверка STEP, STL, JPG, PNG, классификации и экспорта на CPU."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from main import main, Parameters, Config
from parts.geometry import read_mesh
from parts.train import load_checkpoint
from tests.fixtures import make_demo, step_ring, photo


def run(root):
    data, work = root / "data", root / "weights"
    classes = ("MyWashers", "Кольца")
    for i, cls in enumerate(classes):
        suffix = ".PNG" if i else ".JPG"
        for j in range(4):
            photo(data / cls / f"test.{j}{suffix}", j + 2, 1 - i * 0.2)
        if not i:
            photo(data / cls / "ignored.png")
    p = Parameters(action="train_classifier", data=data, work=work, datasets=classes,
                   model_format="stp", device="cpu", threads=2, cls_epochs=2, shared_epochs=1,
                   epochs=1, batch=2, grid=32, cls_batch=4, classifier_all_images=True)
    c = Config(activation="relu", classifier_dropout=0.12, unet_dropout=0.08,
               encoder_channels=(6, 8, 12, 16), decoder_channels=(12, 8, 6, 4),
               skip_channels=(4, 3, 2, 1), bottleneck_side=3, unet_hidden=20, classifier_hidden=8)
    main(p, c)  # Каталоги CAD ещё не существуют.
    classifier = work / "models" / "classifier.pt"
    assert load_checkpoint(classifier, "classifier")["training_count"] == 8
    stamp = classifier.stat().st_mtime_ns
    image = data / classes[-1] / "test.3.PNG"
    assert main(replace(p, action="classify", image=image)) in classes

    for i, cls in enumerate(classes):
        for j in range(3):
            suffix = ".step" if j == 1 else ".STP"
            step_ring(data / cls / "STEP" / f"test.{j}{suffix}", hole=2+j, height=4+i)
    train = replace(p, action="train")
    main(train, c)
    assert classifier.stat().st_mtime_ns == stamp
    files = list((work / "models").glob("*.pt"))
    assert {f.stem for f in files} == set(classes) | {"classifier"}
    before = {f: f.stat().st_mtime_ns for f in files}
    main(train, c)
    assert all(f.stat().st_mtime_ns == stamp for f, stamp in before.items())
    spec = json.loads((work / "manifest.json").read_text("utf-8"))
    assert len(spec["images"]) == 8 and len(spec["rows"]) == 6
    assert all(row["split"] == "train" for row in spec["images"])
    report = main(replace(p, action="evaluate"))
    assert report["overall"]["n"] == 2 and report["classifier_saw_test_images"]
    for filename, category in [("auto.stl", None), ("known.stl", classes[-1])]:
        out = root / filename
        result, _ = main(replace(p, action="predict", image=image, size_mm=24, out=out,
                                 category=category, datasets=("Other",)))
        assert result in classes and (category is None or result == category)
        bounds = read_mesh(out).GetBounds()
        assert abs(max(bounds[i + 1] - bounds[i] for i in [0, 2, 4]) - 24) < 1e-3

    single = replace(train, data=root / "data_stl", work=root / "one", datasets=("Nuts",),
                     model_format="stl", classifier_all_images=False)
    make_demo(single.data, single.datasets)
    photo(single.data / "Nuts" / "unpaired.jpeg")
    main(single, c)
    report = main(replace(single, action="evaluate"))
    assert not report["classifier_saw_test_images"] and report["overall"]["accuracy"] == 1
    assert load_checkpoint(single.work / "models" / "classifier.pt",
                           "classifier")["training_count"] == 4
    assert main(replace(single, action="classify", image=image)) == "Nuts"
    print("OK. Классификатор без CAD, оба формата 3D, PNG, выбор классов и экспорт проверены.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
