import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "metaseg" / "sahi_predictor.py"


class _FakeArray:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, item):
        if item == (None, slice(None)):
            return _FakeArray([_FakeArray(self.data)])
        return self.data[item]

    def __iter__(self):
        return iter(self.data)

    def __eq__(self, other):
        return isinstance(other, _FakeArray) and self.data == other.data


def _load_sahi_predictor():
    cv2_mod = types.ModuleType("cv2")
    cv2_mod.Mat = object
    cv2_mod.imread = MagicMock(return_value="cv2_image")

    plt_mod = types.ModuleType("matplotlib.pyplot")
    plt_mod.figure = MagicMock()
    plt_mod.imshow = MagicMock()
    plt_mod.gca = MagicMock(return_value="ax")
    plt_mod.axis = MagicMock()
    plt_mod.savefig = MagicMock()
    plt_mod.show = MagicMock()

    mpl_mod = types.ModuleType("matplotlib")
    mpl_mod.pyplot = plt_mod

    np_mod = types.ModuleType("numpy")
    np_mod.ndarray = _FakeArray
    np_mod.array = MagicMock(side_effect=_FakeArray)

    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)

    pil_image_mod = types.ModuleType("PIL.Image")
    pil_image_mod.fromarray = MagicMock(side_effect=lambda x: ("pil", x))
    pil_mod = types.ModuleType("PIL")
    pil_mod.Image = pil_image_mod

    metaseg_mod = types.ModuleType("metaseg")
    generator_mod = types.ModuleType("metaseg.generator")
    generator_mod.SamPredictor = MagicMock()
    generator_mod.sam_model_registry = {"vit_b": MagicMock(return_value=MagicMock())}

    utils_mod = types.ModuleType("metaseg.utils")
    utils_mod.download_model = MagicMock(return_value="vit_b.pth")
    utils_mod.load_image = MagicMock(return_value="loaded_image")
    utils_mod.multi_boxes = MagicMock()
    utils_mod.plt_load_box = MagicMock()
    utils_mod.plt_load_mask = MagicMock()

    stubs = {
        "cv2": cv2_mod,
        "matplotlib": mpl_mod,
        "matplotlib.pyplot": plt_mod,
        "numpy": np_mod,
        "torch": torch_mod,
        "PIL": pil_mod,
        "PIL.Image": pil_image_mod,
        "metaseg": metaseg_mod,
        "metaseg.generator": generator_mod,
        "metaseg.utils": utils_mod,
    }

    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            "sahi_predictor_under_test", MODULE_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, stubs


def test_sahi_sliced_predict_keeps_sliced_predictions():
    module, _ = _load_sahi_predictor()

    bbox = MagicMock()
    bbox.to_xyxy.return_value = [10, 20, 30, 40]
    sliced_pred = MagicMock(bbox=bbox)
    sliced_result = MagicMock(object_prediction_list=[sliced_pred])
    unsliced_result = MagicMock(object_prediction_list=[])

    sahi_mod = types.ModuleType("sahi")
    sahi_mod.AutoDetectionModel = MagicMock()
    sahi_predict_mod = types.ModuleType("sahi.predict")
    sahi_predict_mod.get_sliced_prediction = MagicMock(return_value=sliced_result)
    sahi_predict_mod.get_prediction = MagicMock(return_value=unsliced_result)

    with patch.dict(
        sys.modules,
        {"sahi": sahi_mod, "sahi.predict": sahi_predict_mod},
    ):
        boxes = module.sahi_sliced_predict(
            image_path="image.png",
            detection_model_type="yolov8",
            detection_model_path="best.pt",
            conf_th=0.25,
            image_size=640,
            slice_height=256,
            slice_width=256,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
        )

    assert boxes == [[10, 20, 30, 40]]


@pytest.mark.parametrize("empty_boxes", [[], None])
def test_sahi_image_predict_handles_empty_or_none_boxes(empty_boxes):
    module, _ = _load_sahi_predictor()
    seg = module.SahiAutoSegmentation()

    result = seg.image_predict(
        source="image.png",
        model_type="vit_b",
        input_box=empty_boxes,
        show=False,
        save=False,
    )

    assert result == ([], [], [])


def test_sahi_image_predict_empty_boxes_with_save():
    module, stubs = _load_sahi_predictor()
    seg = module.SahiAutoSegmentation()

    result = seg.image_predict(
        source="image.png",
        model_type="vit_b",
        input_box=[],
        show=False,
        save=True,
    )

    stubs["matplotlib.pyplot"].savefig.assert_called_once_with(
        "output.png", bbox_inches="tight"
    )
    assert result == ("pil", "cv2_image")


def test_sahi_image_predict_with_box_list():
    module, stubs = _load_sahi_predictor()

    fake_mask = MagicMock()
    fake_mask.cpu.return_value.numpy.return_value = "mask_np"
    fake_box = MagicMock()
    fake_box.cpu.return_value.numpy.return_value = "box_np"

    predictor_instance = stubs["metaseg.generator"].SamPredictor.return_value
    predictor_instance.predict_torch.return_value = (
        [fake_mask],
        ["iou"],
        ["low_res"],
    )
    stubs["metaseg.utils"].multi_boxes.return_value = ([fake_box], "transformed_boxes")

    seg = module.SahiAutoSegmentation()
    masks, iou_predictions, low_res_masks = seg.image_predict(
        source="image.png",
        model_type="vit_b",
        input_box=[[10, 20, 30, 40]],
        show=False,
        save=False,
    )

    assert masks == [fake_mask]
    assert iou_predictions == ["iou"]
    assert low_res_masks == ["low_res"]
    stubs["metaseg.utils"].plt_load_mask.assert_called_once()
    stubs["metaseg.utils"].plt_load_box.assert_called_once()


def test_sahi_image_predict_with_single_box():
    module, stubs = _load_sahi_predictor()

    single_mask = _FakeArray([[True, False], [False, True]])
    expected_masks = _FakeArray([single_mask])
    expected_iou = _FakeArray([0.95])
    expected_low_res = _FakeArray([[[0.0]]])

    predictor_instance = stubs["metaseg.generator"].SamPredictor.return_value
    predictor_instance.predict.return_value = (
        expected_masks,
        expected_iou,
        expected_low_res,
    )

    seg = module.SahiAutoSegmentation()
    masks, iou_predictions, low_res_masks = seg.image_predict(
        source="image.png",
        model_type="vit_b",
        input_box=[10.0, 20.0, 30.0, 40.0],
        show=False,
        save=False,
    )

    assert masks == expected_masks
    assert iou_predictions == expected_iou
    assert low_res_masks == expected_low_res
    stubs["metaseg.utils"].plt_load_mask.assert_called_once_with(
        single_mask, "ax", random_color=False
    )
    stubs["metaseg.utils"].plt_load_box.assert_called_once_with(
        _FakeArray([10.0, 20.0, 30.0, 40.0]), "ax"
    )
