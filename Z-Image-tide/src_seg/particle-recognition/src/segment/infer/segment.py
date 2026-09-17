import time
import cv2
import torch
from loguru import logger
from uniaims.engine.results import SegData
from .segmodel import CellPoseModel, MockModel, YoloModel, BipartisModel, MockFibreModel, D2Model, MaskRCNNTemModel
from uniaims.config.constants import Polygon_key, Score_key


class Segmenter(object):
    def __init__(
        self, model_source="cellpose", model_name="cyto2", model_config={}, device=None
    ) -> None:
        super(Segmenter, self).__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_source == "cellpose":
            self.model = CellPoseModel(model_name, model_config, device=device)
        elif model_source == "d2":
            self.model = D2Model(model_config, device=device)
        elif model_source == "bipartis":
            self.model = BipartisModel(model_name, device=device)
        elif model_source == "yolo":
            self.model = YoloModel(model_name, model_config, device=device)
        elif model_source == "mock":
            self.model = MockModel(model_config)
        elif model_source == "mock_fibre_model":
            self.model = MockFibreModel(model_name, model_config, device=device)
        elif model_source == "maskrcnn_tem_model":
            self.model = MaskRCNNTemModel(model_name, model_config, device=device)
        else:
            raise NotImplementedError(
                "model type [%s] is not supported now." % model_source
            )
        logger.info("load model successfully!")

    @staticmethod
    def _is_valid_polygon(polygon):
        if cv2.contourArea(polygon) == 0:
            return False
        if polygon.shape[0] < 5:
            return False
        rotRect = cv2.minAreaRect(polygon)
        if rotRect[1][0] < 3 or rotRect[1][1] < 3:
            return False
        return True

    def predict(self, imgs):
        start_time = time.time()

        try:
            batch_ret = self.model.detect(imgs)
            valid_batch_ret = [
                [
                    SegData(instance_ret[Polygon_key], 0, instance_ret[Score_key])
                    for instance_ret in img_ret
                    if self._is_valid_polygon(instance_ret[Polygon_key])
                ]
                for img_ret in batch_ret
            ]
        except:
            logger.exception(f"segmenter error: return empty results for {len(imgs)} image(s).")
            return [[]] * len(imgs)

        end_time = time.time()
        logger.info(
            f"The executing time for {len(imgs)} images is {(end_time - start_time):.2f} seconds, {(end_time - start_time)/len(imgs):.2f} seconds per image.")
        return valid_batch_ret
