import numpy as np
import cv2
from uniaims.scalebar import ScalebarDetector
from uniaims.segment import Segmenter
from uniaims.utils import datautils, fileutils

from .results import EMData, Result, Scalebar
from typing import Any, Dict


class Extractor(object):
    def __init__(
        self, model_source="yolo", model_name="mobile_sam", model_config={}, scalebar_model=None
    ) -> None:
        super(Extractor, self).__init__()
        if scalebar_model is not None:
            self.scalebar_det = ScalebarDetector(
                statusbar_model=scalebar_model['statusbar_model_path'], scalebar_model=scalebar_model['scalebar_model_path'], ocr_model="", 
                det_model_dir=scalebar_model['det_model_path'], rec_model_dir=scalebar_model['rec_model_path'], cls_model_dir=scalebar_model['cls_model_path']
            )
        else:
            self.scalebar_det = ScalebarDetector(ocr_model="")

        self.segmenter = Segmenter(
            model_source=model_source, model_name=model_name, model_config=model_config
        )
        self.batch_size = 16

    def extract(self, input_str, skip_scalebar = False, skip_segment = False) -> Result:
        """
        Extracts particles from images specified by a file path, directory, or glob expression.

        Parameters:
        - input_str (str): A string that can be a file path, a directory path, or a glob expression.
        This string is used to identify the images for which particles are to be extracted.
        - ignore_thres (int): A threshold value. Particles that are closer to the image edge
        than this threshold will be ignored. Default is 2.

        Returns:
        - Result: An instance of the Result class containing the recognition results of the specified images.

        """
        file_list = fileutils.get_file_list(input_str)
        if len(file_list) == 0:
            return Result([])

        images = []
        for i, file in enumerate(file_list):
            image = datautils.read_file(file)
            if not isinstance(image, np.ndarray):
                image = np.array(image)
            images.append(image)
        em_datas = self._extract(images, skip_scalebar, skip_segment)
        for i in range(len(file_list)):
            em_datas[i].file_name = file_list[i]
        result = Result(em_datas)

        return result

    def _process_in_batches(self, imgs, process_function):
        results = []
        num_batches = (len(imgs) + self.batch_size - 1) // self.batch_size

        for i in range(num_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(imgs))
            batch_imgs = imgs[start_idx:end_idx]
            batch_result = process_function(batch_imgs)
            results.extend(batch_result)

        return results

    def extract_from_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        img_buffer_numpy = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(img_buffer_numpy, 1)
        image = datautils.reshape_to_3d(image).astype(np.uint8)
        emdata = self._extract(image)
        return emdata.get_result()

    def _postprocess(self, image_batch, scalebar_batch, segments_batch):
        em_datas = []
        for i, (image, scalebar, segments) in enumerate(
                zip(image_batch, scalebar_batch, segments_batch)):
            H, W = image.shape[0], image.shape[1]
            em_data = EMData(
                "",
                W,
                H,
                i,
                image,
                scalebar=scalebar,
                data=segments if segments is not None else [],
            )
            em_datas.append(em_data)

        return em_datas

    def _extract(self, input, skip_scalebar = False, skip_segment = False):
        if not isinstance(input, list):
            images = [input]
        else:
            images = input

        scalebars = [Scalebar()] * len(images) if skip_scalebar else self._process_in_batches(images, self.scalebar_det.predict)
        segments = [None] * len(images) if skip_segment else self._process_in_batches(images, self.segmenter.predict)
        emdatas = self._postprocess(images, scalebars, segments)

        if not isinstance(input, list):
            result = emdatas[0]
        else:
            result = emdatas
        return result
