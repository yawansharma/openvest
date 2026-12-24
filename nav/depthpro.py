"""Depth Pro 2 Small on the Hailo-8: metric depth from ONE camera picture (left, rectified). EXPERIMENTAL depth source for the vest, off until its button is pressed.
Measured on the chip against the original model (not against a tape measure), 292 pictures, dk1.hef (live.hef since 2026-12-23): typical error 5.3 %, worst picture 53 %,
18 % of things under 1.5 m read over a quarter TOO FAR, so warnings can come late; rare pictures (13 of 4,238 in normal light) are badly wrong. Weights are research / non-commercial: never commit the .hef.  Model file: models/depthpro2/live.hef if present, else p9.hef (override: DP2_HEF)."""
import os, numpy as np, cv2
from hailo_platform import HEF, HailoStreamInterface, ConfigureParams, InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "depthpro2")


def model_path():
    p = os.environ.get("DP2_HEF") or next((q for q in (DIR + "/live.hef", DIR + "/p9.hef") if os.path.exists(q)), DIR + "/p9.hef")
    return os.path.realpath(p)


class DepthPro2:
    def __init__(self, target, hef_path=None):
        """target = the vest's shared VDevice (model scheduler on)."""
        self.path = hef_path or model_path(); self.label = os.path.basename(self.path)[:-4]; self.hef = HEF(self.path)
        self.ng = target.configure(self.hef, ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe))[0]
        i = self.hef.get_input_vstream_infos()[0]; self.name = i.name; self.size = (i.shape[1], i.shape[0])
        self.pipe = InferVStreams(self.ng, InputVStreamParams.make(self.ng, format_type=FormatType.UINT8), OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)); self.pipe.__enter__()

    def inverse(self, bgr):
        """Rectified left picture (any size) -> inverse depth at model size. Metres = (focal length / picture width) / this.  Raises if the answer is not a usable map."""
        x = cv2.cvtColor(cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)          # same preparation as the calibration and test pictures
        v = np.asarray(list(self.pipe.infer({self.name: x[None]}).values())[0], np.float32).reshape(self.size[1], self.size[0])
        if not np.isfinite(v).all() or v.max() <= 0: raise RuntimeError("Depth Pro 2 gave an empty map")
        return v

    def close(self):
        try: self.pipe.__exit__(None, None, None)
        except Exception: pass
