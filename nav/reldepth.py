"""Relative (affine-invariant inverse) depth from Depth Anything V2 small on the Hailo-8.
Gives clean, coherent surfaces but NO metric scale: nav/depth.py fits it to the stereo disparity and uses it to clean that disparity."""
import numpy as np, cv2
from hailo_platform import (HEF, VDevice, HailoStreamInterface, ConfigureParams,
                            InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType)

HEF_PATH = "/home/admin/navigation/models/depth_anything_v2_vits.hef"


class RelDepth:
    def __init__(self, target=None, hef_path=HEF_PATH):
        self.hef = HEF(hef_path); self.target = target or VDevice()
        self.ng = self.target.configure(self.hef, ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe))[0]
        self.inp = InputVStreamParams.make(self.ng, format_type=FormatType.UINT8)
        self.out = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        info = self.hef.get_input_vstream_infos()[0]; self.name = info.name; self.size = (info.shape[1], info.shape[0])
        self.shared = target is not None; self._ctx = None if self.shared else self.ng.activate(self.ng.create_params())
        if self._ctx: self._ctx.__enter__()
        self._pipe = InferVStreams(self.ng, self.inp, self.out); self._pipe.__enter__()

    def infer(self, bgr):
        """bgr (any size) -> float32 HxW (model size), higher = nearer, arbitrary scale/shift."""
        rgb = cv2.cvtColor(cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return list(self._pipe.infer({self.name: rgb[None]}).values())[0][0, :, :, 0].astype(np.float32)

    def close(self):
        for f in (lambda: self._pipe.__exit__(None, None, None), lambda: self._ctx and self._ctx.__exit__(None, None, None)):
            try: f()
            except Exception: pass
