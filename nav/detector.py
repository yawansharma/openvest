"""YOLOv8s object detection on the Hailo-8 (on-chip NMS, COCO-80)."""
import numpy as np, cv2
from hailo_platform import (HEF, VDevice, HailoStreamInterface, ConfigureParams,
                            InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType)

HEF_PATH = "/usr/share/hailo-models/yolov8s_h8.hef"
COCO = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
 "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant",
 "bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
 "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
 "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot",
 "hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop",
 "mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock",
 "vase","scissors","teddy bear","hair drier","toothbrush"]


class Detector:
    def __init__(self, hef_path=HEF_PATH, conf=0.4, target=None):
        self.conf = conf; self.shared = target is not None      # shared = one VDevice with the model scheduler (several nets on the chip)
        self.hef = HEF(hef_path)
        self.target = target or VDevice()
        params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.ng = self.target.configure(self.hef, params)[0]
        self.ng_params = self.ng.create_params()
        self.inp = InputVStreamParams.make(self.ng, format_type=FormatType.UINT8)
        self.out = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        self.in_name = self.hef.get_input_vstream_infos()[0].name
        self.size = self.hef.get_input_vstream_infos()[0].shape[:2][::-1]  # (w,h)
        self._ctx = None if self.shared else self.ng.activate(self.ng_params)
        if self._ctx: self._ctx.__enter__()
        self._pipe = InferVStreams(self.ng, self.inp, self.out); self._pipe.__enter__()

    def detect(self, bgr):
        """bgr image -> list of dict(label, score, box=(x1,y1,x2,y2) in ORIGINAL pixels)."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, self.size), cv2.COLOR_BGR2RGB)
        res = self._pipe.infer({self.in_name: np.expand_dims(rgb, 0)})
        out = list(res.values())[0][0]          # list (per class) of [N,5] arrays: y1,x1,y2,x2,score
        dets = []
        for cls, arr in enumerate(out):
            for y1, x1, y2, x2, sc in np.asarray(arr).reshape(-1, 5):
                if sc >= self.conf:
                    dets.append(dict(label=COCO[cls], score=float(sc),
                                     box=(int(x1*w), int(y1*h), int(x2*w), int(y2*h))))
        return dets

    def close(self):
        """Release in strict order: vstreams -> network group -> VDevice (skipping this can wedge the NPU)."""
        for f in (lambda: self._pipe.__exit__(None, None, None), lambda: self._ctx and self._ctx.__exit__(None, None, None),
                  lambda: (not self.shared) and self.target.release()):
            try: f()
            except Exception: pass
        self._pipe = self._ctx = self.ng = self.target = None
