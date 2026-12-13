# Models (not stored in git)

`nav/detector.py` uses the Hailo-8 detector shipped with the Hailo packages: `/usr/share/hailo-models/yolov8s_h8.hef`.

`nav/reldepth.py` (optional depth-fusion mode) expects `models/depth_anything_v2_vits.hef` from the Hailo Model Zoo (Hailo-8, v2.20.0):

    curl -L -o models/depth_anything_v2_vits.hef \
      https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.20.0/hailo8/depth_anything_v2_vits.hef
    sha256sum models/depth_anything_v2_vits.hef   # 366a3a540a62d9b6e9089850250e29fd9cbd7d814139f881ba63d6bb2a6f8b48

Without it the service still runs; the "Depth: FUSION" option is then reported as unavailable.
