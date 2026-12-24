# Rebuild this project after losing the Pi or the servers

| Part | Where |
|---|---|
| Code, docs, paper, server scripts | this repository, branch `navigation-prototype` |
| Models and retrained checkpoints | Hugging Face `nikhilrayaprolu/openvest-models` (private) |
| Recorded walks, calibration, training and test sets | Hugging Face `nikhilrayaprolu/openvest-data` (private) |

## The Pi

```bash
git clone -b navigation-prototype https://github.com/yawansharma/openvest.git ~/navigation
pip install -U huggingface_hub && hf auth login          # needs access to the private repositories
hf download nikhilrayaprolu/openvest-models --local-dir ~/openvest-models
hf download nikhilrayaprolu/openvest-data --repo-type dataset --local-dir ~/openvest-data   # optional
for d in ~/openvest-models ~/openvest-data; do (cd $d && sha256sum -c --quiet SHA256SUMS); done
rsync -a --exclude=.cache --exclude=.gitattributes --exclude=README.md --exclude=SHA256SUMS ~/openvest-models/ ~/openvest-data/ ~/navigation/
ln -sfn dk1.hef ~/navigation/models/depthpro2/live.hef
```

Then follow [SETUP.md](SETUP.md) (cameras, Hailo driver, service). The `nav` service and the settings that were live are in `deploy/`:

```bash
sudo cp -r ~/navigation/deploy/nav.service ~/navigation/deploy/nav.service.d /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now nav
```

`deploy/` assumes user `admin` and `/home/admin/navigation`. Camera lines in `/boot/firmware/config.txt`: `camera_auto_detect=0`, `dtoverlay=imx219,cam0`, `dtoverlay=imx219`. Versions used: Linux 6.18, HailoRT 4.23.0.

## A training and compile server

- Hailo Dataflow Compiler 3.34.0 (download from Hailo; not redistributable here). Package list: `server_data/freeze.txt` in the data repository.
- Training packages: see `tools/hailo_depthpro2/server/train/inst.sh`. Apple's code: github.com/apple/ml-depth-pro-2.
- Retraining pictures: `server_data/train/small.npz`. Public pictures: `server_data/train/photos/get.sh` rebuilds `extra.npz`.
- The scripts in `tools/hailo_depthpro2/server/` contain the old machine's paths; change them.

This restore procedure has **not** been tried on a clean machine.
