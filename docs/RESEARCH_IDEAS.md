# Research problems for a Hailo-8 wearable

*Compiled 2026-12-24. These are ideas, not results. Apart from a quick web search on multi-model scheduling, no literature review has been done, so novelty is not established for any of them.*

Hardware: Raspberry Pi 5 with a Hailo-8 (26 TOPS, PCIe), two cameras, HailoRT 4.23. Background measurements are in [the paper](../paper/depthpro2_hailo/main.pdf). All depth errors quoted here are against the full-precision model, **not true distance**.

## Where to start

| Aim | Problem | First experiment |
|---|---|---|
| Safety, with data already in hand | A1, rare catastrophic failures (pair with A5) | Compare activations layer by layer on a pair of frames where the failure switches on and off |
| Systems paper | C1, deadline-aware scheduling | Run depth and a small detector together, sweep scheduler settings |
| Useful to the wearer | B2, drop-offs and thin obstacles | Collect labelled examples on walks |
| Useful to other Hailo developers | D1, automatic porting of transformers | Predict per-layer loss before compiling |

## A. Depth accuracy under quantisation

1. **Rare catastrophic failures.** The retrained builds are more than 50 % off on 7-18 of 4,238 normal-light frames (the non-retrained build p9: 54). One grey level can switch a failure on or off. Which layer causes it, and can it be detected or prevented?
2. **Range sets and hidden conditions.** Rotated builds broke in the dark when only 1 of 256 range-setting pictures was dark; darkening 32 of them fixed it. A 48-picture test never showed the problem. Why does rotation make the model so sensitive to range coverage, and can range and test pictures be chosen to expose such gaps?
3. **Retraining when the simulator does not match the chip.** For build p9, Hailo's simulator differed from the chip by 9.5 % typical. Can a correction be learned from chip outputs, or the chip be put in the training loop?
4. **Errors that matter for walking.** Which depth errors cause missed or false warnings, and does training for those beat training for average error? Needs true distances, perhaps from offline stereo.
5. **Knowing when not to trust the depth.** Can cheap checks on the Pi's processor (frame-to-frame consistency, floor geometry, brightness) flag bad frames?
6. **Failing safely.** On 2026-12-22 the chip failed and the whole vest went silent, including its watchdog thread. A monitor in a separate process has been proposed, not built. Measuring how such devices fail could support a systems paper.

## B. The vest

1. **What to say, and when.** Which obstacles are worth a warning? Needs user trials and probably ethics approval.
2. **Negative and thin obstacles.** Drop-offs, down-stairs, wires, glass, overhanging branches. The staircase detector is currently off with Depth Pro 2.
3. **Walkable path from one camera**, using recorded walks, labelled partly by where the wearer actually walked.

## C. Several models on one chip

What can be controlled:

- **At run time** (checked on HailoRT 4.23): the built-in scheduler is round-robin only, with per-model priority, threshold, timeout and batch size. It can be turned off (`NONE`) so the Pi decides which model to activate.
- **At compile time** (from general knowledge of the Dataflow Compiler, not checked on version 3.34): joining models into one file, per-part resource limits, and to some degree context splitting.

As far as we know the built-in scheduler has no deadlines, and a model cannot be interrupted partway through a context.

1. **Deadline-aware scheduling.** Depth every frame, a detector less often. Does a custom scheduler cut warning delay compared with round-robin?
2. **Compile for sharing.** A model compiled to be fastest alone may be a poor neighbour. Can resource limits and context splits be chosen for the whole set?
3. **A switching-cost model.** Weights are reloaded over PCIe on a switch. A forum user [measured about 5 ms](https://community.hailo.ai/t/context-switching-latency-on-hailo-10h/19342) for two common models (not verified by us). Predict this cost from the compiled files.
4. **Scene-dependent scheduling.** Run the detector more often when depth changes or the wearer walks fast.
5. **Shared backbone against separate models.** One network with several outputs avoids switching but needs joint training.

First experiment (no retraining): depth plus one small detector; sweep scheduler settings and batch size; record frame rate, worst-case delay and temperature. Run it with the vest service stopped.

Related reading: [scheduler settings used together](https://community.hailo.ai/t/how-to-apply-priority-threshold-timeout-together-in-hailort-scheduler/18476), [using multiple model files](https://community.hailo.ai/t/preferred-way-to-use-multiple-hef-files-on-a-single-device/17681).

## D. Systems and deployment

1. **Automatic porting of transformers.** Predict which layers will lose accuracy or speed before compiling.
2. **Energy and heat on a wearable.** Energy per useful warning; how throttling changes delay over a long walk.
3. **Learning on the device.** A small correction on the Pi's processor for new places or lighting, since the compiled model is fixed.
4. **Adaptive accuracy.** Switch between fast and accurate models by risk, heat or battery.
5. **Splitting work between processor and chip.** Motion tracking between network frames, judged by warning delay rather than frame rate.
