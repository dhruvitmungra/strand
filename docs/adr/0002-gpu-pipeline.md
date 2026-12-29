# 2. Keep frames on the GPU

**Status:** accepted, December 2026. Revisit after the phase 0 phone test.

## Context

Copying a frame from GPU to CPU and back can cost more than running a small network.

## Decision

- Our shaders and ONNX Runtime Web share one WebGPU device. The network reads and writes GPU buffers
  directly. The runtime creates the device and we borrow it: version 1.31.1 rejects buffers from a
  device it was given. A one-operation model stays loaded so the device outlives model changes.
- One exception: MediaPipe's hair mask is read back, at 256×256, because it runs on WebGL.
- Everything runs on the main thread in phase 0 so each stage can be timed on its own.
- WebGPU is required. Running this network on the CPU would be too slow to count as live.

- Hair is found with MediaPipe's small hair model, on every other frame. Measured on an Apple Silicon
  Mac at 720×960, tracking took about 36 ms of every frame with the larger multi-class model, against
  5 to 16 ms for our network. The small model took 12 ms instead of 24 ms, and its download is 0.8 MB
  instead of 16.4 MB. Its mask is slightly softer, which is fine for deciding what to hide.

## Consequences

- Browsers without WebGPU get a clear message for now. A reduced version showing only the 3D shape
  comes later.
- Moving tracking to a worker may raise the frame rate, at the cost of one frame of delay.
- GPUs without 16-bit floats load a 32-bit copy of the network, about twice the size.
