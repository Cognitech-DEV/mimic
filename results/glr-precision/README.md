# GLR precision benchmark (2026-12-23)

Model: google/glr-v4 edge_xxs fp32 TFLite (33,359,088 B, SHA-256
3bc19356...cb174, verified against official checksums). Official
release is binary-only, so fp16/int8 are weight-only flatbuffer
surgery (`harness/glr_quantize.py`): constant weights >4KB rewritten
(fp16, or per-channel symmetric int8) + Dequantize ops; compute stays
fp32 after dequantization. fp8 has no LiteRT Android runtime path and
is simulation-only.

60 frames sampled from local RAVDESS clips, center-crop 448x448.
Deviation is per-landmark Euclidean distance vs fp32 output (px).
Latency: host CPU, 4 threads, relative only — phone fps unverified.

Findings: fp16 halves size with negligible deviation (0.03 px mean);
int8 quarters size but deviation is material (1.26 px mean, p95
3.78 px) even per-channel — needs calibration/QAT or mixed precision
before use. Latency unchanged on CPU as expected (dequant + fp32
compute); acceleration must come from GPU fp16 delegate or quantized
kernels on device.
