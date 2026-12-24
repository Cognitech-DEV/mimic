"""GLR input-resolution + ROI-crop relative experiment (phase-2 pair 1, eng).

Questions (Fold8 fp16 GLR ~9-10 fps, gate >=10 sustained):
1. Can GLR run below 448 input, and at what landmark/solver deviation
   and relative latency? The shipped graph hard-fixes 448: a learned
   separable pooling tokenizer maps the 28x28 stem output to 10x10
   tokens (reshape [28,7168] + [28,10] pooling matrices), so plain
   resize_tensor_input fails. Two routes are measured:
   a. surgery: edit the two reshape constants and interpolate the
      [28,10] pooling matrices to [N/16,10] (linear, x28/S sum
      compensation) in the fp16 flatbuffer, then run truly at N.
   b. proxy: downsample the ROI to N and upsample back to 448
      (information-loss bound if a native N model existed; latency
      stays 448, so no speed claim).
2. Canonical ROI crop (metadata roi_info: detector box, expansion
   0.2, constant padding) vs center crop, at 448. Expansion read as
   side x1.2 primary, x1.4 (0.2 per side) as sensitivity. Detector
   is the BlazeFace model bundled in face_landmarker.task. Note E1
   used a landmark-bbox crop, not a detector box.

Reference for all deviations: canonical ROI x1.2 at 448, expressed in
448-ROI px (crop configs mapped through original-image coordinates).
Solver: GlrExpressionSolver reprojection + expression-coefficient
deviation vs the same reference. Latency: host CPU, fp16, XNNPACK,
4 threads, interleaved rounds; ratios only, never phone fps.
Frames: RAVDESS mid-frame of 40 clips evenly spaced over the
sorted clip list (all actors/emotions, evaluation
only, aggregate metrics only). CREMA-D untouched (frozen validation).
"""
import csv, json, pathlib, sys, tempfile, time, zipfile
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'glr_resolution_out'
OUT.mkdir(parents=True, exist_ok=True)
RES = [384, 320, 256]


def make_surgery_model(n, dst):
    """fp16 GLR flatbuffer edited to accept n x n input (see docstring)."""
    import flatbuffers
    import ai_edge_litert.schema_py_generated as s
    side = n // 16
    data = open(ROOT / 'glr/model_fp16.tflite', 'rb').read()
    m = s.ModelT.InitFromObj(s.Model.GetRootAs(data, 0))
    sg = m.subgraphs[0]
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if isinstance(v, int)}

    def set_const(ti, arr):
        t = sg.tensors[ti]; t.shape = list(arr.shape)
        m.buffers[t.buffer].data = arr.tobytes()

    for op in sg.operators:
        code = names.get(m.operatorCodes[op.opcodeIndex].builtinCode)
        if code == 'RESHAPE':
            ti = op.inputs[1]; buf = m.buffers[sg.tensors[ti].buffer]
            if buf.data is None:
                continue
            v = list(np.frombuffer(bytes(buf.data), dtype=np.int32))
            if v == [28, 7168]:
                set_const(ti, np.array([side, 256 * side], dtype=np.int32))
            elif v == [10, 28, 256]:
                set_const(ti, np.array([10, side, 256], dtype=np.int32))
        elif code == 'BATCH_MATMUL':
            for ti in op.inputs:
                if list(sg.tensors[ti].shape) == [28, 10]:
                    w = np.frombuffer(bytes(m.buffers[sg.tensors[ti].buffer].data),
                                      dtype=np.float32).reshape(28, 10)
                    xo, xn = np.linspace(0, 1, 28), np.linspace(0, 1, side)
                    out = np.stack([np.interp(xn, xo, w[:, j]) for j in range(10)], axis=1)
                    set_const(ti, (out * 28.0 / side).astype(np.float32))
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), b'TFL3')
    open(dst, 'wb').write(b.Output())


def flops_breakdown():
    """MACs by graph section from fp32 tensor shapes.

    Spatial section = ops up to token formation (output [1,100,256]);
    its cost scales ~(N/448)^2 in a native-N model. Token transformer
    + landmark head are fixed. Elementwise ops counted at output
    numel (small next to conv/FC)."""
    import ai_edge_litert.schema_py_generated as s
    data = open(ROOT / 'glr/model_fp32.tflite', 'rb').read()
    m = s.ModelT.InitFromObj(s.Model.GetRootAs(data, 0))
    sg = m.subgraphs[0]
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if isinstance(v, int)}
    spatial = fixed = 0.0
    seen_tokens = False
    for op in sg.operators:
        code = names.get(m.operatorCodes[op.opcodeIndex].builtinCode)
        ins = [list(sg.tensors[t].shape) for t in op.inputs]
        outs = [list(sg.tensors[t].shape) for t in op.outputs]
        out_numel = float(np.prod(outs[0])) if outs and outs[0] else 0.0
        if code == 'CONV_2D':
            macs = out_numel * ins[1][1] * ins[1][2] * ins[1][3]
        elif code == 'DEPTHWISE_CONV_2D':
            macs = out_numel * ins[1][1] * ins[1][2]
        elif code == 'FULLY_CONNECTED':
            macs = out_numel * ins[1][1]
        elif code == 'BATCH_MATMUL':
            macs = float(np.prod(ins[0][:-1])) * ins[0][-1] * ins[1][-1] \
                if len(ins) > 1 and ins[1] else out_numel
        elif code in ('RESHAPE', 'TRANSPOSE', 'CAST'):
            macs = 0.0
        else:
            macs = out_numel
        if seen_tokens:
            fixed += macs
        else:
            spatial += macs
        if outs and outs[0] == [1, 100, 256]:
            seen_tokens = True
    rows = [{'section': 'spatial_stem_tokenizer', 'macs_m': round(spatial / 1e6, 1),
             'share': round(spatial / (spatial + fixed), 4)},
            {'section': 'fixed_token_head', 'macs_m': round(fixed / 1e6, 1),
             'share': round(fixed / (spatial + fixed), 4)}]
    for n in RES:
        ratio = (spatial * (n / 448) ** 2 + fixed) / (spatial + fixed)
        rows.append({'section': f'est_latency_ratio_{n}', 'macs_m': '',
                     'share': round(ratio, 4)})
    return rows


def crop_square(frame, cx, cy, side, out=448):
    """Square crop with constant (black) padding, resized to out."""
    h, w = frame.shape[:2]
    side_i = int(round(side))
    x0, y0 = int(round(cx - side_i / 2)), int(round(cy - side_i / 2))
    src = np.zeros((side_i, side_i, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side_i), min(h, y0 + side_i)
    src[sy0 - y0:sy0 - y0 + (sy1 - sy0),
        sx0 - x0:sx0 - x0 + (sx1 - sx0)] = frame[sy0:sy1, sx0:sx1]
    img = cv2.cvtColor(cv2.resize(src, (out, out)), cv2.COLOR_BGR2RGB)
    return img, float(x0), float(y0), float(side_i)


def main():
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from glr_expression_solver import GlrExpressionSolver

    # --- frames + detector boxes ---
    with tempfile.TemporaryDirectory() as td:
        det_path = pathlib.Path(td) / 'face_detector.tflite'
        with zipfile.ZipFile(ROOT / 'data/face_landmarker.task') as z:
            det_path.write_bytes(z.read('face_detector.tflite'))
        detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(det_path)),
            min_detection_confidence=0.5))
        all_clips = sorted((ROOT / 'data/clips').glob('01-01-*.mp4'))
        clips = [all_clips[i] for i in np.linspace(0, len(all_clips) - 1, 40).astype(int)]
        frames, det_miss = [], 0
        for c in clips:
            cap = cv2.VideoCapture(str(c))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
            ok, f = cap.read(); cap.release()
            if not ok:
                continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            d = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not d.detections:
                det_miss += 1
                continue
            b = d.detections[0].bounding_box
            frames.append({'clip': c.name, 'frame': f,
                           'det': (b.origin_x + b.width / 2, b.origin_y + b.height / 2,
                                   float(max(b.width, b.height)))})
    print('frames', len(frames), 'det_miss', det_miss, flush=True)

    # --- prepare inputs per config ---
    # config -> list of (input uint8 array or ('proxy', n, roi448), x0, y0, side)
    inputs = {}
    for fr in frames:
        f, (cx, cy, dw) = fr['frame'], fr['det']
        h, w = f.shape[:2]
        specs = {'center448': (w / 2, h / 2, float(min(h, w))),
                 'roi12_448': (cx, cy, dw * 1.2),
                 'roi14_448': (cx, cy, dw * 1.4)}
        for name, (ccx, ccy, side) in specs.items():
            img, x0, y0, sd = crop_square(f, ccx, ccy, side)
            inputs.setdefault(name, []).append((img, x0, y0, sd))
        roi_img, x0, y0, sd = inputs['roi12_448'][-1]
        for n in RES:
            small = cv2.resize(roi_img, (n, n), interpolation=cv2.INTER_AREA)
            inputs.setdefault(f'surgery{n}', []).append((small, x0, y0, sd))
            inputs.setdefault(f'proxy{n}', []).append((('proxy', n, roi_img), x0, y0, sd))

    # --- interpreters ---
    tmp = pathlib.Path(tempfile.mkdtemp())
    models = {}
    base = Interpreter(model_path=str(ROOT / 'glr/model_fp16.tflite'), num_threads=4,
                       experimental_op_resolver_type=OpResolverType.AUTO)
    base.allocate_tensors()
    models['base'] = base
    resize_probe = {}
    for n in RES:
        # plain resize of the shipped graph (expected to fail)
        try:
            it = Interpreter(model_path=str(ROOT / 'glr/model_fp16.tflite'), num_threads=4,
                             experimental_op_resolver_type=OpResolverType.AUTO)
            idx = it.get_input_details()[0]['index']
            it.resize_tensor_input(idx, [1, n, n, 3]); it.allocate_tensors()
            it.set_tensor(idx, np.zeros((1, n, n, 3), dtype=np.uint8)); it.invoke()
            resize_probe[n] = 'ok'
        except Exception as e:
            resize_probe[n] = f'fail: {str(e)[:120]}'
        p = tmp / f'glr_surgery_{n}.tflite'
        make_surgery_model(n, p)
        it = Interpreter(model_path=str(p), num_threads=4,
                         experimental_op_resolver_type=OpResolverType.AUTO)
        idx = it.get_input_details()[0]['index']
        it.resize_tensor_input(idx, [1, n, n, 3]); it.allocate_tensors()
        models[f'surgery{n}'] = it
    print('plain resize probe:', resize_probe, flush=True)

    def run_one(cfg, item):
        data = item[0]
        if isinstance(data, tuple):  # proxy: down-up then base model
            _, n, roi = data
            img = cv2.resize(cv2.resize(roi, (n, n), interpolation=cv2.INTER_AREA),
                             (448, 448), interpolation=cv2.INTER_LINEAR)
            it = models['base']
        else:
            img = data
            it = models[cfg] if cfg.startswith('surgery') else models['base']
        inp = it.get_input_details()[0]['index']
        outs = [d['index'] for d in it.get_output_details()]
        it.set_tensor(inp, img[None]); it.invoke()
        return it.get_tensor(outs[0])[0].copy(), it.get_tensor(outs[1])[0].copy()

    configs = ['roi12_448', 'center448', 'roi14_448'] + \
              [f'proxy{n}' for n in RES] + [f'surgery{n}' for n in RES]
    # warmup
    for cfg in configs:
        run_one(cfg, inputs[cfg][0])
    # interleaved latency rounds; keep round-0 outputs for deviation
    lat = {c: [] for c in configs}
    preds = {}
    for rnd in range(3):
        order = configs[rnd:] + configs[:rnd]
        for cfg in order:
            for i, item in enumerate(inputs[cfg]):
                t0 = time.perf_counter()
                lm, var = run_one(cfg, item)
                lat[cfg].append((time.perf_counter() - t0) * 1000)
                if rnd == 0:
                    preds.setdefault(cfg, []).append((lm, var))
        print('round', rnd, flush=True)

    # --- deviation + solver vs roi12_448 reference ---
    solver = GlrExpressionSolver()
    ref_items = inputs['roi12_448']
    ref_lm_orig, ref_coeff, ref_reproj = [], [], []
    for (lm, var), (_, x0, y0, sd) in zip(preds['roi12_448'], ref_items):
        ref_lm_orig.append(np.stack([x0 + lm[:, 0] / 448 * sd,
                                     y0 + lm[:, 1] / 448 * sd], axis=1))
        c, rp = solver.solve(lm, var)
        ref_coeff.append(c); ref_reproj.append(rp)
    ref_coeff = np.array(ref_coeff)
    coeff_rms_ref = float(np.sqrt((ref_coeff ** 2).mean()))
    base_lat = float(np.median(lat['roi12_448']))

    rows = []
    for cfg in configs:
        devs, reprojs, reprojs_orig, coeff_dev, cosines, var_means = [], [], [], [], [], []
        for i, ((lm, var), (_, x0, y0, sd)) in enumerate(zip(preds[cfg], inputs[cfg])):
            lm_orig = np.stack([x0 + lm[:, 0] / 448 * sd,
                                y0 + lm[:, 1] / 448 * sd], axis=1)
            # deviation in reference ROI px
            devs.append(np.linalg.norm(lm_orig - ref_lm_orig[i], axis=1)
                        * 448 / ref_items[i][3])
            c, rp = solver.solve(lm, var)
            reprojs.append(rp)
            reprojs_orig.append(rp * sd / 448)  # original-image px, crop-comparable
            coeff_dev.append(np.sqrt(((c - ref_coeff[i]) ** 2).mean()))
            denom = np.linalg.norm(c) * np.linalg.norm(ref_coeff[i])
            cosines.append(float(c @ ref_coeff[i] / denom) if denom else 1.0)
            var_means.append(float(var.mean()) * (sd / 448) ** 2)  # orig px^2
        dev = np.concatenate(devs)
        rows.append({
            'config': cfg,
            'latency_ms_median': round(float(np.median(lat[cfg])), 2),
            'latency_ratio_vs_roi448': round(float(np.median(lat[cfg])) / base_lat, 3),
            'dev_px_median': round(float(np.median(dev)), 3),
            'dev_px_mean': round(float(dev.mean()), 3),
            'dev_px_p95': round(float(np.percentile(dev, 95)), 3),
            'dev_px_max': round(float(dev.max()), 2),
            'variance_mean_orig_px2': round(float(np.mean(var_means)), 2),
            'solver_reproj_px_mean': round(float(np.mean(reprojs)), 2),
            'solver_reproj_px_p95': round(float(np.percentile(reprojs, 95)), 2),
            'solver_reproj_orig_px_mean': round(float(np.mean(reprojs_orig)), 2),
            'coeff_rms_dev': round(float(np.mean(coeff_dev)), 6),
            'coeff_rms_dev_rel': round(float(np.mean(coeff_dev)) / coeff_rms_ref, 4) if coeff_rms_ref else 0,
            'coeff_cosine_mean': round(float(np.mean(cosines)), 4),
        })
        print(rows[-1], flush=True)

    with open(OUT / 'glr_resolution.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    flops = flops_breakdown()
    with open(OUT / 'glr_flops.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(flops[0])); w.writeheader(); w.writerows(flops)
    meta = {'frames': len(frames), 'det_miss': det_miss,
            'clips': [f['clip'] for f in frames],
            'plain_resize_probe': {str(k): v for k, v in resize_probe.items()},
            'coeff_rms_ref': round(coeff_rms_ref, 8),
            'ref_reproj_px_mean': round(float(np.mean(ref_reproj)), 2),
            'det_side_px_mean': round(float(np.mean([f['det'][2] for f in frames])), 1),
            'roi12_side_px_mean': round(float(np.mean([i[3] for i in ref_items])), 1)}
    json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    res_cfgs = [r for r in rows if r['config'] != 'roi12_448']
    labels = [r['config'] for r in res_cfgs]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, [r['dev_px_mean'] for r in res_cfgs], 0.4, label='mean')
    axes[0].bar(x + 0.2, [r['dev_px_p95'] for r in res_cfgs], 0.4, alpha=.55, label='p95')
    axes[0].set_xticks(x, labels)
    axes[0].axhline(1.26, color='r', ls='--', label='int8 mean (rejected)')
    axes[0].set_ylabel('landmark deviation px @448 ROI')
    axes[0].set_title('Deviation vs canonical ROI 448')
    axes[0].tick_params(axis='x', rotation=35); axes[0].legend()
    axes[1].bar(labels, [r['latency_ratio_vs_roi448'] for r in res_cfgs])
    axes[1].axhline(1.0, color='k', lw=.8)
    axes[1].set_ylabel('latency ratio vs ROI 448 (host, relative)')
    axes[1].set_title('Relative latency (fp16 XNNPACK 4T)')
    axes[1].tick_params(axis='x', rotation=35)
    plt.tight_layout(); plt.savefig(OUT / 'glr_resolution.png', dpi=150)
    print('saved', OUT)


if __name__ == '__main__':
    main()
