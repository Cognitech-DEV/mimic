"""Weight-only quantization of GLR edge_xxs TFLite by flatbuffer surgery.

Official release is a fp32 TFLite binary only (no source model), so
standard PTQ converters cannot be used. Constant fp32 weight tensors
>4KB are rewritten as fp16 or per-tensor symmetric int8 with a
Dequantize op inserted; compute remains fp32 after dequantization.
"""
import sys
import numpy as np
import flatbuffers
import ai_edge_litert.schema_py_generated as s

def quantize(src, dst, mode):
    data = open(src,'rb').read()
    model = s.ModelT.InitFromObj(s.Model.GetRootAs(data,0))
    sg = model.subgraphs[0]
    # add DEQUANTIZE opcode if absent
    deq_idx = next((i for i,c in enumerate(model.operatorCodes)
                    if c.builtinCode == s.BuiltinOperator.DEQUANTIZE), None)
    if deq_idx is None:
        code = s.OperatorCodeT(); code.builtinCode = s.BuiltinOperator.DEQUANTIZE
        model.operatorCodes.append(code); deq_idx = len(model.operatorCodes)-1
    replacements = {}  # old tensor idx -> dequant output idx
    new_ops = []
    for ti, t in enumerate(sg.tensors):
        buf = model.buffers[t.buffer]
        if t.type != s.TensorType.FLOAT32 or buf.data is None or len(buf.data) <= 4096:
            continue
        w = np.frombuffer(bytes(buf.data), dtype=np.float32)
        qt = s.TensorT(); qt.shape = list(t.shape); qt.name = (t.name.decode() if isinstance(t.name,bytes) else (t.name or '')) + f'_{mode}'
        if mode == 'fp16':
            q = w.astype(np.float16); qt.type = s.TensorType.FLOAT16
        else:
            shape = list(t.shape)
            if len(shape) >= 2:  # per-channel along axis 0
                w2 = w.reshape(shape[0], -1)
                scale = np.abs(w2).max(axis=1)/127.0
                scale[scale == 0] = 1.0
                q = np.clip(np.round(w2/scale[:,None]), -127, 127).astype(np.int8)
                qp = s.QuantizationParametersT()
                qp.scale = scale.astype(np.float32).tolist()
                qp.zeroPoint = [0]*shape[0]
                qp.quantizedDimension = 0
            else:
                scale = float(np.abs(w).max())/127.0 or 1.0
                q = np.clip(np.round(w/scale), -127, 127).astype(np.int8)
                qp = s.QuantizationParametersT()
                qp.scale = [scale]; qp.zeroPoint = [0]
            qt.type = s.TensorType.INT8
            qt.quantization = qp
        qb = s.BufferT(); qb.data = q.tobytes()
        model.buffers.append(qb); qt.buffer = len(model.buffers)-1
        sg.tensors.append(qt); q_idx = len(sg.tensors)-1
        out = s.TensorT(); out.shape = list(t.shape); out.type = s.TensorType.FLOAT32
        out.name = (t.name.decode() if isinstance(t.name,bytes) else (t.name or '')) + '_deq'; out.buffer = 0
        sg.tensors.append(out); out_idx = len(sg.tensors)-1
        op = s.OperatorT(); op.opcodeIndex = deq_idx
        op.inputs = [q_idx]; op.outputs = [out_idx]
        new_ops.append(op); replacements[ti] = out_idx
        buf.data = None  # drop original fp32 weights
    for op in sg.operators:
        op.inputs = [replacements.get(i, i) for i in op.inputs]
    sg.operators = new_ops + sg.operators
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), b'TFL3')
    open(dst,'wb').write(builder.Output())
    print(dst, len(builder.Output()), 'quantized tensors', len(replacements))

if __name__ == '__main__':
    quantize(sys.argv[1], sys.argv[2], sys.argv[3])
