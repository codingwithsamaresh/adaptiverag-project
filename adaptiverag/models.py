"""MiniLM bi-encoder (int8) and MS MARCO MiniLM cross-encoder on ONNX Runtime."""
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from .data import ROOT

class _Onnx:
    def __init__(self, name, file, max_len):
        d = ROOT / "models" / name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / "onnx" / file), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.no_padding()

    def _batches(self, items, size=8):
        """Length-sorted batches, so little time is spent on padding."""
        enc = self.tok.encode_batch(items)
        order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
        names = {i.name for i in self.sess.get_inputs()}
        for s in range(0, len(order), size):
            idx = order[s:s + size]
            width = max(len(enc[i].ids) for i in idx)
            arr = {k: np.zeros((len(idx), width), np.int64) for k in ("input_ids", "attention_mask", "token_type_ids")}
            for row, i in enumerate(idx):
                e = enc[i]
                arr["input_ids"][row, :len(e.ids)] = e.ids
                arr["attention_mask"][row, :len(e.ids)] = 1
                arr["token_type_ids"][row, :len(e.ids)] = e.type_ids
            out = self.sess.run(None, {k: v for k, v in arr.items() if k in names})[0]
            yield idx, out, arr["attention_mask"]

class Encoder(_Onnx):
    def __init__(self):
        super().__init__("all-MiniLM-L6-v2", "model_quantized.onnx", 256)

    def __call__(self, texts):
        out = np.zeros((len(texts), 384), np.float32)
        for idx, h, mask in self._batches(texts):
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out

class CrossEncoder(_Onnx):
    def __init__(self):
        super().__init__("ms-marco-MiniLM-L-6-v2", "model.onnx", 192)

    def __call__(self, query, texts):
        out = np.zeros(len(texts))
        for idx, logits, _ in self._batches([(query, t) for t in texts]):
            out[idx] = logits[:, 0]
        return out
