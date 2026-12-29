# Dijalankan di GitHub Actions: unduh, ubah ke ONNX 8-bit, tanam ke assets
import os, shutil, json, sentencepiece as spm
from huggingface_hub import hf_hub_download
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from onnxruntime.quantization import quantize_dynamic, QuantType

for name in ["zh-en", "en-id"]:
    repo = "Helsinki-NLP/opus-mt-" + name
    tmp, out = "tmp/" + name, "app/src/main/assets/" + name
    os.makedirs(out, exist_ok=True)
    ORTModelForSeq2SeqLM.from_pretrained(repo, export=True, use_cache=False, use_io_binding=False).save_pretrained(tmp)
    for f in ["encoder_model", "decoder_model"]:
        quantize_dynamic(f"{tmp}/{f}.onnx", f"{out}/{f}.onnx", weight_type=QuantType.QUInt8)
    sp = spm.SentencePieceProcessor(model_file=hf_hub_download(repo, "source.spm"))
    with open(out + "/pieces.tsv", "w", encoding="utf-8") as w:
        for i in range(sp.get_piece_size()):
            w.write(f"{sp.id_to_piece(i)}\t{sp.get_score(i)}\n")
    shutil.copy(hf_hub_download(repo, "vocab.json"), out + "/vocab.json")
