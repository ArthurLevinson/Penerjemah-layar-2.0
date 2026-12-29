package id.terjemah.layar

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.LongBuffer
import java.text.Normalizer

class Marian(c: Context, name: String) {
    private val env = OrtEnvironment.getEnvironment()
    private val vocab = HashMap<String, Int>()
    private val words = HashMap<Int, String>()
    private val scores = HashMap<String, Float>()
    private val enc: OrtSession
    private val dec: OrtSession

    init {
        val json = JSONObject(c.assets.open("$name/vocab.json").bufferedReader().readText())
        for (k in json.keys()) { vocab[k] = json.getInt(k); words[json.getInt(k)] = k }
        c.assets.open("$name/pieces.tsv").bufferedReader().forEachLine {
            val t = it.lastIndexOf('\t')
            if (t > 0) scores[it.substring(0, t)] = it.substring(t + 1).toFloat()
        }
        fun load(f: String): OrtSession {
            // Disalin sekali; diganti jika aplikasi diperbarui
            val stamp = c.packageManager.getPackageInfo(c.packageName, 0).lastUpdateTime
            val out = File(c.filesDir, "$name-$stamp-$f")
            if (!out.exists()) {
                val part = File(c.filesDir, out.name + ".part")
                c.assets.open("$name/$f").use { i -> part.outputStream().use { i.copyTo(it) } }
                part.renameTo(out)
            }
            return env.createSession(out.path, OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
        }
        enc = load("encoder_model.onnx")
        dec = load("decoder_model.onnx")
    }

    // Segmentasi SentencePiece (Viterbi)
    private fun tokenize(text: String): LongArray {
        val s = "▁" + Normalizer.normalize(text, Normalizer.Form.NFKC).trim().replace(Regex("\\s+"), "▁")
        val best = FloatArray(s.length + 1) { -1e30f }
        val from = IntArray(s.length + 1)
        best[0] = 0f
        for (i in 1..s.length) for (j in maxOf(0, i - 24) until i) {
            val score = scores[s.substring(j, i)] ?: if (i - j == 1) -100f else continue
            if (best[j] + score > best[i]) { best[i] = best[j] + score; from[i] = j }
        }
        val ids = ArrayList<Long>()
        var i = s.length
        while (i > 0) { ids.add((vocab[s.substring(from[i], i)] ?: vocab["<unk>"]!!).toLong()); i = from[i] }
        ids.reverse()
        ids.add(vocab["</s>"]!!.toLong())
        return ids.toLongArray()
    }

    private fun tensor(a: LongArray) = OnnxTensor.createTensor(env, LongBuffer.wrap(a), longArrayOf(1, a.size.toLong()))

    @Suppress("UNCHECKED_CAST")
    fun translate(text: String): String {
        val ids = tokenize(text)
        val pad = vocab["<pad>"]!!
        val eos = vocab["</s>"]!!
        val out = ArrayList<Long>().apply { add(pad.toLong()) }
        tensor(ids).use { input ->
            tensor(LongArray(ids.size) { 1 }).use { mask ->
                enc.run(mapOf("input_ids" to input, "attention_mask" to mask)).use { e ->
                    val hidden = e[0] as OnnxTensor
                    while (out.size < 64) {
                        val next = tensor(out.toLongArray()).use { d ->
                            dec.run(mapOf("input_ids" to d, "encoder_hidden_states" to hidden,
                                "encoder_attention_mask" to mask)).use { r ->
                                val last = (r[0].value as Array<Array<FloatArray>>)[0].last()
                                var top = eos
                                for (k in last.indices) if (k != pad && last[k] > last[top]) top = k
                                top
                            }
                        }
                        if (next == eos) break
                        out.add(next.toLong())
                        // Hentikan pengulangan tanpa akhir
                        if (out.size > 4 && out.takeLast(4).distinct().size == 1) break
                    }
                }
            }
        }
        return out.drop(1).joinToString("") { words[it.toInt()] ?: "" }.replace("▁", " ").trim()
    }
}
