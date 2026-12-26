package com.mrryoutchengdev.khmerasr.model

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

data class ModelFiles(
    val name: String,
    val dir: File,
    val encoder: File,
    val decoder: File,
    val joiner: File,
    val tokens: File
)

data class TranscriptionResult(
    val text: String,
    val durationSec: Double,
    val elapsedSec: Double
) {
    val rtf: Double
        get() = if (durationSec > 0) elapsedSec / durationSec else 0.0
}

/**
 * On-device streaming Zipformer ONNX transducer engine matching `khmer_asr/model/engine.py`.
 */
class ZipformerOnnxEngine(
    val files: ModelFiles,
    numThreads: Int = 2,
    private val blankPenalty: Float = 1.0f
) : Closeable {

    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(numThreads.coerceAtLeast(1))
        setInterOpNumThreads(1)
    }
    private val encoder: OrtSession = env.createSession(files.encoder.absolutePath, opts)
    private val decoder: OrtSession = env.createSession(files.decoder.absolutePath, opts)
    private val joiner: OrtSession = env.createSession(files.joiner.absolutePath, opts)

    private val chunkFrames: Int
    private val chunkShift: Int
    private val contextSize: Int
    private val encInputNames: List<String>
    private val encOutputNames: List<String>
    private val tokens: List<String>

    init {
        val meta = encoder.metadata.customMetadata
        chunkFrames = meta["T"]?.toIntOrNull()
            ?: error("${files.encoder.name} ខ្វះ metadata 'T'")
        chunkShift = meta["decode_chunk_len"]?.toIntOrNull()
            ?: error("${files.encoder.name} ខ្វះ metadata 'decode_chunk_len'")
        encInputNames = encoder.inputNames.toList()
        encOutputNames = encoder.outputNames.toList()

        val decInfo = decoder.inputInfo["y"]?.info as? TensorInfo
            ?: error("${files.decoder.name} ខ្វះ input 'y'")
        contextSize = decInfo.shape[1].toInt()
        tokens = loadTokens(files.tokens)
    }

    fun transcribe(samples16k: FloatArray): TranscriptionResult {
        val t0 = System.nanoTime()
        val durationSec = samples16k.size.toDouble() / FbankExtractor.SAMPLE_RATE

        // Append 0.66 s tail silence so the final encoder chunk flushes cleanly
        val tailPad = (0.66 * FbankExtractor.SAMPLE_RATE).toInt()
        val padded = FloatArray(samples16k.size + tailPad)
        System.arraycopy(samples16k, 0, padded, 0, samples16k.size)

        val feats = FbankExtractor.compute(padded)
        val states = initStates()
        val ctx = LongArray(contextSize) { idx -> if (idx == contextSize - 1) BLANK else -1L }
        val emitted = ArrayList<Int>()
        val decCache = HashMap<List<Long>, FloatArray>()

        try {
            var pos = 0
            while (pos + chunkFrames <= feats.size) {
                val encInput = HashMap<String, OnnxTensor>(states.size + 1)
                val xTensor = createFeatureTensor(feats, pos, chunkFrames)
                encInput["x"] = xTensor
                for ((k, v) in states) encInput[k] = v

                val encOut = encoder.run(encInput, encOutputNames.toSet())
                try {
                    @Suppress("UNCHECKED_CAST")
                    val encFrames = (encOut[0].value as Array<Array<FloatArray>>)[0]

                    // Swap updated cached_* tensors into states
                    val oldStates = ArrayList<OnnxTensor>(states.values)
                    val newStates = HashMap<String, OnnxTensor>(states.size)
                    for (i in 1 until encOutputNames.size) {
                        val outName = encOutputNames[i]
                        val inName = outName.removePrefix("new_")
                        newStates[inName] = cloneTensor(encOut[i] as OnnxTensor)
                    }
                    xTensor.close()
                    for (old in oldStates) old.close()
                    states.clear()
                    states.putAll(newStates)

                    // Greedy transducer decode over encoder frames
                    for (frame in encFrames) {
                        val ctxKey = ctx.toList()
                        val decVec = decCache.getOrPut(ctxKey) { runDecoder(ctx) }
                        val logits = runJoiner(frame, decVec)
                        if (blankPenalty != 0f) logits[0] -= blankPenalty
                        var bestId = 0
                        var bestVal = logits[0]
                        for (v in 1 until logits.size) {
                            if (logits[v] > bestVal) {
                                bestVal = logits[v]
                                bestId = v
                            }
                        }
                        if (bestId != BLANK.toInt()) {
                            emitted.add(bestId)
                            for (k in 0 until contextSize - 1) ctx[k] = ctx[k + 1]
                            ctx[contextSize - 1] = bestId.toLong()
                        }
                    }
                } finally {
                    encOut.close()
                }
                pos += chunkShift
            }
        } finally {
            for (t in states.values) {
                try {
                    t.close()
                } catch (_: Exception) {
                }
            }
        }

        val sb = StringBuilder()
        for (id in emitted) {
            if (id in tokens.indices) sb.append(tokens[id])
        }
        val text = sb.toString().replace('\u2581', ' ').trim()
        val elapsedSec = (System.nanoTime() - t0) / 1e9
        return TranscriptionResult(text = text, durationSec = durationSec, elapsedSec = elapsedSec)
    }

    private fun initStates(): MutableMap<String, OnnxTensor> {
        val map = mutableMapOf<String, OnnxTensor>()
        for (name in encInputNames) {
            if (name == "x") continue
            val info = encoder.inputInfo[name]?.info as? TensorInfo ?: continue
            val shape = LongArray(info.shape.size) { i -> if (info.shape[i] <= 0) 1L else info.shape[i] }
            val count = shape.fold(1L) { acc, d -> acc * d }.toInt()
            val tensor = if (info.type == OnnxJavaType.INT64) {
                OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(count)), shape)
            } else {
                OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(count)), shape)
            }
            map[name] = tensor
        }
        return map
    }

    private fun createFeatureTensor(feats: Array<FloatArray>, start: Int, count: Int): OnnxTensor {
        val flat = FloatArray(count * FbankExtractor.NUM_MEL)
        for (t in 0 until count) {
            System.arraycopy(feats[start + t], 0, flat, t * FbankExtractor.NUM_MEL, FbankExtractor.NUM_MEL)
        }
        return OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(flat),
            longArrayOf(1L, count.toLong(), FbankExtractor.NUM_MEL.toLong())
        )
    }

    private fun cloneTensor(src: OnnxTensor): OnnxTensor {
        val info = src.info
        val shape = info.shape.clone()
        return if (info.type == OnnxJavaType.INT64) {
            val lb = src.longBuffer
            val arr = LongArray(lb.remaining())
            lb.get(arr)
            OnnxTensor.createTensor(env, LongBuffer.wrap(arr), shape)
        } else {
            val fb = src.floatBuffer
            val arr = FloatArray(fb.remaining())
            fb.get(arr)
            OnnxTensor.createTensor(env, FloatBuffer.wrap(arr), shape)
        }
    }

    private fun runDecoder(ctx: LongArray): FloatArray {
        val yTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(ctx.clone()), longArrayOf(1L, contextSize.toLong()))
        try {
            decoder.run(mapOf("y" to yTensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val arr = res[0].value as Array<FloatArray>
                return arr[0].clone()
            }
        } finally {
            yTensor.close()
        }
    }

    private fun runJoiner(encFrame: FloatArray, decVec: FloatArray): FloatArray {
        val eTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(encFrame), longArrayOf(1L, encFrame.size.toLong()))
        val dTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(decVec), longArrayOf(1L, decVec.size.toLong()))
        try {
            joiner.run(mapOf("encoder_out" to eTensor, "decoder_out" to dTensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val arr = res[0].value as Array<FloatArray>
                return arr[0].clone()
            }
        } finally {
            eTensor.close()
            dTensor.close()
        }
    }

    override fun close() {
        try { encoder.close() } catch (_: Exception) {}
        try { decoder.close() } catch (_: Exception) {}
        try { joiner.close() } catch (_: Exception) {}
        try { opts.close() } catch (_: Exception) {}
    }

    companion object {
        private const val BLANK = 0L

        private fun loadTokens(file: File): List<String> {
            val table = HashMap<Int, String>()
            var maxId = 0
            file.forEachLine(Charsets.UTF_8) { raw ->
                val line = raw.trimEnd('\r', '\n')
                if (line.isNotEmpty()) {
                    val split = line.lastIndexOf(' ')
                    if (split > 0) {
                        val piece = line.substring(0, split)
                        val id = line.substring(split + 1).toIntOrNull()
                        if (id != null) {
                            table[id] = piece
                            if (id > maxId) maxId = id
                        }
                    }
                }
            }
            return List(maxId + 1) { i -> table[i] ?: "" }
        }
    }
}
