package com.mrryoutchengdev.khmerasr.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread
import kotlin.math.sqrt

/**
 * Records 16 kHz mono 16-bit PCM WAV files directly for Khmer ASR training and on-device inference.
 */
class WavRecorder(
    private val sampleRate: Int = 16000
) {
    @Volatile
    private var isRecording = false
    private var recordThread: Thread? = null
    private var currentFile: File? = null
    private var totalDataBytes: Long = 0L

    val recording: Boolean
        get() = isRecording

    @SuppressLint("MissingPermission")
    fun start(outputFile: File, onLevel: (Float) -> Unit, onError: (String) -> Unit): Boolean {
        if (isRecording) return false
        outputFile.parentFile?.mkdirs()

        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) {
            onError("មិនអាចកំណត់ buffer សម្រាប់មីក្រូហ្វូនបានទេ")
            return false
        }

        val bufferSize = maxOf(minBuf * 2, sampleRate / 5 * 2)
        val recorder = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC,
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize
            )
        } catch (e: Exception) {
            onError("មិនអាចបើកមីក្រូហ្វូនបានទេ៖ ${e.message}")
            return false
        }

        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            onError("មីក្រូហ្វូនមិនទាន់រួចរាល់ (AudioRecord init failed)")
            return false
        }

        currentFile = outputFile
        totalDataBytes = 0L
        isRecording = true

        recordThread = thread(start = true, name = "khmer-asr-recorder") {
            val raf = try {
                RandomAccessFile(outputFile, "rw").also {
                    it.setLength(0L)
                    writeWavHeader(it, 0L, sampleRate, 1, 16)
                }
            } catch (e: Exception) {
                isRecording = false
                recorder.release()
                onError("មិនអាចបង្កើតឯកសារសំឡេងបានទេ៖ ${e.message}")
                return@thread
            }

            try {
                recorder.startRecording()
                val readBuf = ByteArray(3200) // 100 ms @ 16 kHz int16 mono
                while (isRecording) {
                    val n = recorder.read(readBuf, 0, readBuf.size)
                    if (n > 0) {
                        raf.write(readBuf, 0, n)
                        totalDataBytes += n
                        onLevel(computeRms(readBuf, n))
                    } else if (n < 0) {
                        onError("កំហុសពេលអានសំឡេងពីមីក្រូហ្វូន (code=$n)")
                        break
                    }
                }
            } catch (e: Exception) {
                onError("កំហុសពេលថតសំឡេង៖ ${e.message}")
            } finally {
                try {
                    if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                        recorder.stop()
                    }
                } catch (_: Exception) {
                }
                recorder.release()
                try {
                    writeWavHeader(raf, totalDataBytes, sampleRate, 1, 16)
                } catch (_: Exception) {
                }
                try {
                    raf.close()
                } catch (_: Exception) {
                }
                onLevel(0f)
            }
        }
        return true
    }

    /** Stops recording and returns duration in seconds. */
    fun stop(): Double {
        if (!isRecording) return 0.0
        isRecording = false
        try {
            recordThread?.join(2000)
        } catch (_: InterruptedException) {
        }
        recordThread = null
        val bytesPerSecond = sampleRate * 2.0
        return if (bytesPerSecond > 0) totalDataBytes / bytesPerSecond else 0.0
    }

    private fun computeRms(pcm: ByteArray, length: Int): Float {
        val count = length / 2
        if (count <= 0) return 0f
        var sum = 0.0
        var i = 0
        while (i + 1 < length) {
            val lo = pcm[i].toInt() and 0xFF
            val hi = pcm[i + 1].toInt()
            val sample = ((hi shl 8) or lo).toShort().toFloat() / 32768f
            sum += sample * sample
            i += 2
        }
        val rms = sqrt(sum / count).toFloat()
        return (rms * 4.5f).coerceIn(0f, 1f)
    }

    companion object {
        private fun writeWavHeader(
            raf: RandomAccessFile,
            dataLen: Long,
            sampleRate: Int,
            channels: Int,
            bitsPerSample: Int
        ) {
            val byteRate = sampleRate * channels * bitsPerSample / 8
            val blockAlign = (channels * bitsPerSample / 8).toShort()
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt((36L + dataLen).toInt())
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16)
            header.putShort(1.toShort()) // PCM
            header.putShort(channels.toShort())
            header.putInt(sampleRate)
            header.putInt(byteRate)
            header.putShort(blockAlign)
            header.putShort(bitsPerSample.toShort())
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataLen.toInt())
            raf.seek(0L)
            raf.write(header.array())
        }

        /**
         * Reads a PCM 16-bit WAV file into mono float32 samples at 16 kHz.
         * Supports any sample rate and mono/stereo channels via linear resampling.
         */
        fun readWavToFloat16k(file: File): FloatArray {
            val bytes = file.readBytes()
            require(bytes.size >= 44) { "ឯកសារ WAV តូចពេក ឬមិនត្រឹមត្រូវ" }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

            val riff = String(bytes, 0, 4, Charsets.US_ASCII)
            val wave = String(bytes, 8, 4, Charsets.US_ASCII)
            require(riff == "RIFF" && wave == "WAVE") { "មិនមែនជាឯកសារ WAV ត្រឹមត្រូវទេ" }

            var pos = 12
            var channels = 1
            var srcRate = 16000
            var bitsPerSample = 16
            var audioFormat = 1
            var dataOffset = -1
            var dataSize = 0

            while (pos + 8 <= bytes.size) {
                val id = String(bytes, pos, 4, Charsets.US_ASCII)
                val size = buf.getInt(pos + 4)
                val body = pos + 8
                if (id == "fmt " && body + 16 <= bytes.size) {
                    audioFormat = buf.getShort(body).toInt() and 0xFFFF
                    channels = buf.getShort(body + 2).toInt() and 0xFFFF
                    srcRate = buf.getInt(body + 4)
                    bitsPerSample = buf.getShort(body + 14).toInt() and 0xFFFF
                } else if (id == "data") {
                    dataOffset = body
                    dataSize = minOf(size, bytes.size - body).coerceAtLeast(0)
                    break
                }
                pos = body + size + (size and 1)
            }

            require(dataOffset >= 0 && dataSize > 0) { "រកមិនឃើញទិន្នន័យសំឡេងក្នុង WAV" }
            require(audioFormat == 1 && bitsPerSample == 16) {
                "គាំទ្រតែ PCM 16-bit WAV (ទទួលបាន format=$audioFormat, bits=$bitsPerSample)"
            }
            require(channels >= 1 && srcRate > 0) { "WAV metadata មិនត្រឹមត្រូវ" }

            val frameBytes = channels * 2
            val numFrames = dataSize / frameBytes
            val mono = FloatArray(numFrames)
            for (i in 0 until numFrames) {
                val base = dataOffset + i * frameBytes
                var acc = 0f
                for (c in 0 until channels) {
                    val s = buf.getShort(base + c * 2).toFloat() / 32768f
                    acc += s
                }
                mono[i] = acc / channels
            }
            return if (srcRate == 16000) mono else resampleLinear(mono, srcRate, 16000)
        }

        private fun resampleLinear(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
            if (input.isEmpty() || srcRate == dstRate) return input
            val outLen = ((input.size.toLong() * dstRate) / srcRate).toInt().coerceAtLeast(1)
            val out = FloatArray(outLen)
            val ratio = srcRate.toDouble() / dstRate.toDouble()
            for (i in 0 until outLen) {
                val srcPos = i * ratio
                val idx = srcPos.toInt()
                val frac = (srcPos - idx).toFloat()
                val a = input[idx.coerceIn(0, input.lastIndex)]
                val b = input[(idx + 1).coerceIn(0, input.lastIndex)]
                out[i] = a + (b - a) * frac
            }
            return out
        }
    }
}
