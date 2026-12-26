package com.mrryoutchengdev.khmerasr.model

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin

/**
 * Pure-Kotlin 80-dim Kaldi log-mel filterbank extractor matching `khmer_asr/model/features.py`:
 * 16 kHz, 25 ms Povey window every 10 ms, DC removal, pre-emphasis 0.97, 512-pt FFT,
 * power spectrum, 80 triangular mel filters (20..7600 Hz), natural log, reflect padding.
 */
object FbankExtractor {
    const val SAMPLE_RATE = 16000
    const val WIN = 400
    const val SHIFT = 160
    const val NFFT = 512
    const val NUM_MEL = 80
    private const val EPS = 1.1920929e-7f // float32 machine epsilon

    private val window = FloatArray(WIN) { n ->
        (0.5 - 0.5 * cos(2.0 * PI * n / (WIN - 1))).pow(0.85).toFloat()
    }

    private val melBanks: Array<FloatArray> = buildMelBanks()

    private fun mel(f: Double): Double = 1127.0 * ln(1.0 + f / 700.0)

    private fun buildMelBanks(): Array<FloatArray> {
        val low = mel(20.0)
        val high = mel(SAMPLE_RATE / 2.0 - 400.0)
        val delta = (high - low) / (NUM_MEL + 1)
        val bins = NFFT / 2
        val melFreqs = DoubleArray(bins) { k -> mel(k * (SAMPLE_RATE.toDouble() / NFFT)) }
        return Array(NUM_MEL) { m ->
            val left = low + m * delta
            val center = left + delta
            val right = left + 2.0 * delta
            FloatArray(bins) { k ->
                val mf = melFreqs[k]
                when {
                    mf <= left || mf >= right -> 0f
                    mf <= center -> ((mf - left) / (center - left)).toFloat()
                    else -> ((right - mf) / (right - center)).toFloat()
                }
            }
        }
    }

    private fun reflectIndex(idx: Int, n: Int): Int {
        var x = idx
        if (x < 0) x = -x - 1
        if (x >= n) x = 2 * n - 1 - x
        return x.coerceIn(0, n - 1)
    }

    /**
     * Computes `[numFrames][80]` log-mel features for a full 16 kHz mono float32 waveform.
     */
    fun compute(samples: FloatArray): Array<FloatArray> {
        if (samples.isEmpty()) return emptyArray()
        val numFrames = (samples.size + SHIFT / 2) / SHIFT
        if (numFrames <= 0) return emptyArray()

        val real = DoubleArray(NFFT)
        val imag = DoubleArray(NFFT)
        val frame = FloatArray(WIN)
        val power = FloatArray(NFFT / 2)

        return Array(numFrames) { f ->
            val start = f * SHIFT + SHIFT / 2 - WIN / 2
            var sum = 0.0
            for (i in 0 until WIN) {
                val s = samples[reflectIndex(start + i, samples.size)]
                frame[i] = s
                sum += s
            }
            val mean = (sum / WIN).toFloat()
            for (i in 0 until WIN) frame[i] -= mean

            // Pre-emphasis 0.97 + Povey window
            for (i in 0 until NFFT) {
                real[i] = 0.0
                imag[i] = 0.0
            }
            real[0] = (frame[0] * (1f - 0.97f) * window[0]).toDouble()
            for (i in 1 until WIN) {
                real[i] = ((frame[i] - 0.97f * frame[i - 1]) * window[i]).toDouble()
            }

            fftRadix2(real, imag)

            val bins = NFFT / 2
            for (k in 0 until bins) {
                val re = real[k]
                val im = imag[k]
                power[k] = (re * re + im * im).toFloat()
            }

            FloatArray(NUM_MEL) { m ->
                val w = melBanks[m]
                var acc = 0f
                for (k in 0 until bins) acc += power[k] * w[k]
                ln(max(acc, EPS))
            }
        }
    }

    /** In-place iterative Cooley-Tukey radix-2 FFT (N must be a power of 2). */
    private fun fftRadix2(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wlenRe = cos(ang)
            val wlenIm = sin(ang)
            val half = len shr 1
            var i = 0
            while (i < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nextRe = wRe * wlenRe - wIm * wlenIm
                    wIm = wRe * wlenIm + wIm * wlenRe
                    wRe = nextRe
                }
                i += len
            }
            len = len shl 1
        }
    }
}
