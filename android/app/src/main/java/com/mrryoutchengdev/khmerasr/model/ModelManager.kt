package com.mrryoutchengdev.khmerasr.model

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Finds local Khmer ASR ONNX models and downloads `int8` models directly from Hugging Face Hub.
 */
class ModelManager(private val context: Context) {
    private val modelsRoot = File(context.filesDir, "models").also { it.mkdirs() }

    /**
     * Copies the ONNX model bundled inside `assets/model/` to internal storage once so the app
     * works 100% offline immediately after installation (no download required).
     */
    fun ensureBundledModel(): ModelFiles? {
        val assetFiles = try {
            context.assets.list("model")?.toList().orEmpty()
        } catch (_: Exception) {
            return null
        }
        if ("tokens.txt" !in assetFiles || assetFiles.none { it.endsWith(".onnx") }) {
            return null
        }
        val dstDir = File(modelsRoot, "bundled").also { it.mkdirs() }
        for (name in assetFiles) {
            if (!name.endsWith(".onnx") && name != "tokens.txt") continue
            val dst = File(dstDir, name)
            if (dst.isFile && dst.length() > 0L) continue
            val part = File(dstDir, "$name.part")
            context.assets.open("model/$name").use { inp ->
                FileOutputStream(part).use { out -> inp.copyTo(out) }
            }
            if (dst.exists()) dst.delete()
            part.renameTo(dst)
        }
        return resolveModelFiles("ភ្ជាប់មកជាមួយ (int8 Offline)", dstDir)
    }

    fun findModel(repoOrName: String): ModelFiles? {
        val dir = modelDir(repoOrName)
        if (!dir.isDirectory) return null
        return resolveModelFiles(repoOrName, dir)
    }

    fun listInstalled(): List<ModelFiles> {
        return modelsRoot.listFiles()
            ?.filter { it.isDirectory }
            ?.mapNotNull { resolveModelFiles(it.name.replace("__", "/"), it) }
            ?: emptyList()
    }

    private fun modelDir(repoOrName: String): File {
        val safe = repoOrName.trim().replace('/', '_').replace("..", "_")
        return File(modelsRoot, safe)
    }

    private fun resolveModelFiles(name: String, dir: File): ModelFiles? {
        val files = dir.listFiles()?.filter { it.isFile } ?: return null
        fun pick(prefix: String): File? {
            val matches = files.filter { it.name.startsWith(prefix) && it.name.endsWith(".onnx") }
            return matches.firstOrNull { it.name.endsWith(".int8.onnx") } ?: matches.firstOrNull()
        }
        val enc = pick("encoder") ?: return null
        val dec = pick("decoder") ?: return null
        val join = pick("joiner") ?: return null
        val tok = files.firstOrNull { it.name == "tokens.txt" } ?: return null
        return ModelFiles(name, dir, enc, dec, join, tok)
    }

    /**
     * Downloads encoder/decoder/joiner (prefers int8 for smaller size & faster mobile CPU) + tokens.txt
     * from a Hugging Face model repository (e.g. `mrryoutchengdev/khmer-asr-small` or `mrrtmob/kiri-asr-small`).
     */
    fun downloadFromHuggingFace(
        repoId: String,
        onProgress: (String) -> Unit
    ): ModelFiles {
        val cleanRepo = repoId.trim().removePrefix("https://huggingface.co/").trim('/')
        require(cleanRepo.count { it == '/' } == 1) {
            "Repo ID មិនត្រឹមត្រូវ (ឧ. mrryoutchengdev/khmer-asr-small)"
        }

        onProgress("កំពុងពិនិត្យឯកសារក្នុង $cleanRepo ...")
        val apiUrl = "https://huggingface.co/api/models/$cleanRepo"
        val jsonText = httpGetText(apiUrl)
        val siblings = JSONObject(jsonText).optJSONArray("siblings")
            ?: error("រកមិនឃើញបញ្ជីឯកសារក្នុង $cleanRepo")

        val remoteNames = (0 until siblings.length()).map { i ->
            siblings.getJSONObject(i).getString("rfilename")
        }

        fun pickRemote(prefix: String): String {
            val candidates = remoteNames.filter {
                !it.contains('/') && it.startsWith(prefix) && it.endsWith(".onnx")
            }
            return candidates.firstOrNull { it.endsWith(".int8.onnx") }
                ?: candidates.firstOrNull { !it.endsWith(".fp16.onnx") }
                ?: error("រកមិនឃើញ $prefix*.onnx ក្នុង $cleanRepo")
        }

        val wanted = listOf(
            pickRemote("encoder"),
            pickRemote("decoder"),
            pickRemote("joiner"),
            if ("tokens.txt" in remoteNames) "tokens.txt" else error("រកមិនឃើញ tokens.txt ក្នុង $cleanRepo")
        )

        val dstDir = modelDir(cleanRepo).also { it.mkdirs() }
        for ((idx, fileName) in wanted.withIndex()) {
            val dst = File(dstDir, fileName)
            val part = File(dstDir, "$fileName.part")
            val url = "https://huggingface.co/$cleanRepo/resolve/main/$fileName"
            onProgress("(${idx + 1}/${wanted.size}) កំពុងទាញយក $fileName ...")
            downloadFile(url, part) { pct, doneMb, totalMb ->
                if (totalMb != "0.0") {
                    onProgress("(${idx + 1}/${wanted.size}) $fileName · $pct% ($doneMb/$totalMb MB)")
                }
            }
            if (dst.exists()) dst.delete()
            part.renameTo(dst)
        }

        return resolveModelFiles(cleanRepo, dstDir)
            ?: error("ទាញយករួចរាល់ ប៉ុន្តែរកមិនឃើញឯកសារម៉ូដែលគ្រប់គ្រាន់")
    }

    private fun openWithRedirects(initialUrl: String, connectTimeoutMs: Int, readTimeoutMs: Int): HttpURLConnection {
        var currentUrl = initialUrl
        repeat(6) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                setRequestProperty("User-Agent", "khmer-asr-android/0.1")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) error("HTTP $code ដោយគ្មាន Location header សម្រាប់ $currentUrl")
                currentUrl = URL(URL(currentUrl), loc).toString()
            } else {
                return conn
            }
        }
        error("មាន redirect ច្រើនពេកសម្រាប់ $initialUrl")
    }

    private fun httpGetText(url: String): String {
        val conn = openWithRedirects(url, 20000, 20000)
        try {
            val code = conn.responseCode
            if (code == 401 || code == 404) {
                error("រកមិនឃើញម៉ូដែលនៅលើ Hugging Face (HTTP $code) — បើមិនទាន់ train/upload ទេ សូមប្រើម៉ូដែលភ្ជាប់មកជាមួយ ឬចុច «សាកល្បង kiri-asr»!")
            }
            if (code !in 200..299) {
                error("Hugging Face HTTP $code សម្រាប់ $url")
            }
            return conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadFile(url: String, dst: File, onPct: (Int, String, String) -> Unit) {
        val conn = openWithRedirects(url, 30000, 60000)
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                error("ទាញយកបរាជ័យ (HTTP $code)៖ $url")
            }
            val total = conn.contentLengthLong
            var done = 0L
            var lastPct = -10
            conn.inputStream.use { inp ->
                FileOutputStream(dst).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (total > 0) {
                            val pct = ((done * 100L) / total).toInt()
                            if (pct >= lastPct + 5 || pct == 100) {
                                lastPct = pct
                                onPct(
                                    pct,
                                    "%.1f".format(done / (1024.0 * 1024.0)),
                                    "%.1f".format(total / (1024.0 * 1024.0))
                                )
                            }
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        const val CUSTOM_DEFAULT_REPO = "mrryoutchengdev/khmer-asr-small"
        const val FALLBACK_TEST_REPO = "kiritts/kiri-asr-small"
    }
}
