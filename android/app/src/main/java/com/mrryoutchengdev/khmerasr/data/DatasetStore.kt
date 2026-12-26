package com.mrryoutchengdev.khmerasr.data

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class RecordedClip(
    val id: String,
    val fileName: String,
    val text: String,
    val durationSec: Double,
    val lang: String,
    val createdAt: Long
)

/**
 * Manages recorded Khmer/English training clips and exports them as a ZIP archive
 * compatible with `training/prepare_data.py --custom dataset.csv --audio-root .`.
 */
class DatasetStore(private val context: Context) {

    private val rootDir = File(context.filesDir, "dataset").also { it.mkdirs() }
    val wavsDir = File(rootDir, "wavs").also { it.mkdirs() }
    private val indexFile = File(rootDir, "clips.json")

    private val clips = mutableListOf<RecordedClip>()

    init {
        load()
    }

    fun allClips(): List<RecordedClip> = clips.sortedByDescending { it.createdAt }

    fun clipFile(clip: RecordedClip): File = File(wavsDir, clip.fileName)

    fun newClipFile(): Pair<String, File> {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        val id = "km_$stamp"
        val file = File(wavsDir, "$id.wav")
        return id to file
    }

    fun addClip(id: String, file: File, text: String, durationSec: Double): RecordedClip {
        val cleanText = text.trim()
        val clip = RecordedClip(
            id = id,
            fileName = file.name,
            text = cleanText,
            durationSec = durationSec,
            lang = detectLang(cleanText),
            createdAt = System.currentTimeMillis()
        )
        clips.add(clip)
        save()
        return clip
    }

    fun deleteClip(clip: RecordedClip) {
        clips.removeAll { it.id == clip.id }
        clipFile(clip).delete()
        save()
    }

    fun totalDurationSec(): Double = clips.sumOf { it.durationSec }

    fun countByLang(lang: String): Int = clips.count { it.lang == lang }

    /**
     * Exports `dataset.csv` (`audio_path,text`) + recorded WAV files into a shareable ZIP file.
     */
    fun exportZip(): File {
        require(clips.isNotEmpty()) { "មិនទាន់មានសំឡេងថតទុកសម្រាប់ Export ទេ" }
        val exportDir = File(context.cacheDir, "exports").also { it.mkdirs() }
        val zipFile = File(exportDir, "khmer_asr_dataset.zip")
        if (zipFile.exists()) zipFile.delete()

        val csvBuilder = StringBuilder("audio_path,text\n")
        ZipOutputStream(BufferedOutputStream(FileOutputStream(zipFile))).use { zos ->
            for (clip in clips) {
                val wav = clipFile(clip)
                if (!wav.isFile) continue
                val relPath = "wavs/${clip.fileName}"
                csvBuilder.append(csvEscape(relPath)).append(',').append(csvEscape(clip.text)).append('\n')
                zos.putNextEntry(ZipEntry(relPath))
                wav.inputStream().use { it.copyTo(zos) }
                zos.closeEntry()
            }
            val csvBytes = csvBuilder.toString().toByteArray(Charsets.UTF_8)
            zos.putNextEntry(ZipEntry("dataset.csv"))
            zos.write(csvBytes)
            zos.closeEntry()

            val readme = """
                Khmer ASR Dataset Export
                ========================
                ប្រើប្រាស់ជាមួយ Google Colab / training/prepare_data.py៖

                    unzip khmer_asr_dataset.zip -d data/mobile_dataset
                    python training/prepare_data.py \
                      --out-dir data/manifests \
                      --openslr42 --fleurs --fleurs-en --en-ratio 0.25 \
                      --custom data/mobile_dataset/dataset.csv \
                      --audio-root data/mobile_dataset
            """.trimIndent().toByteArray(Charsets.UTF_8)
            zos.putNextEntry(ZipEntry("README.txt"))
            zos.write(readme)
            zos.closeEntry()
        }
        return zipFile
    }

    private fun csvEscape(value: String): String {
        val escaped = value.replace("\"", "\"\"")
        return if (escaped.contains(',') || escaped.contains('"') || escaped.contains('\n')) {
            "\"$escaped\""
        } else {
            escaped
        }
    }

    private fun load() {
        clips.clear()
        if (!indexFile.isFile) return
        try {
            val arr = JSONArray(indexFile.readText(Charsets.UTF_8))
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val fileName = o.getString("fileName")
                if (!File(wavsDir, fileName).isFile) continue
                clips.add(
                    RecordedClip(
                        id = o.getString("id"),
                        fileName = fileName,
                        text = o.getString("text"),
                        durationSec = o.optDouble("durationSec", 0.0),
                        lang = o.optString("lang", detectLang(o.getString("text"))),
                        createdAt = o.optLong("createdAt", System.currentTimeMillis())
                    )
                )
            }
        } catch (_: Exception) {
        }
    }

    private fun save() {
        val arr = JSONArray()
        for (c in clips) {
            arr.put(
                JSONObject()
                    .put("id", c.id)
                    .put("fileName", c.fileName)
                    .put("text", c.text)
                    .put("durationSec", c.durationSec)
                    .put("lang", c.lang)
                    .put("createdAt", c.createdAt)
            )
        }
        indexFile.writeText(arr.toString(2), Charsets.UTF_8)
    }

    companion object {
        fun detectLang(text: String): String {
            var hasKm = false
            var hasLatin = false
            for (ch in text) {
                if (ch in '\u1780'..'\u17FF' || ch in '\u19E0'..'\u19FF') hasKm = true
                if (ch in 'a'..'z' || ch in 'A'..'Z') hasLatin = true
            }
            return when {
                hasKm && hasLatin -> "mixed"
                hasKm -> "km"
                hasLatin -> "en"
                else -> "km"
            }
        }

        /**
         * Built-in Khmer-primary (~80%) + English/mixed (~20%) reading prompts
         * to build balanced speech data quickly on Android.
         */
        val DEFAULT_PROMPTS: List<String> = listOf(
            "សួស្តី តើអ្នកសុខសប្បាយជាទេថ្ងៃនេះ?",
            "ខ្ញុំចង់រៀនបង្កើតកម្មវិធីបំប្លែងសំឡេងភាសាខ្មែរទៅជាអត្ថបទ។",
            "រាជធានីភ្នំពេញគឺជាបេះដូងនៃប្រទេសកម្ពុជា។",
            "ប្រាសាទអង្គរវត្តនៅខេត្តសៀមរាបមានភាពស្រស់ស្អាតណាស់។",
            "ថ្ងៃនេះអាកាសធាតុល្អណាស់ ខ្ញុំចង់ដើរលេងជាមួយគ្រួសារ។",
            "សូមជួយបើកភ្លើងនៅក្នុងបន្ទប់ទទួលភ្ញៀវផង។",
            "តើផ្សារធំថ្មីនៅកន្លែងណា? ខ្ញុំចង់ទៅទិញផ្លែឈើ។",
            "ខ្ញុំកំពុងស្តាប់ព័ត៌មានពេលព្រឹកតាមទូរសព្ទដៃ។",
            "សូមផ្ញើសារទៅមិត្តភក្តិខ្ញុំថា ខ្ញុំនឹងទៅដល់ម៉ោងប្រាំបី។",
            "តើថ្លៃប៉ុន្មានដែរសម្រាប់បាយឆា និងកាហ្វេទឹកកកមួយកែវ?",
            "ការសិក្សាភាសាខ្មែរ និងបច្ចេកវិទ្យាមានសារៈសំខាន់ខ្លាំងណាស់។",
            "សូមនិយាយយឺតៗ និងច្បាស់ៗដើម្បីឱ្យម៉ាស៊ីនស្គាល់សំឡេងបានល្អ។",
            "លេខទូរសព្ទរបស់ខ្ញុំមាន សូន្យ មួយ ពីរ បី បួន ប្រាំ ប្រាំមួយ ប្រាំពីរ ប្រាំបី ប្រាំបួន។",
            "នៅខេត្តបាត់ដំបងមានវាលស្រែធំទូលាយ និងទេសភាពស្អាត។",
            "ពេលភ្លៀងធ្លាក់ខ្លាំង សូមបើកបរដោយប្រុងប្រយ័ត្នខ្ពស់។",
            "អរគុណច្រើនសម្រាប់ការជួយគាំទ្រ និងការចែករំលែករបស់អ្នក។",
            "ខ្ញុំចូលចិត្តញ៉ាំគុយទាវភ្នំពេញនៅពេលព្រឹក។",
            "សូមពិនិត្យកាលវិភាគប្រជុំសម្រាប់ថ្ងៃច័ន្ទសប្តាហ៍ក្រោយ។",
            "ខេត្តកំពត និងខេត្តកែបជាតំបន់ទេសចរណ៍មាត់សមុទ្រដ៏ពេញនិយម។",
            "តើយើងអាចជួបគ្នានៅមុខសាកលវិទ្យាល័យនៅម៉ោងដប់បានទេ?",
            "សូមទាញយកឯកសារសំឡេង និងរក្សាទុកក្នុងទូរសព្ទ។",
            "ខ្ញុំត្រូវការទឹកផឹកមួយដប និងនំប៉័ងពីរដុំ។",
            "បច្ចេកវិទ្យា AI ជួយឱ្យការងារប្រចាំថ្ងៃកាន់តែលឿន និងងាយស្រួល។",
            "សូមបើកកម្មវិធី Khmer ASR ហើយចាប់ផ្តើមថតសំឡេង។",
            "Hello, welcome to Khmer ASR speech recognition.",
            "Today I am recording audio to train a custom Khmer model.",
            "Please export the dataset zip file and upload it to Google Colab.",
            "Machine learning works better with clean and clear voice recordings."
        )
    }
}
