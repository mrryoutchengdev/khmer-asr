package com.mrryoutchengdev.khmerasr

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.mrryoutchengdev.khmerasr.audio.WavRecorder
import com.mrryoutchengdev.khmerasr.data.DatasetStore
import com.mrryoutchengdev.khmerasr.data.RecordedClip
import com.mrryoutchengdev.khmerasr.databinding.ActivityMainBinding
import com.mrryoutchengdev.khmerasr.model.ModelManager
import com.mrryoutchengdev.khmerasr.model.ZipformerOnnxEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var store: DatasetStore
    private lateinit var modelManager: ModelManager

    private val trainRecorder = WavRecorder(16000)
    private val asrRecorder = WavRecorder(16000)

    private var promptIndex = 0
    private var pendingTrainClip: Pair<String, File>? = null
    private var pendingAsrFile: File? = null
    private var pendingPermissionAction: (() -> Unit)? = null
    private var mediaPlayer: MediaPlayer? = null
    private var engine: ZipformerOnnxEngine? = null

    private val micPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                pendingPermissionAction?.invoke()
            } else {
                toast("ត្រូវការសិទ្ធិមីក្រូហ្វូនដើម្បីថតសំឡេង")
            }
            pendingPermissionAction = null
        }

    private val pickWavLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) transcribeFromUri(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        store = DatasetStore(this)
        modelManager = ModelManager(this)

        setupNavigation()
        setupRecordTab()
        setupAsrTab()
        setupColabTab()

        showPrompt(0)
        refreshClipsUi()
        binding.bottomNav.selectedItemId = R.id.nav_asr
        autoLoadInitialModel()
    }

    private fun setupNavigation() {
        binding.bottomNav.setOnItemSelectedListener { item ->
            binding.panelRecord.visibility = if (item.itemId == R.id.nav_record) View.VISIBLE else View.GONE
            binding.panelAsr.visibility = if (item.itemId == R.id.nav_asr) View.VISIBLE else View.GONE
            binding.panelColab.visibility = if (item.itemId == R.id.nav_colab) View.VISIBLE else View.GONE
            true
        }
    }

    private fun setupRecordTab() {
        binding.btnPrevPrompt.setOnClickListener {
            val total = DatasetStore.DEFAULT_PROMPTS.size
            showPrompt((promptIndex - 1 + total) % total)
        }
        binding.btnNextPrompt.setOnClickListener {
            val total = DatasetStore.DEFAULT_PROMPTS.size
            showPrompt((promptIndex + 1) % total)
        }
        binding.btnRecordTrain.setOnClickListener {
            if (trainRecorder.recording) {
                stopTrainRecording()
            } else {
                if (asrRecorder.recording) stopAsrRecordingAndTranscribe()
                withMicPermission { startTrainRecording() }
            }
        }
        binding.btnExportZip.setOnClickListener { exportDataset() }
    }

    private fun setupAsrTab() {
        binding.btnPresetCustom.setOnClickListener {
            binding.etRepoId.setText(ModelManager.CUSTOM_DEFAULT_REPO)
        }
        binding.btnPresetKiri.setOnClickListener {
            binding.etRepoId.setText(ModelManager.FALLBACK_TEST_REPO)
        }
        binding.btnDownloadLoad.setOnClickListener {
            val repo = binding.etRepoId.text.toString().trim()
            if (repo.isEmpty()) {
                toast("សូមបញ្ចូល Hugging Face repo id")
                return@setOnClickListener
            }
            downloadAndLoadModel(repo)
        }
        binding.btnAsrMic.setOnClickListener {
            if (asrRecorder.recording) {
                stopAsrRecordingAndTranscribe()
            } else {
                if (trainRecorder.recording) stopTrainRecording()
                if (engine == null) {
                    toast("សូមទាញយក និងផ្ទុកម៉ូដែល ONNX ជាមុនសិន")
                    return@setOnClickListener
                }
                withMicPermission { startAsrRecording() }
            }
        }
        binding.btnPickWav.setOnClickListener {
            if (engine == null) {
                toast("សូមទាញយក និងផ្ទុកម៉ូដែល ONNX ជាមុនសិន")
                return@setOnClickListener
            }
            pickWavLauncher.launch(arrayOf("audio/wav", "audio/x-wav", "audio/*"))
        }
        binding.btnCopy.setOnClickListener {
            val txt = binding.tvAsrOutput.text.toString()
            if (txt.isBlank()) return@setOnClickListener
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("Khmer ASR", txt))
            toast("បានចម្លងអត្ថបទ")
        }
    }

    private fun setupColabTab() {
        binding.btnOpenColab.setOnClickListener {
            openUrl("https://colab.research.google.com/github/mrryoutchengdev/khmer-asr/blob/main/training/KhmerASR_Train_Colab.ipynb")
        }
        binding.btnOpenGithub.setOnClickListener {
            openUrl("https://github.com/mrryoutchengdev/khmer-asr")
        }
    }

    private fun showPrompt(index: Int) {
        promptIndex = index
        binding.etPrompt.setText(DatasetStore.DEFAULT_PROMPTS[index])
        binding.tvPromptIndex.text = "${index + 1} / ${DatasetStore.DEFAULT_PROMPTS.size}"
    }

    private fun withMicPermission(action: () -> Unit) {
        val ok = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (ok) {
            action()
        } else {
            pendingPermissionAction = action
            micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun startTrainRecording() {
        val text = binding.etPrompt.text.toString().trim()
        if (text.isEmpty()) {
            toast("សូមវាយ ឬជ្រើសប្រយោគជាមុនសិន")
            return
        }
        val (id, file) = store.newClipFile()
        pendingTrainClip = id to file
        val started = trainRecorder.start(
            outputFile = file,
            onLevel = { lvl -> runOnUiThread { binding.pbRecordLevel.progress = (lvl * 100).toInt() } },
            onError = { msg -> runOnUiThread {
                binding.tvRecordStatus.text = msg
                binding.btnRecordTrain.text = "ចាប់ផ្តើមថត (16 kHz WAV)"
            } }
        )
        if (started) {
            binding.btnRecordTrain.text = "ឈប់ & រក្សាទុក"
            binding.tvRecordStatus.text = "កំពុងថតសំឡេង..."
        }
    }

    private fun stopTrainRecording() {
        val dur = trainRecorder.stop()
        binding.btnRecordTrain.text = "ចាប់ផ្តើមថត (16 kHz WAV)"
        val pending = pendingTrainClip ?: return
        pendingTrainClip = null
        val text = binding.etPrompt.text.toString().trim()
        if (dur < 0.35 || text.isEmpty()) {
            pending.second.delete()
            binding.tvRecordStatus.text = "សំឡេងខ្លីពេក — មិនបានរក្សាទុកទេ"
            return
        }
        store.addClip(pending.first, pending.second, text, dur)
        binding.tvRecordStatus.text = "បានរក្សាទុក! (${"%.1f".format(dur)} វិនាទី)"
        refreshClipsUi()
        // Auto-advance to the next prompt for quick recording sessions
        val total = DatasetStore.DEFAULT_PROMPTS.size
        showPrompt((promptIndex + 1) % total)
    }

    private fun refreshClipsUi() {
        val all = store.allClips()
        val totalSec = store.totalDurationSec()
        val km = store.countByLang("km")
        val en = store.countByLang("en")
        val mixed = store.countByLang("mixed")

        val statsText = "សរុប៖ ${all.size} សំឡេង · ${"%.1f".format(totalSec / 60.0)} នាទី (${"%.1f".format(totalSec)}s)"
        val detailText = "ខ្មែរ: $km · អង់គ្លេស: $en · លាយ: $mixed"
        binding.tvStats.text = statsText
        binding.tvStatsDetail.text = detailText
        binding.tvColabSummary.text = "$statsText\n$detailText"

        binding.clipsContainer.removeAllViews()
        val inflater = LayoutInflater.from(this)
        if (all.isEmpty()) {
            val empty = TextView(this).apply {
                text = "មិនទាន់មានសំឡេងថតទុកនៅឡើយទេ។"
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.muted))
                textSize = 14f
            }
            binding.clipsContainer.addView(empty)
            return
        }
        for (clip in all.take(50)) {
            val v = inflater.inflate(R.layout.item_clip, binding.clipsContainer, false)
            v.findViewById<TextView>(R.id.tvClipText).text = clip.text
            v.findViewById<TextView>(R.id.tvClipMeta).text =
                "${clip.lang.uppercase()} · ${"%.1f".format(clip.durationSec)}s · ${clip.fileName}"
            v.findViewById<MaterialButton>(R.id.btnPlayClip).setOnClickListener { playClip(clip) }
            v.findViewById<MaterialButton>(R.id.btnDeleteClip).setOnClickListener {
                store.deleteClip(clip)
                refreshClipsUi()
            }
            binding.clipsContainer.addView(v)
        }
    }

    private fun playClip(clip: RecordedClip) {
        val file = store.clipFile(clip)
        if (!file.isFile) return
        try {
            mediaPlayer?.release()
            mediaPlayer = MediaPlayer().apply {
                setDataSource(file.absolutePath)
                prepare()
                start()
            }
        } catch (e: Exception) {
            toast("មិនអាចចាក់សំឡេងបានទេ៖ ${e.message}")
        }
    }

    private fun exportDataset() {
        lifecycleScope.launch {
            try {
                val zip = withContext(Dispatchers.IO) { store.exportZip() }
                val uri = FileProvider.getUriForFile(
                    this@MainActivity,
                    "${packageName}.fileprovider",
                    zip
                )
                val share = Intent(Intent.ACTION_SEND).apply {
                    type = "application/zip"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    putExtra(Intent.EXTRA_SUBJECT, "khmer_asr_dataset.zip")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(share, "ចែករំលែក / រក្សាទុក Dataset ZIP"))
            } catch (e: Exception) {
                toast(e.message ?: "Export បរាជ័យ")
            }
        }
    }

    private fun autoLoadInitialModel() {
        binding.tvModelStatus.text = "កំពុងរៀបចំម៉ូដែល Offline ដែលភ្ជាប់មកជាមួយ ..."
        lifecycleScope.launch {
            try {
                val files = withContext(Dispatchers.IO) {
                    modelManager.ensureBundledModel() ?: modelManager.listInstalled().firstOrNull()
                }
                if (files == null) {
                    binding.tvModelStatus.text = "មិនទាន់ផ្ទុកម៉ូដែលទេ — សូមចុច «សាកល្បង kiri-asr»"
                    return@launch
                }
                binding.tvModelStatus.text = "កំពុងផ្ទុកម៉ូដែល ${files.name} ..."
                val loaded = withContext(Dispatchers.IO) { ZipformerOnnxEngine(files) }
                engine?.close()
                engine = loaded
                binding.tvModelStatus.text = "រួចរាល់ (Offline)៖ ${files.name}"
            } catch (e: Exception) {
                binding.tvModelStatus.text = "ផ្ទុកម៉ូដែលបរាជ័យ៖ ${e.message}"
            }
        }
    }

    private fun downloadAndLoadModel(repoId: String) {
        binding.btnDownloadLoad.isEnabled = false
        lifecycleScope.launch {
            try {
                val files = withContext(Dispatchers.IO) {
                    modelManager.findModel(repoId) ?: modelManager.downloadFromHuggingFace(repoId) { msg ->
                        runOnUiThread { binding.tvModelStatus.text = msg }
                    }
                }
                runOnUiThread { binding.tvModelStatus.text = "កំពុងផ្ទុក ONNX runtime ..." }
                val loaded = withContext(Dispatchers.IO) { ZipformerOnnxEngine(files) }
                engine?.close()
                engine = loaded
                binding.tvModelStatus.text = "រួចរាល់ (Offline)៖ ${files.name}"
                toast("ផ្ទុកម៉ូដែលជោគជ័យ!")
            } catch (e: Exception) {
                binding.tvModelStatus.text = "បរាជ័យ៖ ${e.message}"
            } finally {
                binding.btnDownloadLoad.isEnabled = true
            }
        }
    }

    private fun startAsrRecording() {
        val file = File(cacheDir, "asr_mic.wav")
        pendingAsrFile = file
        binding.tvAsrOutput.text = ""
        binding.tvAsrMeta.text = "រយៈពេល៖ – · ល្បឿន៖ –"
        val started = asrRecorder.start(
            outputFile = file,
            onLevel = { lvl -> runOnUiThread { binding.pbAsrLevel.progress = (lvl * 100).toInt() } },
            onError = { msg -> runOnUiThread {
                binding.tvAsrState.text = msg
                binding.btnAsrMic.text = "និយាយ → បំប្លែងជាអក្សរ"
            } }
        )
        if (started) {
            binding.btnAsrMic.text = "ឈប់ & បំប្លែង"
            binding.tvAsrState.text = "កំពុងស្តាប់..."
        }
    }

    private fun stopAsrRecordingAndTranscribe() {
        val dur = asrRecorder.stop()
        binding.btnAsrMic.text = "និយាយ → បំប្លែងជាអក្សរ"
        val file = pendingAsrFile ?: return
        pendingAsrFile = null
        if (dur < 0.25 || !file.isFile) {
            binding.tvAsrState.text = "សំឡេងខ្លីពេក"
            return
        }
        runTranscribe(file)
    }

    private fun transcribeFromUri(uri: Uri) {
        lifecycleScope.launch {
            try {
                val tmp = File(cacheDir, "picked_input.wav")
                withContext(Dispatchers.IO) {
                    contentResolver.openInputStream(uri)?.use { inp ->
                        FileOutputStream(tmp).use { out -> inp.copyTo(out) }
                    } ?: error("មិនអាចអានឯកសារបានទេ")
                }
                runTranscribe(tmp)
            } catch (e: Exception) {
                binding.tvAsrState.text = "បរាជ័យ៖ ${e.message}"
            }
        }
    }

    private fun runTranscribe(wavFile: File) {
        val eng = engine ?: return
        binding.tvAsrState.text = "កំពុងបំប្លែង..."
        lifecycleScope.launch {
            try {
                val res = withContext(Dispatchers.IO) {
                    val samples = WavRecorder.readWavToFloat16k(wavFile)
                    eng.transcribe(samples)
                }
                binding.tvAsrState.text = "បានបញ្ចប់"
                binding.tvAsrOutput.text = res.text.ifBlank { "(មិនឮសំឡេង / អត្ថបទទទេ)" }
                val speed = if (res.rtf > 0) "${"%.1f".format(1.0 / res.rtf)}× លឿនជាងពេលពិត" else "–"
                binding.tvAsrMeta.text = "រយៈពេល៖ ${"%.2f".format(res.durationSec)}s · ល្បឿន៖ $speed"
            } catch (e: Exception) {
                binding.tvAsrState.text = "កំហុស៖ ${e.message}"
            }
        }
    }

    private fun openUrl(url: String) {
        try {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
        } catch (_: Exception) {
            toast("មិនអាចបើកតំណភ្ជាប់បានទេ")
        }
    }

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (trainRecorder.recording) trainRecorder.stop()
        if (asrRecorder.recording) asrRecorder.stop()
        mediaPlayer?.release()
        engine?.close()
    }
}
