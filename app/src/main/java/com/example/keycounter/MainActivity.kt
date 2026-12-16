package com.example.keycounter

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.RectF
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: ImageView
    private lateinit var frozenImage: ImageView
    private lateinit var selectView: SelectView
    private lateinit var countText: TextView
    private lateinit var selectButton: Button
    private lateinit var freezeButton: Button

    private val executor = Executors.newSingleThreadExecutor()
    @Volatile private var frozen = false
    @Volatile private var sensitivity = 50
    @Volatile private var mode = 0              // 0 keys, 1 auto, 2 match, 3 AI
    @Volatile private var template: Bitmap? = null
    @Volatile private var targetClass: String? = null
    private var detector: Detector? = null
    private var detectorFailed = false
    private lateinit var classSpinner: Spinner
    private var lastFrame: Bitmap? = null       // UI thread only
    private var lastRun = 0L

    private val permission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "OpenCV failed to load", Toast.LENGTH_LONG).show()
            return
        }

        previewView = findViewById(R.id.previewView)
        overlay = findViewById(R.id.overlay)
        frozenImage = findViewById(R.id.frozenImage)
        selectView = findViewById(R.id.selectView)
        countText = findViewById(R.id.countText)
        selectButton = findViewById(R.id.selectButton)
        freezeButton = findViewById(R.id.freezeButton)

        findViewById<SeekBar>(R.id.sensitivity).setOnSeekBarChangeListener(
            object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) { sensitivity = p }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })

        classSpinner = findViewById(R.id.classSpinner)
        val classes = listOf(
            "All", "person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog",
            "bottle", "cup", "bowl", "chair", "couch", "laptop", "keyboard", "mouse", "cell phone",
            "book", "clock", "vase", "apple", "banana", "orange", "pizza", "sports ball",
            "backpack", "umbrella", "scissors", "toothbrush"
        )
        classSpinner.adapter = object : ArrayAdapter<String>(
            this, android.R.layout.simple_spinner_item, classes
        ) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View =
                (super.getView(position, convertView, parent) as TextView).apply { setTextColor(Color.WHITE) }
        }
        classSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                targetClass = if (pos == 0) null else classes[pos]
            }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }

        findViewById<RadioGroup>(R.id.modeGroup).setOnCheckedChangeListener { _, id ->
            mode = when (id) {
                R.id.modeAuto -> 1
                R.id.modeMatch -> 2
                R.id.modeAi -> 3
                else -> 0
            }
            selectButton.visibility = if (mode == 2) View.VISIBLE else View.GONE
            classSpinner.visibility = if (mode == 3) View.VISIBLE else View.GONE
            overlay.setImageBitmap(null)
            countText.text = if (mode == 2 && template == null) "Select an item" else "Count: 0"
            setFrozen(false)
        }

        freezeButton.setOnClickListener { setFrozen(!frozen) }

        selectButton.setOnClickListener {
            if (lastFrame == null) {
                Toast.makeText(this, "Wait for the camera to start", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            setFrozen(true)
            selectView.active = true
            Toast.makeText(this, "Drag a box around ONE item", Toast.LENGTH_LONG).show()
        }

        selectView.onSelected = { r -> onItemSelected(r) }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED) startCamera()
        else permission.launch(Manifest.permission.CAMERA)
    }

    private fun setFrozen(value: Boolean) {
        frozen = value
        freezeButton.text = if (value) "Resume" else "Freeze"
        val frame = lastFrame
        if (value && frame != null) {
            frozenImage.setImageBitmap(frame)
            frozenImage.visibility = View.VISIBLE
        } else {
            frozenImage.visibility = View.GONE
            selectView.active = false
        }
    }

    /** Converts the dragged box (view coords) into the frozen frame's pixels and keeps it as the template. */
    private fun onItemSelected(r: RectF) {
        val bmp = lastFrame ?: return
        val vw = selectView.width.toFloat()
        val vh = selectView.height.toFloat()
        val s = max(vw / bmp.width, vh / bmp.height)          // centerCrop scale
        val ox = (bmp.width * s - vw) / 2f
        val oy = (bmp.height * s - vh) / 2f
        val x0 = ((r.left + ox) / s).toInt().coerceIn(0, bmp.width - 2)
        val y0 = ((r.top + oy) / s).toInt().coerceIn(0, bmp.height - 2)
        val x1 = ((r.right + ox) / s).toInt().coerceIn(x0 + 1, bmp.width)
        val y1 = ((r.bottom + oy) / s).toInt().coerceIn(y0 + 1, bmp.height)
        template = Bitmap.createBitmap(bmp, x0, y0, x1 - x0, y1 - y0)
        setFrozen(false)
        countText.text = "Count: 0"
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(executor) { analyze(it) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        try {
            val now = System.currentTimeMillis()
            if (frozen || now - lastRun < 250) return
            lastRun = now

            var bmp = image.toBitmap()
            val rot = image.imageInfo.rotationDegrees
            if (rot != 0) {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
            }

            val tpl = template
            var msg = "Select an item"
            val result = when (mode) {
                0 -> Counter.keys(bmp, sensitivity)
                1 -> Counter.blobs(bmp, sensitivity)
                2 -> if (tpl == null) null else Counter.match(bmp, tpl, sensitivity)
                else -> {
                    if (detector == null && !detectorFailed) {
                        try { detector = Detector(applicationContext) } catch (e: Throwable) { detectorFailed = true }
                    }
                    val d = detector
                    if (d == null) { msg = "AI model missing"; null }
                    else d.run(bmp, 0.7f - 0.5f * sensitivity / 100f, targetClass)
                }
            }
            val frame = bmp
            runOnUiThread {
                if (frozen) return@runOnUiThread
                lastFrame = frame
                if (result == null) {
                    countText.text = msg
                    overlay.setImageBitmap(null)
                } else {
                    countText.text = "Count: ${result.count}" +
                        (if (result.detail.isNotEmpty()) "\n${result.detail}" else "")
                    overlay.setImageBitmap(result.overlay)
                }
            }
        } finally {
            image.close()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
    }
}
