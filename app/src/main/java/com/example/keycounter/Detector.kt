package com.example.keycounter

import android.content.Context
import android.graphics.Bitmap
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.task.vision.detector.ObjectDetector
import kotlin.math.max

/** On-device object recognition (EfficientDet-Lite0, 80 everyday COCO classes). */
class Detector(ctx: Context) {

    private val detector: ObjectDetector = ObjectDetector.createFromFileAndOptions(
        ctx, "efficientdet.tflite",
        ObjectDetector.ObjectDetectorOptions.builder()
            .setMaxResults(25)
            .setScoreThreshold(0.2f)
            .build()
    )

    fun run(src: Bitmap, minScore: Float, target: String?): CountResult {
        val dets = detector.detect(TensorImage.fromBitmap(src))
        val scale = 640.0 / src.width
        val ov = Mat.zeros(Size(640.0, Math.round(src.height * scale).toDouble()), CvType.CV_8UC4)
        val green = Scalar(0.0, 255.0, 0.0, 255.0)
        val counts = LinkedHashMap<String, Int>()

        for (d in dets) {
            val cat = d.categories.firstOrNull() ?: continue
            if (cat.score < minScore) continue
            val label = cat.label
            if (target != null && !label.equals(target, ignoreCase = true)) continue
            counts[label] = (counts[label] ?: 0) + 1
            val b = d.boundingBox
            Imgproc.rectangle(
                ov, Point(b.left * scale, b.top * scale), Point(b.right * scale, b.bottom * scale), green, 2
            )
            Imgproc.putText(
                ov, "$label ${(cat.score * 100).toInt()}%",
                Point(b.left * scale, max(14.0, b.top * scale - 4)),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, green, 1
            )
        }
        val detail = counts.entries.joinToString(" · ") { "${it.value} ${it.key}" }
        val out = CountResult(counts.values.sum(), Counter.toBitmap(ov), detail)
        ov.release()
        return out
    }
}
