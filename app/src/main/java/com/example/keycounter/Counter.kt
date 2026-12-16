package com.example.keycounter

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class CountResult(val count: Int, val overlay: Bitmap, val detail: String = "")

object Counter {

    private const val W = 640.0
    private val GREEN = Scalar(0.0, 255.0, 0.0, 255.0)

    private fun prep(src: Bitmap): Triple<Mat, Mat, Double> {
        val rgba = Mat()
        Utils.bitmapToMat(src, rgba)
        val scale = W / rgba.cols()
        val small = Mat()
        Imgproc.resize(rgba, small, Size(), scale, scale, Imgproc.INTER_AREA)
        val gray = Mat()
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGBA2GRAY)
        rgba.release()
        return Triple(small, gray, scale)
    }

    fun toBitmap(m: Mat): Bitmap {
        val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(m, b)
        return b
    }

    // ---------------------------------------------------------------- KEYS
    fun keys(src: Bitmap, sensitivity: Int): CountResult {
        val (small, gray, _) = prep(src)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)
        val low = (130 - sensitivity).toDouble().coerceAtLeast(10.0)
        val edges = Mat()
        Imgproc.Canny(gray, edges, low, low * 2.5)
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        Imgproc.dilate(edges, edges, kernel)
        Core.bitwise_not(edges, edges)

        val contours = ArrayList<MatOfPoint>()
        Imgproc.findContours(edges, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

        val frameArea = small.rows().toDouble() * small.cols()
        val cand = ArrayList<Pair<Rect, Double>>()
        for (c in contours) {
            val area = Imgproc.contourArea(c)
            if (area < frameArea * 0.0008 || area > frameArea * 0.05) continue
            val r = Imgproc.boundingRect(c)
            val aspect = r.width.toDouble() / r.height
            if (aspect < 0.4 || aspect > 6.0) continue
            if (area / (r.width.toDouble() * r.height) < 0.6) continue
            cand.add(r to area)
        }
        val kept = if (cand.isEmpty()) cand else {
            val med = cand.map { it.second }.sorted()[cand.size / 2]
            cand.filter { it.second >= med * 0.35 && it.second <= med * 12 }
        }

        val ov = Mat.zeros(small.size(), CvType.CV_8UC4)
        for ((r, _) in kept) Imgproc.rectangle(ov, r.tl(), r.br(), GREEN, 2)
        val out = CountResult(kept.size, toBitmap(ov))
        listOf(small, gray, edges, kernel, ov).forEach { it.release() }
        contours.forEach { it.release() }
        return out
    }

    // ---------------------------------------------------------------- AUTO
    /** Counts separate objects against a fairly plain background. */
    fun blobs(src: Bitmap, sensitivity: Int): CountResult {
        val (small, gray, _) = prep(src)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)
        val bin = Mat()
        Imgproc.threshold(gray, bin, 0.0, 255.0, Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU)

        // Make the background (image border) black and objects white.
        val w = bin.cols(); val h = bin.rows()
        val b = 6
        val border = (Core.mean(bin.submat(0, b, 0, w)).`val`[0] +
                Core.mean(bin.submat(h - b, h, 0, w)).`val`[0] +
                Core.mean(bin.submat(0, h, 0, b)).`val`[0] +
                Core.mean(bin.submat(0, h, w - b, w)).`val`[0]) / 4.0
        if (border > 127) Core.bitwise_not(bin, bin)

        val k = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_OPEN, k)

        val dist = Mat()
        Imgproc.distanceTransform(bin, dist, Imgproc.DIST_L2, 5)
        val maxVal = Core.minMaxLoc(dist).maxVal
        val frac = 0.15 + sensitivity * 0.006
        val fg32 = Mat(); val fg = Mat()
        Imgproc.threshold(dist, fg32, frac * maxVal, 255.0, Imgproc.THRESH_BINARY)
        fg32.convertTo(fg, CvType.CV_8U)

        val labels = Mat(); val stats = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(fg, labels, stats, cent)
        val areas = ArrayList<Pair<Int, Double>>()
        for (i in 1 until n) {
            val a = stats.get(i, Imgproc.CC_STAT_AREA)[0]
            if (a >= 12) areas.add(i to a)
        }
        val kept = if (areas.isEmpty()) areas else {
            val med = areas.map { it.second }.sorted()[areas.size / 2]
            areas.filter { it.second >= med * 0.25 }
        }

        val ov = Mat.zeros(small.size(), CvType.CV_8UC4)
        for ((i, _) in kept) {
            val x = stats.get(i, Imgproc.CC_STAT_LEFT)[0].toInt()
            val y = stats.get(i, Imgproc.CC_STAT_TOP)[0].toInt()
            val ww = stats.get(i, Imgproc.CC_STAT_WIDTH)[0].toInt()
            val hh = stats.get(i, Imgproc.CC_STAT_HEIGHT)[0].toInt()
            Imgproc.rectangle(ov, Point(x - 3.0, y - 3.0), Point(x + ww + 3.0, y + hh + 3.0), GREEN, 2)
        }
        val out = CountResult(kept.size, toBitmap(ov))
        listOf(small, gray, bin, k, dist, fg32, fg, labels, stats, cent, ov).forEach { it.release() }
        return out
    }

    // --------------------------------------------------------------- MATCH
    private class Hit(val r: Rect, val score: Double)

    /** Counts every copy of the example item (template) found in the frame. */
    fun match(src: Bitmap, tpl: Bitmap, sensitivity: Int): CountResult {
        val (small, gray, scale) = prep(src)
        val t = Mat(); Utils.bitmapToMat(tpl, t)
        val tSmall = Mat(); Imgproc.resize(t, tSmall, Size(), scale, scale, Imgproc.INTER_AREA)
        val tGray = Mat(); Imgproc.cvtColor(tSmall, tGray, Imgproc.COLOR_RGBA2GRAY)

        val thr = 0.9 - 0.4 * sensitivity / 100.0
        val hits = ArrayList<Hit>()
        for (s in doubleArrayOf(0.8, 0.9, 1.0, 1.1, 1.25)) {
            val ts = Mat()
            Imgproc.resize(tGray, ts, Size(), s, s, Imgproc.INTER_LINEAR)
            if (ts.cols() < 8 || ts.rows() < 8 || ts.cols() >= gray.cols() || ts.rows() >= gray.rows()) {
                ts.release(); continue
            }
            val res = Mat()
            Imgproc.matchTemplate(gray, ts, res, Imgproc.TM_CCOEFF_NORMED)
            var guard = 0
            while (guard++ < 400) {
                val mm = Core.minMaxLoc(res)
                if (mm.maxVal.isNaN() || mm.maxVal < thr) break
                val p = mm.maxLoc
                hits.add(Hit(Rect(p.x.toInt(), p.y.toInt(), ts.cols(), ts.rows()), mm.maxVal))
                val x0 = max(0.0, p.x - ts.cols() / 2.0)
                val y0 = max(0.0, p.y - ts.rows() / 2.0)
                val x1 = min(res.cols() - 1.0, p.x + ts.cols() / 2.0)
                val y1 = min(res.rows() - 1.0, p.y + ts.rows() / 2.0)
                Imgproc.rectangle(res, Point(x0, y0), Point(x1, y1), Scalar(-1.0), -1)
            }
            ts.release(); res.release()
        }

        // Non-max suppression across all scales.
        hits.sortByDescending { it.score }
        val accepted = ArrayList<Hit>()
        for (h in hits) {
            val cx = h.r.x + h.r.width / 2.0
            val cy = h.r.y + h.r.height / 2.0
            val dup = accepted.any {
                abs(cx - (it.r.x + it.r.width / 2.0)) < 0.5 * h.r.width &&
                        abs(cy - (it.r.y + it.r.height / 2.0)) < 0.5 * h.r.height
            }
            if (!dup) accepted.add(h)
        }

        val ov = Mat.zeros(small.size(), CvType.CV_8UC4)
        for (h in accepted) Imgproc.rectangle(ov, h.r.tl(), h.r.br(), GREEN, 2)
        val out = CountResult(accepted.size, toBitmap(ov))
        listOf(small, gray, t, tSmall, tGray, ov).forEach { it.release() }
        return out
    }
}
