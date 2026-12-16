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
    private const val KW = 960.0          // key detection works at this width

    private class Box(val x: Int, val y: Int, val w: Int, val h: Int, val quality: Double = 0.0) {
        val area: Int get() = w * h
        fun overlap(o: Box): Int =
            max(0, min(x + w, o.x + o.w) - max(x, o.x)) * max(0, min(y + h, o.y + o.h) - max(y, o.y))
    }

    /** A key shape and the number of threshold passes that agreed on it. */
    private class Key(val box: Box, val votes: Int)

    /**
     * Binarizes the picture many different ways, keeps the key-shaped contours from each,
     * and groups the ones that land in the same place. Glare or low contrast breaks any
     * single threshold, but most keys survive at least one.
     */
    private fun findShapes(src: Bitmap): Pair<Size, List<Key>> {
        val rgba = Mat()
        Utils.bitmapToMat(src, rgba)
        val scale = KW / rgba.cols()
        val small = Mat()
        Imgproc.resize(rgba, small, Size(), scale, scale, Imgproc.INTER_LINEAR)
        val gray = Mat()
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.GaussianBlur(gray, gray, Size(), 1.0)
        val cl = Mat()
        Imgproc.createCLAHE(2.0, Size(8.0, 8.0)).apply(gray, cl)

        val frameArea = gray.rows().toDouble() * gray.cols()
        val found = ArrayList<Box>()
        val bin = Mat()
        val k3 = Mat.ones(3, 3, CvType.CV_8U)
        val k5 = Mat.ones(5, 5, CvType.CV_8U)

        fun collect() {
            val contours = ArrayList<MatOfPoint>()
            val hier = Mat()
            Imgproc.findContours(bin, contours, hier, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
            for (c in contours) {
                val a = Imgproc.contourArea(c)
                if (a < frameArea * 0.0012 || a > frameArea * 0.04) continue
                val r = Imgproc.boundingRect(c)
                val asp = r.width.toDouble() / r.height
                if (asp < 0.4 || asp > 4.0) continue
                val idx = MatOfInt()
                Imgproc.convexHull(c, idx)
                val pts = c.toArray()
                val hull = MatOfPoint(*idx.toArray().map { pts[it] }.toTypedArray())
                val solidity = a / max(1.0, Imgproc.contourArea(hull))
                val fill = a / (r.width.toDouble() * r.height)
                idx.release(); hull.release()
                if (solidity < 0.85 || fill < 0.68) continue
                found.add(Box(r.x, r.y, r.width, r.height, solidity * fill))
            }
            contours.forEach { it.release() }
            hier.release()
        }

        for (block in intArrayOf(21, 35, 51, 81)) {
            for (c in doubleArrayOf(-12.0, -6.0, -2.0, 3.0, 8.0)) {
                Imgproc.adaptiveThreshold(cl, bin, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                    Imgproc.THRESH_BINARY, block, c)
                Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_OPEN, k3)
                collect()
            }
        }
        for (lo in doubleArrayOf(10.0, 20.0, 35.0, 60.0)) {
            Imgproc.Canny(gray, bin, lo, lo * 2.5)
            Imgproc.dilate(bin, bin, k3)
            Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_CLOSE, k5)
            Core.bitwise_not(bin, bin)
            collect()
        }

        val groups = ArrayList<ArrayList<Box>>()
        for (b in found.sortedByDescending { it.quality }) {
            val g = groups.firstOrNull {
                val i = b.overlap(it[0]).toDouble()
                i / (b.area + it[0].area - i) > 0.5
            }
            if (g != null) g.add(b) else groups.add(arrayListOf(b))
        }
        val keys = groups.map { g ->
            fun med(f: (Box) -> Int) = g.map(f).sorted()[g.size / 2]
            Key(Box(med { it.x }, med { it.y }, med { it.w }, med { it.h }), g.size)
        }
        val size = small.size()
        listOf(rgba, small, gray, cl, bin, k3, k5).forEach { it.release() }
        return size to keys
    }

    /** ref = key size (w, h) in 640-px-wide image units, from a tap/drag; null = guess from the picture. */
    fun keys(src: Bitmap, sensitivity: Int, ref: IntArray?): CountResult {
        val (size, all) = findShapes(src)
        val minVotes = if (ref != null) (if (sensitivity < 25) 2 else 1)
            else if (sensitivity > 66) 2 else if (sensitivity < 33) 4 else 3
        var shapes = all.filter { it.votes >= minVotes }

        if (shapes.isNotEmpty()) {
            val k = KW / W
            val mw = ref?.let { it[0] * k } ?: shapes.map { it.box.w }.sorted()[shapes.size / 2].toDouble()
            val mh = ref?.let { it[1] * k } ?: shapes.map { it.box.h }.sorted()[shapes.size / 2].toDouble()
            shapes = shapes.filter {
                val w = it.box.w / mw
                val h = it.box.h / mh
                (h in 0.65..1.3 && w >= 0.65 && w <= 7.0) ||      // normal and wide keys
                    (w in 0.65..1.3 && h > 1.3 && h <= 2.4)       // tall keys (numpad + and Enter)
            }
        }

        val best = ArrayList<Box>()
        for (s in shapes.sortedByDescending { it.votes }) {
            if (best.all { s.box.overlap(it) < 0.4 * min(s.box.area, it.area) }) best.add(s.box)
        }

        val ov = Mat.zeros(size, CvType.CV_8UC4)
        for (b in best) {
            Imgproc.rectangle(ov, Point(b.x.toDouble(), b.y.toDouble()),
                Point((b.x + b.w).toDouble(), (b.y + b.h).toDouble()), GREEN, 3)
        }
        val out = CountResult(best.size, toBitmap(ov))
        ov.release()
        return out
    }

    /** Finds the key under a tap (x, y in source-bitmap pixels) and returns its size in 640-wide units. */
    fun keyAt(src: Bitmap, px: Int, py: Int): IntArray? {
        val scale = KW / src.width
        val x = px * scale
        val y = py * scale
        val hit = findShapes(src).second
            .filter { x >= it.box.x && x <= it.box.x + it.box.w && y >= it.box.y && y <= it.box.y + it.box.h }
            .maxByOrNull { it.votes } ?: return null
        val k = W / KW
        return intArrayOf((hit.box.w * k).toInt(), (hit.box.h * k).toInt())
    }

    /** Region of the item under a tap (grows over similar colour, stops at edges). Source-bitmap pixels. */
    fun regionAt(src: Bitmap, px: Int, py: Int): android.graphics.Rect {
        val (small, gray, scale) = prep(src)
        val x = (px * scale).toInt().coerceIn(2, small.cols() - 3)
        val y = (py * scale).toInt().coerceIn(2, small.rows() - 3)
        val g = Mat()
        Imgproc.GaussianBlur(gray, g, Size(), 1.0)
        val e = Mat()
        Imgproc.Canny(g, e, 15.0, 40.0)
        Imgproc.dilate(e, e, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))

        val mask = Mat.zeros(small.rows() + 2, small.cols() + 2, CvType.CV_8U)
        val inner = mask.submat(1, small.rows() + 1, 1, small.cols() + 1)
        e.copyTo(inner)
        Imgproc.rectangle(mask, Point(x - 1.0, y - 1.0), Point(x + 3.0, y + 3.0), Scalar(0.0), -1)

        val rgb = Mat()
        Imgproc.cvtColor(small, rgb, Imgproc.COLOR_RGBA2RGB)
        val rect = Rect()
        Imgproc.floodFill(
            rgb, mask, Point(x.toDouble(), y.toDouble()), Scalar(255.0, 255.0, 255.0), rect,
            Scalar(12.0, 12.0, 12.0), Scalar(12.0, 12.0, 12.0),
            4 or Imgproc.FLOODFILL_MASK_ONLY or (255 shl 8)
        )

        val fa = small.rows().toDouble() * small.cols()
        val area = rect.width.toDouble() * rect.height
        val box = if (area < fa * 0.0003 || area > fa * 0.35) {
            val half = (small.cols() * 0.06).toInt()
            Rect(x - half, y - half, 2 * half, 2 * half)
        } else Rect(rect.x - 2, rect.y - 2, rect.width + 4, rect.height + 4)

        val inv = 1.0 / scale
        val l = (box.x * inv).toInt().coerceIn(0, src.width - 2)
        val t = (box.y * inv).toInt().coerceIn(0, src.height - 2)
        val r = ((box.x + box.width) * inv).toInt().coerceIn(l + 1, src.width)
        val b = ((box.y + box.height) * inv).toInt().coerceIn(t + 1, src.height)
        listOf(small, gray, g, e, mask, inner, rgb).forEach { it.release() }
        return android.graphics.Rect(l, t, r, b)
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
