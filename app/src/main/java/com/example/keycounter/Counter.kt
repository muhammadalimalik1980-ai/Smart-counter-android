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
    private class Box(val x: Int, val y: Int, val w: Int, val h: Int) {
        val area: Int get() = w * h
    }

    private class KeyStage(
        val small: Mat, val g0: Mat, val g: Mat, val bh: Mat, val edges: Mat, val p99: Double
    ) {
        fun release() = listOf(small, g0, g, bh, edges).forEach { it.release() }
    }

    private val FRACS = doubleArrayOf(0.25, 0.35, 0.45, 0.55, 0.65, 0.8)

    private fun percentile(m: Mat, pct: Double): Double {
        val n = m.total().toInt()
        val bytes = ByteArray(n)
        m.get(0, 0, bytes)
        val hist = IntArray(256)
        for (v in bytes) hist[v.toInt() and 0xFF]++
        var acc = 0
        val target = n * pct / 100.0
        for (i in 0..255) { acc += hist[i]; if (acc >= target) return i.toDouble() }
        return 255.0
    }

    private fun keyStage(src: Bitmap, canny: Double): KeyStage {
        val (small, gray, _) = prep(src)
        val g0 = Mat()
        Imgproc.GaussianBlur(gray, g0, Size(), 1.0)
        val g = Mat()
        Imgproc.createCLAHE(3.0, Size(8.0, 8.0)).apply(g0, g)
        val bh = Mat()
        Imgproc.morphologyEx(
            g, bh, Imgproc.MORPH_BLACKHAT,
            Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(9.0, 9.0))
        )
        val e = Mat()
        Imgproc.Canny(g0, e, canny, canny * 2.5)
        Imgproc.dilate(e, e, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))
        gray.release()
        return KeyStage(small, g0, g, bh, e, percentile(bh, 99.0))
    }

    /** Key-shaped regions: gaps (dark thin lines + edges) are removed, what remains are key faces. */
    private fun keyCandidates(st: KeyStage, frac: Double, lineLen: Int): List<Box> {
        val gap = Mat()
        Imgproc.threshold(st.bh, gap, max(4.0, st.p99 * frac), 255.0, Imgproc.THRESH_BINARY)
        Core.bitwise_or(gap, st.edges, gap)
        // Keep only long straight gap lines (drops key legends/letters).
        val oh = Mat(); val ov = Mat()
        Imgproc.morphologyEx(gap, oh, Imgproc.MORPH_OPEN, Mat.ones(1, lineLen, CvType.CV_8U))
        Imgproc.morphologyEx(gap, ov, Imgproc.MORPH_OPEN, Mat.ones(lineLen, 1, CvType.CV_8U))
        Core.bitwise_or(oh, ov, gap)
        Core.bitwise_not(gap, gap)
        Imgproc.erode(gap, gap, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))

        val contours = ArrayList<MatOfPoint>()
        val hier = Mat()
        Imgproc.findContours(gap, contours, hier, Imgproc.RETR_CCOMP, Imgproc.CHAIN_APPROX_SIMPLE)
        val fa = st.g.rows().toDouble() * st.g.cols()
        val out = ArrayList<Box>()
        for ((i, c) in contours.withIndex()) {
            if (hier.get(0, i)[3] != -1.0) continue      // outer boundaries only (not holes)
            val a = Imgproc.contourArea(c)
            if (a < fa * 0.0004 || a > fa * 0.05) continue
            val r = Imgproc.boundingRect(c)
            val asp = r.width.toDouble() / r.height
            if (asp < 0.4 || asp > 8.0) continue
            if (a / (r.width.toDouble() * r.height) < 0.6) continue
            out.add(Box(r.x, r.y, r.width, r.height))
        }
        listOf(gap, oh, ov, hier).forEach { it.release() }
        contours.forEach { it.release() }
        return out
    }

    private fun selectKeys(c: List<Box>, ref: IntArray?): List<Box> {
        if (c.isEmpty()) return c
        val mw = ref?.get(0) ?: c.map { it.w }.sorted()[c.size / 2]
        val mh = ref?.get(1) ?: c.map { it.h }.sorted()[c.size / 2]
        return c.filter { abs(it.h - mh) <= 0.3 * mh && it.w >= 0.7 * mw && it.w <= 10 * mw }
    }

    /** ref = key size (w, h) in 640-px-wide image units, from a tap/drag; null = guess from the picture. */
    fun keys(src: Bitmap, sensitivity: Int, ref: IntArray?): CountResult {
        val canny = (25.0 - sensitivity * 0.2).coerceAtLeast(5.0)
        val st = keyStage(src, canny)
        val lineLen = ref?.let { max(7, (0.45 * min(it[0], it[1])).toInt()) } ?: 15
        var best: List<Box> = emptyList()
        for (f in FRACS) {
            val k = selectKeys(keyCandidates(st, f, lineLen), ref)
            if (k.size > best.size) best = k
        }
        val ov = Mat.zeros(st.small.size(), CvType.CV_8UC4)
        for (b in best) {
            Imgproc.rectangle(ov, Point(b.x.toDouble(), b.y.toDouble()),
                Point((b.x + b.w).toDouble(), (b.y + b.h).toDouble()), GREEN, 2)
        }
        val out = CountResult(best.size, toBitmap(ov))
        ov.release(); st.release()
        return out
    }

    /** Finds the key under a tap (x, y in source-bitmap pixels) and returns its size in 640-wide units. */
    fun keyAt(src: Bitmap, px: Int, py: Int): IntArray? {
        val st = keyStage(src, 15.0)
        val scale = W / src.width
        val x = px * scale
        val y = py * scale
        var bestBox: Box? = null
        var bestCount = -1
        for (f in FRACS) {
            val c = keyCandidates(st, f, 15)
            val n = selectKeys(c, null).size
            val hit = c.filter { x >= it.x && x <= it.x + it.w && y >= it.y && y <= it.y + it.h }
                .minByOrNull { it.area }
            if (hit != null && n > bestCount) { bestCount = n; bestBox = hit }
        }
        st.release()
        return bestBox?.let { intArrayOf(it.w, it.h) }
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
