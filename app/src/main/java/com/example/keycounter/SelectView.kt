package com.example.keycounter

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.max
import kotlin.math.min

/** Transparent view: when active, lets the user drag a box around one example item. */
class SelectView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {

    var active = false
        set(v) { field = v; rect = null; invalidate() }
    var onSelected: ((RectF) -> Unit)? = null
    var onTap: ((Float, Float) -> Unit)? = null

    private var sx = 0f
    private var sy = 0f
    private var rect: RectF? = null
    private val paint = Paint().apply {
        color = Color.YELLOW; style = Paint.Style.STROKE; strokeWidth = 6f
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!active) return false
        val r = RectF(min(sx, e.x), min(sy, e.y), max(sx, e.x), max(sy, e.y))
        when (e.action) {
            MotionEvent.ACTION_DOWN -> { sx = e.x; sy = e.y; rect = RectF(sx, sy, sx, sy) }
            MotionEvent.ACTION_MOVE -> rect = r
            MotionEvent.ACTION_UP -> {
                rect = null
                if (r.width() > 30 || r.height() > 30) onSelected?.invoke(r) else onTap?.invoke(e.x, e.y)
            }
        }
        invalidate()
        return true
    }

    override fun onDraw(canvas: Canvas) {
        rect?.let { canvas.drawRect(it, paint) }
    }
}
