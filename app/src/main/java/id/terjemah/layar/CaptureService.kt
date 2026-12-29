package id.terjemah.layar

import android.app.*
import android.content.Intent
import android.content.res.Configuration
import android.graphics.*
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.*
import android.util.DisplayMetrics
import android.util.LruCache
import android.view.*
import android.widget.FrameLayout
import android.widget.TextView
import android.widget.Toast
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import kotlin.math.abs

class CaptureService : Service() {
    private val wm by lazy { getSystemService(WindowManager::class.java) }
    private val ocr = TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build())
    private val worker = java.util.concurrent.Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var zh: Marian? = null
    private var en: Marian? = null
    private val cache = LruCache<String, String>(500)
    private var projection: MediaProjection? = null
    private var display: VirtualDisplay? = null
    private var reader: ImageReader? = null
    private var frame: Image? = null
    @Volatile private var overlay: FrameLayout? = null
    private var button: TextView? = null
    private var ready = false
    private var busy = false

    override fun onBind(i: Intent?): IBinder? = null

    override fun onStartCommand(i: Intent?, flags: Int, id: Int): Int {
        if (i?.action == "stop" || i == null) { stopSelf(); return START_NOT_STICKY }
        if (projection != null) return START_NOT_STICKY
        notifyForeground()
        @Suppress("DEPRECATION")
        val data = i.getParcelableExtra<Intent>("data")!!
        val mp = getSystemService(MediaProjectionManager::class.java)
            .getMediaProjection(i.getIntExtra("code", 0), data)!!
        projection = mp
        mp.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() = stopSelf()
        }, Handler(Looper.getMainLooper()))
        setupCapture()
        addButton()
        toast("Memuat model...")
        worker.execute {
            try {
                zh = Marian(this, "zh-en"); en = Marian(this, "en-id")
                main.post { ready = true; toast("Model siap") }
            } catch (e: Exception) {
                main.post { toast("Gagal memuat model: ${e.message}") }
            }
        }
        return START_NOT_STICKY
    }

    private fun notifyForeground() {
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel("c", "Penerjemah", NotificationManager.IMPORTANCE_LOW))
        val stop = PendingIntent.getService(this, 0,
            Intent(this, javaClass).setAction("stop"), PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, "c")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setContentTitle("Penerjemah layar aktif")
            .setContentText("Ketuk untuk berhenti")
            .setContentIntent(stop).build()
        startForeground(1, n)
    }

    private fun setupCapture() {
        val m = DisplayMetrics()
        @Suppress("DEPRECATION") wm.defaultDisplay.getRealMetrics(m)
        val r = ImageReader.newInstance(m.widthPixels, m.heightPixels, PixelFormat.RGBA_8888, 3)
        // Simpan hanya frame terbaru, konversi dilakukan saat tombol diketuk
        r.setOnImageAvailableListener({ src ->
            val next = src.acquireLatestImage() ?: return@setOnImageAvailableListener
            frame?.close()
            frame = next
        }, Handler(Looper.getMainLooper()))
        val old = reader
        frame?.close(); frame = null
        reader = r
        val d = display
        if (d == null) {
            display = projection!!.createVirtualDisplay("layar", m.widthPixels, m.heightPixels,
                m.densityDpi, DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, r.surface, null, null)
        } else {
            d.resize(m.widthPixels, m.heightPixels, m.densityDpi)
            d.surface = r.surface
        }
        old?.close()
    }

    override fun onConfigurationChanged(c: Configuration) {
        super.onConfigurationChanged(c)
        clear()
        if (projection != null) setupCapture()
    }

    private fun params(w: Int, h: Int, extra: Int) = WindowManager.LayoutParams(w, h,
        WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or extra,
        PixelFormat.TRANSLUCENT).apply {
        gravity = Gravity.TOP or Gravity.START
        if (Build.VERSION.SDK_INT >= 28) layoutInDisplayCutoutMode =
            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
    }

    private fun addButton() {
        val size = (52 * resources.displayMetrics.density).toInt()
        val p = params(size, size, 0).apply { y = size * 4 }
        val b = TextView(this).apply {
            text = "ID"; textSize = 18f; gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.OVAL
                setColor(0xCC1565C0.toInt())
            }
        }
        var dx = 0f; var dy = 0f; var sx = 0; var sy = 0; var moved = false
        b.setOnTouchListener { v, e ->
            when (e.action) {
                MotionEvent.ACTION_DOWN -> { dx = e.rawX; dy = e.rawY; sx = p.x; sy = p.y; moved = false }
                MotionEvent.ACTION_MOVE -> {
                    val x = e.rawX - dx; val y = e.rawY - dy
                    if (abs(x) + abs(y) > 20) moved = true
                    if (moved) { p.x = sx + x.toInt(); p.y = sy + y.toInt(); wm.updateViewLayout(v, p) }
                }
                MotionEvent.ACTION_UP -> if (!moved) { if (overlay != null) clear() else translate() }
            }
            true
        }
        wm.addView(b, p); button = b
    }

    private fun translate() {
        if (!ready) return toast("Model masih dimuat")
        val img = frame ?: return toast("Belum ada gambar layar")
        if (busy) return
        busy = true
        val plane = img.planes[0]
        val padded = Bitmap.createBitmap(plane.rowStride / plane.pixelStride, img.height, Bitmap.Config.ARGB_8888)
        plane.buffer.rewind()
        padded.copyPixelsFromBuffer(plane.buffer)
        val bmp = Bitmap.createBitmap(padded, 0, 0, img.width, img.height)
        ocr.process(InputImage.fromBitmap(bmp, 0))
            .addOnSuccessListener { show(it) }
            .addOnFailureListener { toast("OCR gagal") }
            .addOnCompleteListener { busy = false }
    }

    private fun show(result: Text) {
        val lines = result.textBlocks.flatMap { it.lines }
            .filter { l -> l.text.any { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.HAN } }
        if (lines.isEmpty()) return toast("Tidak ada teks Mandarin")
        clear()
        val root = FrameLayout(this)
        val p = params(-1, -1, WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE).apply { alpha = 0.8f }
        wm.addView(root, p); overlay = root
        root.post {
            if (overlay !== root) return@post
            val at = IntArray(2); root.getLocationOnScreen(at)
            // Tiap baris tampil begitu selesai, tanpa menunggu yang lain
            for (l in lines) {
                val box = l.boundingBox ?: continue
                val put = { s: String ->
                    if (overlay === root) root.addView(TextView(this).apply {
                        text = s; setTextColor(Color.WHITE); setBackgroundColor(Color.BLACK)
                        includeFontPadding = false
                        setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, box.height() * 0.7f)
                        minWidth = box.width(); minHeight = box.height()
                        maxWidth = maxOf(box.width(), root.width - (box.left - at[0]))
                    }, FrameLayout.LayoutParams(-2, -2).apply {
                        leftMargin = box.left - at[0]; topMargin = box.top - at[1]
                    })
                }
                worker.execute {
                    if (overlay !== root) return@execute
                    try {
                        val t = cache.get(l.text) ?: en!!.translate(zh!!.translate(l.text)).also { cache.put(l.text, it) }
                        main.post { put(t) }
                    } catch (e: Exception) {
                        main.post { toast("Gagal menerjemahkan: ${e.message}") }
                    }
                }
            }
        }
    }

    private fun clear() { overlay?.let { wm.removeView(it) }; overlay = null }
    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_SHORT).show()

    override fun onDestroy() {
        clear()
        button?.let { wm.removeView(it) }
        display?.release(); frame?.close(); reader?.close()
        projection?.stop()
        ocr.close(); worker.shutdown()
        super.onDestroy()
    }
}
