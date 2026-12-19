package com.edgellm.edge_llm_app

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File

/** Read-only device facts for the Dart probes. Channel: edge_llm/platform. */
class PlatformProbe : FlutterPlugin, MethodChannel.MethodCallHandler {
    private var context: Context? = null
    private var channel: MethodChannel? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        channel = MethodChannel(binding.binaryMessenger, CHANNEL).also { it.setMethodCallHandler(this) }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel?.setMethodCallHandler(null)
        channel = null
        context = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        val ctx = context
        if (ctx == null) {
            result.error("no_context", "plugin detached", null)
            return
        }
        try {
            when (call.method) {
                "deviceInfo" -> result.success(deviceInfo(ctx))
                "freeBytes" -> result.success(freeBytes(call.argument<String>("path"), ctx.filesDir))
                "networkType" -> result.success(networkType(ctx))
                "thermal" -> result.success(thermal(ctx))
                "peakRssBytes" -> result.success(peakRssBytes())
                else -> result.notImplemented()
            }
        } catch (e: Exception) {
            result.error("probe_failed", e.javaClass.simpleName, null)
        }
    }

    private fun deviceInfo(ctx: Context): Map<String, Any?> {
        val mi = ActivityManager.MemoryInfo()
        (ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi)
        return mapOf(
            "totalMemBytes" to mi.totalMem,
            "sdkInt" to Build.VERSION.SDK_INT,
            "release" to Build.VERSION.RELEASE,
            "socManufacturer" to Build.SOC_MANUFACTURER,
            "socModel" to Build.SOC_MODEL,
            "hardware" to Build.HARDWARE,
            "manufacturer" to Build.MANUFACTURER,
            "model" to Build.MODEL,
        )
    }

    /** Free bytes on the volume holding [path] (nearest existing ancestor), default app files dir. */
    private fun freeBytes(path: String?, default: File): Long {
        var f: File? = if (path.isNullOrEmpty()) default else File(path)
        while (f != null && !f.exists()) f = f.parentFile
        if (f == null) throw IllegalArgumentException("no existing ancestor")
        return StatFs(f.absolutePath).availableBytes
    }

    private fun networkType(ctx: Context): Map<String, Any?> {
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork)
            ?: return mapOf("transport" to "none", "metered" to null)
        val transport = when {
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "ethernet"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "cellular"
            else -> "other"
        }
        val unmetered = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
        return mapOf("transport" to transport, "metered" to !unmetered)
    }

    private fun thermal(ctx: Context): Map<String, Any?> {
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        val battery: Intent? = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        // EXTRA_TEMPERATURE is tenths of a degree C; absent -> null, never 0.
        val tenths = battery?.let {
            if (it.hasExtra(BatteryManager.EXTRA_TEMPERATURE)) it.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) else null
        }
        val level = battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = battery?.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        val pct = if (level != null && scale != null && level >= 0 && scale > 0) level * 100.0 / scale else null
        return mapOf(
            "thermalStatus" to pm.currentThermalStatus,
            "batteryTempC" to tenths?.let { it / 10.0 },
            "batteryPercent" to pct,
        )
    }

    /** Peak resident set (VmHWM) of this process in bytes, or null if unreadable. */
    private fun peakRssBytes(): Long? {
        for (line in File("/proc/self/status").readLines()) {
            if (line.startsWith("VmHWM:")) {
                val kb = line.substringAfter(':').trim().split(Regex("\\s+")).firstOrNull()?.toLongOrNull()
                return kb?.let { it * 1024 }
            }
        }
        return null
    }

    companion object {
        const val CHANNEL = "edge_llm/platform"
    }
}
