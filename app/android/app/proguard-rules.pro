# ONNX Runtime's native library looks Java classes up by name through JNI (TensorInfo, OnnxTensor, ...).
# R8 sees no Java caller and strips them, which aborts the process in OrtSession.run on release builds.
-keep class ai.onnxruntime.** { *; }
-keep class com.masicai.flutteronnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
