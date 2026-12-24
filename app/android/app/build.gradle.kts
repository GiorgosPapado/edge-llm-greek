import java.util.Properties

plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.edgellm.edge_llm_app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "com.edgellm.edge_llm_app"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = 33 // Android 13+ (placeholder until the target phones are chosen)
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    // arm64 phones only: the ONNX Runtime AAR also ships x86/x86_64/armeabi-v7a libraries (about 55 MB).
    packaging {
        jniLibs { excludes += listOf("lib/x86/**", "lib/x86_64/**", "lib/armeabi-v7a/**") }
    }

    // Release signing is opt-in: with app/android/key.properties (gitignored; see docs/APP_TEST_BUILD.md) the release
    // build is signed with YOUR key; without it the build falls back to the debug key, as before.
    val keyProps = Properties()
    val keyPropsFile = rootProject.file("key.properties")
    val hasReleaseKey = keyPropsFile.exists()
    if (hasReleaseKey) keyPropsFile.inputStream().use { keyProps.load(it) }
    signingConfigs {
        if (hasReleaseKey) {
            create("release") {
                keyAlias = keyProps.getProperty("keyAlias")
                keyPassword = keyProps.getProperty("keyPassword")
                storeFile = file(keyProps.getProperty("storeFile"))
                storePassword = keyProps.getProperty("storePassword")
            }
        }
    }

    buildTypes {
        release {
            signingConfig = signingConfigs.getByName(if (hasReleaseKey) "release" else "debug")
            if (!hasReleaseKey) logger.warn("edge-llm: no android/key.properties, release APK is signed with the DEBUG key (test build only)")
            // Keep rules for JNI-only classes (ONNX Runtime); without them release builds crash at the first embed.
            // Flutter's Gradle plugin also picks up proguard-rules.pro by itself, so this is an explicit duplicate (harmless).
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}
