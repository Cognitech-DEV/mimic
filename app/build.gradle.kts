import java.io.File
import java.net.URI
import java.security.MessageDigest

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "dev.cognitech.mimic"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.cognitech.mimic"
        minSdk = 28
        targetSdk = 35
        versionCode = System.getenv("VERSION_CODE")?.toIntOrNull() ?: 1
        versionName = System.getenv("VERSION_NAME") ?: "0.1.0"
    }

    signingConfigs {
        // Release signing is injected by CI from encrypted secrets.
        // Local release builds without these env vars stay unsigned.
        create("release") {
            val keystorePath = System.getenv("KEYSTORE_PATH")
            if (keystorePath != null) {
                storeFile = file(keystorePath)
                storePassword = System.getenv("KEYSTORE_PASSWORD")
                keyAlias = System.getenv("KEY_ALIAS")
                keyPassword = System.getenv("KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            if (System.getenv("KEYSTORE_PATH") != null) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

// The Face Landmarker model bundle is fetched from Google's official
// distribution at build time (pinned version + SHA-256), never committed.
val faceLandmarkerModel = layout.projectDirectory.file("src/main/assets/face_landmarker.task")
val downloadFaceLandmarkerModel by tasks.registering {
    val url =
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/" +
            "face_landmarker/float16/1/face_landmarker.task"
    val expectedSha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    outputs.file(faceLandmarkerModel)
    doLast {
        val target = faceLandmarkerModel.asFile
        fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(8192)
                while (true) {
                    val read = input.read(buffer)
                    if (read < 0) break
                    digest.update(buffer, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
        if (!target.exists() || sha256(target) != expectedSha256) {
            target.parentFile.mkdirs()
            URI(url).toURL().openStream().use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
            val actual = sha256(target)
            check(actual == expectedSha256) {
                "face_landmarker.task SHA-256 mismatch: $actual != $expectedSha256"
            }
        }
    }
}
// GLR edge_xxs fp32 model, fetched at build time, SHA-pinned, never committed.
val glrModel = layout.projectDirectory.file("src/main/assets/glr_fp32.tflite")
val downloadGlrModel by tasks.registering {
    val url = "https://huggingface.co/google/glr-v4/resolve/main/" +
        "v4_0/tflite/glr_head_small/model.tflite"
    val expectedSha256 = "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174"
    outputs.file(glrModel)
    doLast {
        val target = glrModel.asFile
        fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(8192)
                while (true) {
                    val read = input.read(buffer)
                    if (read < 0) break
                    digest.update(buffer, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
        if (!target.exists() || sha256(target) != expectedSha256) {
            target.parentFile.mkdirs()
            URI(url).toURL().openStream().use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
            check(sha256(target) == expectedSha256) { "glr model SHA-256 mismatch" }
        }
    }
}
// E5: fp16 GLR asset generated at build time from the SHA-pinned fp32
// model by weight-only flatbuffer surgery (harness/glr_quantize.py).
// Never committed. Requires python3 + numpy/flatbuffers/ai-edge-litert
// (CI installs them); without them the task warns and the app falls
// back to the fp32 asset at runtime. Measured: 33.4 -> 16.8 MB,
// landmark deviation mean 0.03 px (results/glr-precision/).
val glrFp16Model = layout.projectDirectory.file("src/main/assets/glr_fp16.tflite")
val generateGlrFp16 by tasks.registering(Exec::class) {
    dependsOn(downloadGlrModel)
    inputs.file(glrModel)
    inputs.file(layout.projectDirectory.file("../harness/glr_quantize.py"))
    outputs.file(glrFp16Model)
    isIgnoreExitValue = true
    commandLine(
        "python3",
        layout.projectDirectory.file("../harness/glr_quantize.py").asFile.absolutePath,
        glrModel.asFile.absolutePath,
        glrFp16Model.asFile.absolutePath,
        "fp16",
    )
    doLast {
        if (!glrFp16Model.asFile.exists()) {
            logger.warn(
                "generateGlrFp16: fp16 asset not generated " +
                    "(python3 deps missing?); runtime falls back to fp32",
            )
        }
    }
}
tasks.named("preBuild") {
    dependsOn(downloadFaceLandmarkerModel, downloadGlrModel, generateGlrFp16)
}

dependencies {
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)

    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)

    implementation(libs.mediapipe.tasks.vision)
    implementation(libs.tflite)
    implementation(libs.tflite.gpu)

    testImplementation(libs.junit)
}
