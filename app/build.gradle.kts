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

    // Build identity baked into every debug-log event (Kiji,
    // 2026-12-24): version alone never changed between sideloaded
    // builds, so logs could not say which build produced them.
    // GIT_COMMIT / BUILD_TIME_MS env overrides win (pop-os builds
    // sync a source tarball without .git); otherwise git is asked.
    val buildTimeMs = System.getenv("BUILD_TIME_MS")?.toLongOrNull()
        ?: System.currentTimeMillis()
    val gitCommit = System.getenv("GIT_COMMIT")?.takeIf { it.isNotBlank() }
        ?: runCatching {
            val proc = ProcessBuilder("git", "rev-parse", "--short=12", "HEAD")
                .directory(rootProject.projectDir).redirectErrorStream(true).start()
            proc.inputStream.bufferedReader().readText().trim()
                .takeIf { proc.waitFor() == 0 && it.isNotBlank() }
        }.getOrNull() ?: "unknown"
    val buildId = "$gitCommit-$buildTimeMs"

    defaultConfig {
        applicationId = "dev.cognitech.mimic"
        minSdk = 28
        targetSdk = 35
        // Monotonic by default (minutes since 2024-01-01) so every
        // sideloaded build is distinguishable and installable over
        // the previous one; VERSION_CODE env still overrides.
        versionCode = System.getenv("VERSION_CODE")?.toIntOrNull()
            ?: ((buildTimeMs / 60_000L) - 28_401_120L).toInt()
        versionName = System.getenv("VERSION_NAME") ?: "0.2.0+$gitCommit"
        buildConfigField("String", "BUILD_ID", "\"$buildId\"")
        buildConfigField("String", "BUILD_GIT_COMMIT", "\"$gitCommit\"")
        buildConfigField("long", "BUILD_TIME_MS", "${buildTimeMs}L")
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
        buildConfig = true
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

// GNM solver asset (~1.03 MB basis subset), generated at build time
// from the official SHA-pinned gnm_head.npz + GLR metadata by
// harness/make_solver_asset.py. Never committed (model weights).
// Requires python3 + numpy; without them the task warns and the GLR
// backend runs without expression fitting.
val gnmSolverAsset = layout.projectDirectory.file("src/main/assets/gnm_solver.bin")
val generateGnmSolverAsset by tasks.registering {
    val downloads = listOf(
        Triple(
            "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz",
            "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
            "gnm_head.npz",
        ),
        Triple(
            "https://huggingface.co/google/glr-v4/resolve/main/" +
                "v4_0/tflite/glr_head_small/metadata.json",
            "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
            "glr_metadata.json",
        ),
    )
    inputs.file(layout.projectDirectory.file("../harness/make_solver_asset.py"))
    outputs.file(gnmSolverAsset)
    doLast {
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
        val cache = layout.buildDirectory.dir("gnm-solver").get().asFile
        cache.mkdirs()
        val files = downloads.map { (url, expected, name) ->
            val target = File(cache, name)
            if (!target.exists() || sha256(target) != expected) {
                URI(url).toURL().openStream().use { input ->
                    target.outputStream().use { output -> input.copyTo(output) }
                }
                check(sha256(target) == expected) { "$name SHA-256 mismatch" }
            }
            target
        }
        val proc = ProcessBuilder(
            "python3",
            layout.projectDirectory.file("../harness/make_solver_asset.py")
                .asFile.absolutePath,
            files[0].absolutePath, files[1].absolutePath,
            gnmSolverAsset.asFile.absolutePath,
        ).inheritIO().start()
        if (proc.waitFor() != 0 || !gnmSolverAsset.asFile.exists()) {
            logger.warn(
                "generateGnmSolverAsset: asset not generated " +
                    "(python3+numpy missing?); GLR runs without solver",
            )
        }
    }
}
tasks.named("preBuild") {
    dependsOn(
        downloadFaceLandmarkerModel, downloadGlrModel, generateGlrFp16,
        generateGnmSolverAsset,
    )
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
