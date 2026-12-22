package dev.cognitech.mimic

import dev.cognitech.mimic.emotion.EmotionLabel
import dev.cognitech.mimic.emotion.RuleBasedEmotionEstimator
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Closed-loop evaluation against RAVDESS human labels (see harness/).
 * The fixture is derived from CC BY-NC-SA data and stays local; this
 * test skips when the fixture is absent (e.g. in CI).
 *
 * Run locally:
 *   ./gradlew testDebugUnitTest -Dmimic.ravdessFixture=/path/to/fixture.json
 */
class RavdessFixtureTest {

    @Test
    fun evaluateAgainstRavdessLabels() {
        val path = System.getProperty("mimic.ravdessFixture")
            ?: System.getenv("MIMIC_RAVDESS_FIXTURE")
        assumeTrue("fixture not configured", path != null)
        val file = File(path!!)
        assumeTrue("fixture missing: $path", file.exists())

        val text = file.readText()
        val clipBlocks = text.split("\"file\":").drop(1)
        var total = 0
        var correct = 0
        val confusion = mutableMapOf<Pair<String, String>, Int>()
        for (block in clipBlocks) {
            val emotion = Regex("\"emotion\":\\s*\"(\\w+)\"").find(block)?.groupValues?.get(1)
                ?: continue
            val meanBlock = block.substringAfter("\"mean\": {").substringBefore("}")
            val blendshapes = Regex("\"(\\w+)\":\\s*([0-9.]+)").findAll(meanBlock)
                .associate { it.groupValues[1] to it.groupValues[2].toFloat() }
            // CALM has no estimator label; count it as NEUTRAL expectation.
            val expected = if (emotion == "CALM") "NEUTRAL" else emotion
            val estimator = RuleBasedEmotionEstimator(smoothing = 1f)
            val estimate = estimator.estimate(blendshapes)
            val predicted = estimate.probabilities.maxByOrNull { it.value }?.key?.name
                ?: EmotionLabel.NEUTRAL.name
            total++
            if (predicted == expected) correct++
            confusion.merge(expected to predicted, 1, Int::plus)
        }
        println("RAVDESS fixture: $correct/$total = ${correct * 100 / total}%")
        confusion.entries.sortedByDescending { it.value }
            .forEach { println("  ${it.key.first} -> ${it.key.second}: ${it.value}") }
    }
}
