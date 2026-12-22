package dev.cognitech.mimic.assets

/**
 * Pinned upstream model assets. Binaries are fetched, never committed;
 * every entry carries the exact upstream revision and SHA-256 so builds
 * are reproducible and auditable. See tools/asset-pipeline/.
 */
data class AssetEntry(
    val name: String,
    val url: String,
    val sha256: String,
    val sizeBytes: Long,
)

object GnmAssetManifest {
    // Populated by the asset pipeline milestone (ROADMAP v0.3.0).
    // gnm_head.npz is 53,838,789 bytes at the revision checked 2026-12-22;
    // the checksum is recorded when the revision is pinned.
    val entries: List<AssetEntry> = emptyList()
}
