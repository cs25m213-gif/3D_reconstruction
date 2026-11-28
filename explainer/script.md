# GeoStreamFusion: from flight to surface

Guided website duration: **116 seconds**. Prepared 28 November 2026.

## 00–08 seconds: Input video

Start with a drone video: eight hundred and twenty two campus frames, with timestamps preserved through reconstruction.

**Visual:** Actual processed-video preview · source: REC_0001 · original capture 3840 × 2160

**Scope:** Displayed video: the existing 720p preview of the processed input. Original source: 3840 × 2160.

## 08–22 seconds: Preprocessing

Reduce jello-like wobble before matching. Decode and resize model inputs while preserving source detail for textures. The grid illustrates correction; the adjacent processed footage is real. Later, masks exclude sky and moving regions.

**Visual:** De-jello concept: schematic deformation beside real processed footage · raw before-video unavailable

**Scope:** The processed v3 video is preserved. The exact original de-jello settings are not available here; the wavy grid is a concept illustration.

## 22–40 seconds: SfM & poses

Structure from motion matches local SIFT features. These lines are real verified correspondences. Triangulation creates sparse points. Bundle adjustment refines cameras and points together. The recovered map has eighty four cameras. These sparse points are an intermediate before meshing.

**Visual:** Actual SIFT inlier matches: frames 460 and 462 · sparse points are the SfM intermediate, not the final mesh

**Scope:** Recovered campus model: 84 cameras, 33,274 points; mean reprojection error ≈0.947 px. Metric scale and exact calibration remain unverified.

## 40–53 seconds: Frame grouping

DINO embeddings group similar views using cosine similarity. Each bin has a prototype and retained occupant. Similarity reduces redundancy, but the selector must still measure whether another view contributes useful geometry.

**Visual:** Embedding scatter and bin membership are illustrative · final selected frame IDs are recorded

**Scope:** The scatter explains the mechanism. The historical campus runner resets state every 35 candidates; bin assignments were not saved as a trace.

## 53–71 seconds: Learned selector

The selector compares candidate, occupant and map state. Add admits a view. Swap replaces an occupant. Keep preserves the selection. These seventeen thumbnails are the actual final retained frames from four hundred and forty nine candidates, under this experiment’s permissive threshold.

**Visual:** Actual selection_b48.json: requested maximum 48, retained 17 of 449 · action diagram is explanatory

**Scope:** This campus run used a permissive −8 threshold and a maximum-budget request of 48. It demonstrates recorded output, not a validated optimal 17-frame policy.

## 71–87 seconds: Depth estimation

The student warps features from earlier posed views across twenty four depth hypotheses. A cost volume produces depth and confidence, scaled using sparse anchors. The separate high resolution campus reconstruction used geometric stereo instead.

**Visual:** Frame 462 saved depth visualization · 24-plane sweep is schematic · color represents relative depth

**Scope:** Historical campus selection precomputed candidate depths before choosing frames. The separate high-resolution mesh used geometric PatchMatch stereo.

## 87–100 seconds: Surface fusion

Transform depth pixels into a common three dimensional frame. Fuse supported observations and reject inconsistent ones. This signed distance diagram explains the research evaluator; native four K uses geometric stereo fusion.

**Visual:** TSDF cross-section is schematic · native-4K campus route used COLMAP geometric stereo fusion

**Scope:** Native-4K run: at least 5 fusion observations and 0.5% relative depth consistency. TSDF and stereo fusion are distinct implemented routes.

## 100–110 seconds: Mesh & texture

Connect geometry into triangles and project image textures. This actual campus mesh comes from the separate classical run; capture gaps remain.

**Visual:** Actual textured native-4K campus reconstruction · separate classical run · remaining capture gaps are visible

**Scope:** The pictured mesh is the native-4K classical baseline, not an output proven to come from 17 learned frames. Sparse points and triangle meshes are different artifacts.

## 110–116 seconds: Training feedback

Train selection on surface gain. Refresh labels when depth changes. Evaluate quality and computation.

**Visual:** Measured ADD/SWAP gain supervises the selector · no gradient through COLMAP or full mesh extraction

**Scope:** Current training uses measured gain labels and separate depth objectives. A fully differentiable video-to-mesh joint trainer remains future integration.

## Experiment scope

SfM poses and candidate depths were prepared before the recorded selector inference. The final mesh illustration is the separate native-4K classical run. Embedding layouts, action animation and TSDF diagram are labelled explanations. The 116 seconds is presentation length, not reconstruction runtime.
