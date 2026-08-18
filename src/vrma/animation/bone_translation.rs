use crate::prelude::{RestGlobalTransform, RestTransform};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;

#[derive(Component, Default, Clone, Debug, Deref, DerefMut)]
pub(crate) struct RetargetTranslationTable(pub HashMap<AnimationNodeIndex, Transformation>);

pub(crate) fn compute_hips_transformation(
    node_index: AnimationNodeIndex,
    src_rest: &RestTransform,
    src_rest_g: &RestGlobalTransform,
    dist_rest: &RestTransform,
    dist_rest_g: &RestGlobalTransform,
) -> (AnimationNodeIndex, Transformation) {
    (
        node_index,
        Transformation {
            src_rest_local: src_rest.translation,
            src_rest_g: src_rest_g.translation(),
            dist_rest_local: dist_rest.translation,
            dist_rest_g: dist_rest_g.translation(),
            // 親ノードの rest ワールド基底（回転＋スケール）。hips 自身の local 分を除いて求める。
            src_parent_basis: parent_basis(src_rest_g, src_rest),
            dist_parent_basis_inv: parent_basis(dist_rest_g, dist_rest).inverse(),
        },
    )
}

#[derive(Debug, Copy, Clone, Reflect)]
pub(crate) struct Transformation {
    pub(crate) src_rest_local: Vec3,
    pub(crate) src_rest_g: Vec3,
    pub(crate) dist_rest_local: Vec3,
    pub(crate) dist_rest_g: Vec3,
    pub(crate) src_parent_basis: Mat3,
    pub(crate) dist_parent_basis_inv: Mat3,
}

/// hips ボーンの rest global / rest local から、親ノードの rest ワールド基底（回転＋スケール）を求める。
fn parent_basis(
    rest_g: &RestGlobalTransform,
    rest: &RestTransform,
) -> Mat3 {
    let global = Mat3::from_mat4(rest_g.0.to_matrix());
    let local = Mat3::from_quat(rest.0.rotation) * Mat3::from_diagonal(rest.0.scale);
    global * local.inverse()
}

impl Transformation {
    pub fn transform(
        &self,
        src_pose: Vec3,
    ) -> Vec3 {
        // ローカル差分を一度ワールド空間へ戻し（親の回転・スケールを解いて）、
        // 体格比を掛けたうえで宛先ボーンの親フレームへ入れ直す。
        let local_delta = src_pose - self.src_rest_local;
        let world_delta = self.src_parent_basis * local_delta;
        let scaling = calc_scaling(self.dist_rest_g, self.src_rest_g);
        self.dist_rest_local + self.dist_parent_basis_inv * (world_delta * scaling)
    }
}

/// Retargets a hips bone translation from source to target model space.
///
/// Uses **local** rest positions for delta computation and result placement
/// (matching `Transform::translation` coordinate space), and **global** rest
/// positions only for the Y-based height scaling ratio.
#[inline]
pub(crate) fn calc_hips_position(
    src_rest_local: Vec3,
    src_rest_global: Vec3,
    src_pose: Vec3,
    dst_rest_local: Vec3,
    dst_rest_global: Vec3,
) -> Vec3 {
    let delta = src_pose - src_rest_local;
    let scaling = calc_scaling(dst_rest_global, src_rest_global);
    dst_rest_local + delta * scaling
}

#[inline]
fn calc_scaling(
    dist_rest_global_pos: Vec3,
    source_rest_global_pos: Vec3,
) -> f32 {
    if source_rest_global_pos.y.abs() < 1e-3 || dist_rest_global_pos.y.abs() < 1e-3 {
        return 1.0;
    }
    let s = dist_rest_global_pos.y / source_rest_global_pos.y;
    if (0.1..=10.0).contains(&s) { s } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use crate::vrma::animation::bone_translation::{
        Transformation, calc_hips_position, calc_scaling,
    };
    use bevy::math::{Mat3, Vec3};

    #[test]
    fn test_scaling() {
        let scaling = calc_scaling(Vec3::splat(1.), Vec3::splat(2.));
        assert!((scaling - 0.5) < 0.001);
    }

    #[test]
    fn test_y_only_animation_no_x_shift() {
        // Source model: hips local rest at (0, 0.9, 0.01), global at (0.02, 0.9, 0.01)
        // Target model: hips local rest at (0, 1.0, 0.01), global at (0.01, 1.0, 0.01)
        // Animation: only Y changes (0, 0.95, 0.01) — no X movement
        let result = calc_hips_position(
            Vec3::new(0.0, 0.9, 0.01),  // src_rest_local
            Vec3::new(0.02, 0.9, 0.01), // src_rest_global
            Vec3::new(0.0, 0.95, 0.01), // src_pose (only Y changed)
            Vec3::new(0.0, 1.0, 0.01),  // dst_rest_local
            Vec3::new(0.01, 1.0, 0.01), // dst_rest_global
        );
        // X should remain at dst_rest_local.x (no phantom shift)
        assert!(
            (result.x - 0.0).abs() < 0.001,
            "X should not shift: {}",
            result.x
        );
        // Z should remain at dst_rest_local.z
        assert!(
            (result.z - 0.01).abs() < 0.001,
            "Z should not shift: {}",
            result.z
        );
    }

    #[test]
    fn test_local_equals_global_no_regression() {
        // When local == global (hips is root bone), result should be the same as before.
        let src_rest = Vec3::new(0.0, 0.9, 0.0);
        let dst_rest = Vec3::new(0.0, 1.0, 0.0);
        let src_pose = Vec3::new(0.0, 0.95, 0.0);
        let result = calc_hips_position(src_rest, src_rest, src_pose, dst_rest, dst_rest);
        let scaling = dst_rest.y / src_rest.y;
        let expected = dst_rest + (src_pose - src_rest) * scaling;
        assert!((result - expected).length() < 0.001);
    }
    // --- ローカルパッチで追加した基底変換のテスト ---------------------------

    /// 親の基底 (回転・スケール) を与えたときの `Transformation` を組み立てる。
    fn transformation(
        src_parent: Mat3,
        dst_parent: Mat3,
        src_rest_local: Vec3,
        dst_rest_local: Vec3,
        src_rest_g: Vec3,
        dst_rest_g: Vec3,
    ) -> Transformation {
        Transformation {
            src_rest_local,
            src_rest_g,
            dist_rest_local: dst_rest_local,
            dist_rest_g: dst_rest_g,
            src_parent_basis: src_parent,
            dist_parent_basis_inv: dst_parent.inverse(),
        }
    }

    /// 出力をワールド空間へ戻したとき、ソースのワールド移動量 × 体格比と一致すること。
    /// 親ノードが回転・スケールしていても保たれるのが本パッチの要件。
    fn assert_world_delta_preserved(
        src_parent: Mat3,
        dst_parent: Mat3,
        src_pose_local: Vec3,
    ) {
        let src_rest_local = Vec3::new(0.0, 0.9, 0.0);
        let dst_rest_local = dst_parent.inverse() * Vec3::new(0.0, 1.0, 0.0);
        let src_rest_g = Vec3::new(0.0, 0.9, 0.0);
        let dst_rest_g = Vec3::new(0.0, 1.0, 0.0);
        let tf = transformation(
            src_parent,
            dst_parent,
            src_rest_local,
            dst_rest_local,
            src_rest_g,
            dst_rest_g,
        );
        let out = tf.transform(src_pose_local);

        let scaling = dst_rest_g.y / src_rest_g.y;
        let expected_world = src_parent * (src_pose_local - src_rest_local) * scaling;
        let actual_world = dst_parent * (out - dst_rest_local);
        assert!(
            (actual_world - expected_world).length() < 1e-4,
            "world delta mismatch: expected {expected_world:?}, got {actual_world:?}"
        );
    }

    #[test]
    fn identity_parent_keeps_local_delta() {
        assert_world_delta_preserved(Mat3::IDENTITY, Mat3::IDENTITY, Vec3::new(0.0, 1.2, 0.0));
    }

    /// Blender 系リグ: 親が X 軸 -90 度。上下動が奥行きに化けないこと。
    #[test]
    fn rotated_parent_keeps_motion_vertical() {
        let rot = Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        assert_world_delta_preserved(Mat3::IDENTITY, rot, Vec3::new(0.0, 1.2, 0.0));

        // 実際にワールドで上へ動くことも確認する
        let src_rest_local = Vec3::new(0.0, 0.9, 0.0);
        let dst_rest_local = rot.inverse() * Vec3::new(0.0, 1.0, 0.0);
        let tf = transformation(
            Mat3::IDENTITY,
            rot,
            src_rest_local,
            dst_rest_local,
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let out = tf.transform(Vec3::new(0.0, 1.2, 0.0));
        let world = rot * out;
        assert!(
            world.y > 1.2,
            "should move upward in world space: {world:?}"
        );
        assert!(world.z.abs() < 1e-4, "should not drift in depth: {world:?}");
    }

    /// cm 単位リグ: 親に 0.01 のスケール。移動量が 1/100 に潰れないこと。
    #[test]
    fn scaled_parent_keeps_motion_magnitude() {
        let scale = Mat3::from_diagonal(Vec3::splat(0.01));
        assert_world_delta_preserved(Mat3::IDENTITY, scale, Vec3::new(0.0, 1.2, 0.0));

        let src_rest_local = Vec3::new(0.0, 0.9, 0.0);
        let dst_rest_local = scale.inverse() * Vec3::new(0.0, 1.0, 0.0);
        let tf = transformation(
            Mat3::IDENTITY,
            scale,
            src_rest_local,
            dst_rest_local,
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let out = tf.transform(Vec3::new(0.0, 1.2, 0.0));
        let lifted = (scale * out).y - 1.0;
        assert!(
            (lifted - 0.3 * (1.0 / 0.9)).abs() < 1e-3,
            "lift should survive the cm rig: {lifted}"
        );
    }

    /// 回転 + スケールの複合 (VALID データセット相当)。
    #[test]
    fn rotated_and_scaled_parent() {
        let basis = Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            * Mat3::from_diagonal(Vec3::splat(0.01));
        assert_world_delta_preserved(Mat3::IDENTITY, basis, Vec3::new(0.05, 1.2, -0.02));
    }

    #[test]
    fn scaling_guards_reject_degenerate_rigs() {
        // hips の rest ワールド Y が 0 のリグ (root motion が消える) は 1.0 に落とす
        assert_eq!(
            calc_scaling(Vec3::new(0.0, 0.00001, 0.0), Vec3::new(0.0, 0.9, 0.0)),
            1.0
        );
        assert_eq!(
            calc_scaling(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.00001, 0.0)),
            1.0
        );
        // 極端な比率も 1.0 に落とす
        assert_eq!(
            calc_scaling(Vec3::new(0.0, 100.0, 0.0), Vec3::new(0.0, 0.9, 0.0)),
            1.0
        );
        // 常識的な比率はそのまま
        assert!(
            (calc_scaling(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.9, 0.0)) - 1.111).abs() < 0.01
        );
    }
}
